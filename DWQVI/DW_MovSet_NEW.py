"""
Moving set (MovSet3A1, 3B1, 3A2, 3B2).

Para cada modelo:
  1. DIRETO : GAMS/EMP/PATH, defaults do GAMS.
  2. DW     : Dantzig-Wolfe para QVI, para cada omega (teta) em OMEGAS.
              mestre       : QVI no GAMS/EMP/PATH
              subproblema  : sistema linear (K_h = R^n), np.linalg.solve

Tempos (so solver), mesmo criterio de Walras e energia:
  t_dir : 'Total Time' do PATH no log do GAMS.
  t_dw  : PATH nos mestres + resolucao do sistema linear dos subproblemas
          (inclui o primeiro subproblema, resolvido antes do 1o mestre).
  Fora  : escrita dos .gms, compilacao, EMP->JAMS, produtos X'AX etc.

Criterio de parada do DW: gap relativo |GAP|/(1+|GAP_1|) <= 1e-5.
"""

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"          # antes de importar o NumPy

import atexit
import glob
import io
import re
import shutil
import sys
import time
import numpy as np

np.set_printoptions(linewidth=150, suppress=True)

# ------------------------------------------------------------ caminhos (Linux)
# Preencha estes caminhos antes de executar
GAMS_SYS_DIR = ""
SOL_DIR = ""

SHM_BASE = "/dev/shm"
MIN_SHM_FREE_BYTES = 2 * 1024 ** 3

if not GAMS_SYS_DIR.strip():
    raise RuntimeError("Preencha GAMS_SYS_DIR com o caminho da instalação do GAMS.")

if not SOL_DIR.strip():
    raise RuntimeError("Preencha SOL_DIR com o diretório onde os arquivos serão salvos.")



def _pick_workdir():
    if os.path.isdir(SHM_BASE):
        try:
            if shutil.disk_usage(SHM_BASE).free >= MIN_SHM_FREE_BYTES:
                return os.path.join(SHM_BASE, "dw_gams_%d" % os.getpid())
        except OSError:
            pass
    return os.path.join(SOL_DIR, "dw_gams_%d" % os.getpid())


WORKDIR = _pick_workdir()
os.makedirs(SOL_DIR, exist_ok=True)
os.makedirs(WORKDIR, exist_ok=True)

KEEP_WORKDIR = True      # True: nao apaga a pasta ao sair (para ler .lst)


def _cleanup_workdir():
    if (not KEEP_WORKDIR) and os.path.isdir(WORKDIR):
        shutil.rmtree(WORKDIR, ignore_errors=True)


def _cleanup_gams_iter_files():
    for path in glob.glob(os.path.join(WORKDIR, "_gams_*")):
        try:
            if os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)
            else:
                os.remove(path)
        except OSError:
            pass


atexit.register(_cleanup_workdir)

try:
    from gams import GamsWorkspace
except ImportError:
    _pyroot = os.path.join(GAMS_SYS_DIR, "apifiles", "Python")
    _tag = "api_%d%d" % sys.version_info[:2]
    for _sub in ("", "gams", _tag):
        sys.path.append(os.path.join(_pyroot, _sub))
    from gams import GamsWorkspace


def wpath(name):
    return os.path.join(WORKDIR, name)


# ------------------------------------------------------------ parametros
MODELS_TO_RUN = ["MovSet3A1", "MovSet3B1", "MovSet3A2", "MovSet3B2"]
MODEL_PAR = {                     # (nVar, a)
    "MovSet3A1": (1000, 0.1),
    "MovSet3B1": (1000, 2.0),
    "MovSet3A2": (2000, 0.1),
    "MovSet3B2": (2000, 2.0),
}
OMEGAS = (1.0, 0.0, 0.5)          # teta=1: grad g(xM,xM); teta=0: grad g(y,xM)

GAP_TOL = 1e-8                    # criterio do DW: gap relativo
KMAX = 500
DIRECT_RESLIM = 7200
MASTER_PATH_TOL = None            # None: defaults do GAMS (como no script original)
EPS_TAB = 1e-9                    # como no script original (evita tabelas com zeros)
SHOW_GAMS_LOG_DIRECT = False
PRINT_EVERY = 1

ws = GamsWorkspace(system_directory=GAMS_SYS_DIR, working_directory=WORKDIR)


def set_path_tol(suffix, idx, tol):
    with open(wpath("jams." + suffix), "w") as f:
        f.write("subsolver path\nsubsolveropt %d\n" % idx)
    with open(wpath("path." + suffix), "w") as f:
        f.write("convergence_tolerance %s\n" % repr(float(tol)))


if MASTER_PATH_TOL is not None:
    set_path_tol("op2", 2, MASTER_PATH_TOL)

# ------------------------------------------------------------ tempo do PATH
_TIME_PAT = re.compile(r"(?i)\btotal\s+time[\s.:=]*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)")


def path_time(log_text, fallback_sec):
    """Soma as linhas 'Total Time' do log (uma por solve). Sem linha: resusd."""
    m = _TIME_PAT.findall(log_text)
    if m:
        return float(sum(float(x) for x in m))
    return float(fallback_sec)


def run_job(job, echo=False):
    buf = io.StringIO()

    class _Tee:
        def write(self, s):
            buf.write(s)
            if echo and s:
                sys.stdout.write(s)
            return len(s)

        def flush(self):
            if echo:
                sys.stdout.flush()

    try:
        job.run(output=_Tee())
    except Exception:
        lsts = glob.glob(os.path.join(WORKDIR, "*.lst"))
        if lsts:
            lst = max(lsts, key=os.path.getmtime)
            with open(lst, errors="replace") as fh:
                linhas = fh.read().splitlines()
            idx = [i for i, ln in enumerate(linhas) if "****" in ln]
            print("---- erro GAMS em", lst, "----", flush=True)
            for i in idx[:6]:
                print("\n".join(linhas[max(0, i - 3):i + 3]), flush=True)
            try:
                shutil.copy(lst, os.path.join(SOL_DIR, "erro_gams.lst"))
            except OSError:
                pass
        raise
    return buf.getvalue()


# ------------------------------------------------------------ helpers
def full(v):
    return repr(float(v))


def read_gams_var(db, name, shape, attr="level"):
    arr = np.zeros(shape)
    for rec in db[name]:
        idx = tuple(int(s) for s in rec.keys)
        arr[idx] = getattr(rec, attr)
    return arr


def read_scalar(db, name):
    try:
        return float(db[name].first_record().value)
    except Exception:
        return float("nan")


def write_delim(f, name, M):
    r, c = M.shape
    assert np.all(np.isfinite(M))
    rows = M.tolist()
    chunks = ["table " + name + "\n$onDelim\n",
              "," + ",".join(map(str, range(c))) + "\n"]
    for i in range(r):
        chunks.append(str(i) + "," + ",".join(map(repr, rows[i])) + "\n")
    chunks.append("$offDelim\n;\n\n")
    f.writelines(chunks)


def write_vec(f, name, v):
    assert np.all(np.isfinite(v))
    f.write("parameter %s /\n" % name)
    f.write(",\n".join("%d %s" % (i, full(x)) for i, x in enumerate(v)))
    f.write("\n/;\n\n")


# ------------------------------------------------------------ dados (QVILIB)
def generateA(n):
    lambda_A = np.zeros((n, 1))
    for i in range(n):
        lambda_A[i] = np.sin(((i - 1) / n) * np.pi / 2) * 10 + 1
    vec_A = np.zeros((n, 1))
    for i in range(n):
        vec_A[i] = 9 * np.cos(((i - 1) / n) * 2 * np.pi) + 1
    V_A = np.zeros((n, n))
    for i in range(n):
        V_A[:, i] = vec_A.flatten()
    for i in range(n):
        c = 1
        for j in range(i, n):
            V_A[i, j] = V_A[i, j] + c
            c = c + 1
    Qm, _ = np.linalg.qr(V_A)
    A = Qm @ np.diag(lambda_A.flatten()) @ np.transpose(Qm)
    eigA = np.linalg.eig(A)[0].real
    return A, eigA


def generateM(n, a, eigA):
    vec_M = np.zeros((n, 1))
    for i in range(n):
        vec_M[i] = 9 * np.cos(((i - 1) / n) * np.pi) + 1
    M = np.zeros((n, n))
    for i in range(n):
        M[:, i] = vec_M.flatten() + (i - 1)
    M = M * a * min(eigA) / (max(eigA) * np.linalg.norm(M, 2))
    return M


def generateQ(n):
    vec_Q = np.zeros(n)
    for i in range(n):
        vec_Q[i] = np.cos(((i - 1) / n) * np.pi / 2) + 0.1
    return vec_Q                      # Q = diag(vec_Q)


def make_data(model):
    n, a = MODEL_PAR[model]
    A, eigA = generateA(n)
    M = generateM(n, a, eigA)
    q = generateQ(n)
    b = 10.0 * np.ones(n)
    d = float(n)
    M1 = np.diag(q)                   # Q
    M2 = q[:, None] * M               # Q M
    M3 = M.T * q[None, :]             # M' Q
    M4 = M.T @ (q[:, None] * M)       # M' Q M
    return dict(n=n, A=A, M=M, q=q, b=b, d=d, M1=M1, M2=M2, M3=M3, M4=M4)


# ------------------------------------------------------------ DIRETO
DIRECT_BODY = """
variables y(n), x(n);
equations F(i), g;
F(i).. sum(n, A(i,n)*y(n)) + b(i) =N= 0;
g.. sum(l, y(l)*sum(n, M1(l,n)*y(n))) - sum(l, y(l)*sum(n, M2(l,n)*x(n)))
  - sum(l, x(l)*sum(n, M3(l,n)*y(n))) + sum(l, x(l)*sum(n, M4(l,n)*x(n))) =L= d;
model m / F, g /;
file annotations / '%emp.info%' /;
putclose annotations 'qvi F y x g';
m.reslim = @RESLIM@;
solve m using emp;
scalar msd, tsd;
msd = m.modelstat;
tsd = m.resusd;
"""


def run_direct(D, model):
    n = D["n"]
    fname = wpath("direto_%s.gms" % model)
    with open(fname, "w") as f:
        f.write("option limrow=0, limcol=0, solprint=off, sysout=on;\n"
                "set n / 0*%d /;\nalias (n,i);\nalias (n,l);\n"
                "scalar d / %s /;\n" % (n - 1, full(D["d"])))
        write_delim(f, "A(i,n)", D["A"])
        write_delim(f, "M1(i,n)", D["M1"] + EPS_TAB)
        write_delim(f, "M2(i,n)", D["M2"] + EPS_TAB)
        write_delim(f, "M3(i,n)", D["M3"] + EPS_TAB)
        write_delim(f, "M4(i,n)", D["M4"] + EPS_TAB)
        write_vec(f, "b(i)", D["b"])
        f.write(DIRECT_BODY.replace("@RESLIM@", repr(float(DIRECT_RESLIM))))

    out = dict(ok=False, t=None, ms=float("nan"), x=None, wall=float("nan"))
    print("%s: DIRETO..." % model, flush=True)
    job = ws.add_job_from_file(fname)
    t0 = time.perf_counter()
    try:
        log = run_job(job, SHOW_GAMS_LOG_DIRECT)
    except Exception as e:
        print("direto falhou: %s" % repr(e)[:200], flush=True)
        return out
    out["wall"] = time.perf_counter() - t0
    out["ms"] = read_scalar(job.out_db, "msd")
    tsd = read_scalar(job.out_db, "tsd")
    out["x"] = read_gams_var(job.out_db, "x", (n,))
    out["ok"] = out["ms"] in (1.0, 2.0)
    out["t"] = path_time(log, tsd)
    with open(os.path.join(SOL_DIR, "log_direto_%s.txt" % model), "w") as f:
        f.write(log)
    print("  [direto] t_PATH=%.4f (resusd=%.4f) wall=%.2fs modelstat=%s"
          % (out["t"], tsd, out["wall"], out["ms"]), flush=True)
    del job
    _cleanup_gams_iter_files()
    return out


# ------------------------------------------------------------ DW
MASTER_BODY = """
positive variables ty(k), tx(k);
ty.up(k) = 1; tx.up(k) = 1;
equations F(i), g, h;
F(i).. sum(k, A(i,k)*ty(k)) + b(i) =N= 0;
g.. sum(l, ty(l)*sum(k, M1(l,k)*ty(k))) - sum(l, ty(l)*sum(k, M2(l,k)*tx(k)))
  - sum(l, tx(l)*sum(k, M3(l,k)*ty(k))) + sum(l, tx(l)*sum(k, M4(l,k)*tx(k))) =L= d;
h.. sum(l, ty(l)) =E= 1;
model m / F, h, g /;
@OPT@
file annotations / '%emp.info%' /;
putclose annotations 'qvi F ty tx h g';
solve m using emp;
scalar msm, tsm;
msm = m.modelstat;
tsm = m.resusd;
"""


def run_dw(D, model, teta, x_direct=None):
    n, A, M, q, b, d = D["n"], D["A"], D["M"], D["q"], D["b"], D["d"]
    M1, M2, M3, M4 = D["M1"], D["M2"], D["M3"], D["M4"]
    diag_idx = np.diag_indices(n)

    def F(y):
        return A @ y + b

    def VI_lin(lam, xM):
        """Subproblema (K_h = R^n): sistema linear, operador F^k com omega=teta."""
        Mx = M @ xM
        rhs = b - (1 - teta) * lam * 2 * q * Mx + teta * lam * 2 * q * (xM - Mx)
        Am = A.copy()
        Am[diag_idx] += (1 - teta) * lam * 2 * q
        return np.linalg.solve(Am, -rhs)

    Xs = np.zeros((n, KMAX + 2))
    Tpath = Tsub = 0.0
    n_bad = 0
    opt_line = "m.optfile = 2;\n" if MASTER_PATH_TOL is not None else ""
    master_file = wpath("mestre_%s.gms" % model)

    # primeiro subproblema (lam=0), antes do primeiro mestre; entra no tempo
    x0 = np.zeros(n)
    t1 = time.perf_counter()
    x1 = VI_lin(0.0, x0)
    Tsub += time.perf_counter() - t1
    Xs[:, 0] = x0
    Xs[:, 1] = x1
    k = 2

    abs_gap_1 = None
    gap_rel = float("inf")
    stop = "KMAX"
    it = 0
    xM = x0

    print("%s: DW omega=%.1f..." % (model, teta), flush=True)
    while k <= KMAX:
        it += 1
        X = Xs[:, :k]
        Ait = X.T @ (A @ X) + EPS_TAB
        bit = X.T @ b
        M1it = X.T @ (M1 @ X) + EPS_TAB
        M2it = X.T @ (M2 @ X) + EPS_TAB
        M3it = X.T @ (M3 @ X) + EPS_TAB
        M4it = X.T @ (M4 @ X) + EPS_TAB

        with open(master_file, "w") as f:
            f.write("option limrow=0, limcol=0, solprint=off, sysout=on;\n"
                    "set k / 0*%d /;\nalias (k,i);\nalias (k,l);\n"
                    "scalar d / %s /;\n" % (k - 1, full(d)))
            write_delim(f, "A(i,k)", Ait)
            write_delim(f, "M1(i,k)", M1it)
            write_delim(f, "M2(i,k)", M2it)
            write_delim(f, "M3(i,k)", M3it)
            write_delim(f, "M4(i,k)", M4it)
            write_vec(f, "b(i)", bit)
            f.write(MASTER_BODY.replace("@OPT@", opt_line))

        job = ws.add_job_from_file(master_file)
        log = run_job(job)
        tsm = read_scalar(job.out_db, "tsm")
        tm = path_time(log, tsm)
        Tpath += tm
        ms = read_scalar(job.out_db, "msm")
        n_bad += int(ms not in (1.0, 2.0))
        t = read_gams_var(job.out_db, "tx", (k,))
        lam = -float(read_gams_var(job.out_db, "g", (), attr="marginal"))
        del job
        _cleanup_gams_iter_files()
        if it == 1:
            print("  [mestre it=1] t_PATH=%.4f (resusd=%.4f)" % (tm, tsm), flush=True)
            with open(os.path.join(SOL_DIR, "log_mestre_1_%s.txt" % model), "w") as f:
                f.write(log)

        t = np.clip(t, 0.0, None)
        t = t / t.sum() if t.sum() > 0 else np.full(k, 1.0 / k)
        xM = X @ t

        t1 = time.perf_counter()
        xs = VI_lin(lam, xM)
        Tsub += time.perf_counter() - t1

        parc = 2.0 * lam * q * (xM - M @ xM)
        GAP = float((F(xM) + parc) @ (xs - xM))
        if abs_gap_1 is None:
            abs_gap_1 = abs(GAP)
        gap_rel = abs(GAP) / (1.0 + abs_gap_1)

        Xs[:, k] = xs
        k += 1
        if it == 1 or it % PRINT_EVERY == 0:
            print("  [DW] it=%3d k=%3d relgap=%.2e GAP=%.2e lam=%.3e PATH-mestres=%.3fs sub=%.3fs"
                  % (it, k, gap_rel, GAP, lam, Tpath, Tsub), flush=True)
        if gap_rel <= GAP_TOL:
            stop = "gap"
            break
        if GAP >= 0.0:
            stop = "GAP>=0"
            break

    dist = None
    if x_direct is not None:
        dist = float(np.abs(xM - x_direct).max() / max(1.0, np.abs(x_direct).max()))
    return dict(iters=k - 1,          # convencao do script original (inclui o 1o subproblema)
                masters=it, stop=stop, t=Tpath + Tsub, Tpath=Tpath, Tsub=Tsub,
                bad_master=n_bad, dist=dist)


# ------------------------------------------------------------ main
print("moving sets | GAMS", GAMS_SYS_DIR, "| GAP_TOL =", GAP_TOL,
      "| WORKDIR =", WORKDIR, flush=True)

summary = []
for model in MODELS_TO_RUN:
    print("\n=== %s (n=%d) ===" % (model, MODEL_PAR[model][0]), flush=True)
    D = make_data(model)
    dc = run_direct(D, model)
    for om in OMEGAS:
        dw = run_dw(D, model, om, dc["x"] if dc["ok"] else None)
        print("  %s omega=%.1f | DIRECT t_PATH=%s | DW it=%d t=%.3f (PATH mestres=%.3f + sub=%.3f) "
              "stop=%s mestre_ruim=%d distDirect=%s"
              % (model, om, dc["t"], dw["iters"], dw["t"], dw["Tpath"], dw["Tsub"],
                 dw["stop"], dw["bad_master"], dw["dist"]), flush=True)
        summary.append((model, om, dc["t"], dw["iters"], dw["t"], dw["stop"], dw["dist"]))

print("\n=== Resumo (model, omega, t_direto, iter, t_DW, stop, dist) ===")
for row in summary:
    print(row)
