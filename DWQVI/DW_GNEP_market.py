"""
Mercado de energia (Luna-Sagastizabal-Solodov). Na mesma instancia:

1. DIRETO : GAMS/EMP/PATH, forma gne, defaults do GAMS (referencia de solucao e de tempo).
2. VE     : GAMS/EMP/PATH, forma com z + visol. Serve so para conferir se direto e DW
            retornam a solucao variacional. O tempo nao entra na tabela.
3. DW     : Dantzig-Wolfe para QVI.
            mestre        : QVI no GAMS/EMP/PATH
            subproblemas  : um MCP por jogador no GAMS/PATH, operador exato
                            ISO    : z0 + rho (y0 - x0)         em [0,U0]
                            agente : F_i(y_i, x_-i^k) + nu_i 1  em [0,U_i]

Tempos (so solver):
  t_dir : Total Time do PATH no log do GAMS.
  t_dw  : PATH nos mestres + PATH nos subproblemas.
  Fora  : escrita dos .gms, compilacao, EMP->JAMS, NumPy.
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
SIZES = [(5, 1000)]      # lote: [(5, 20), (5, 50), (5, 200), (5, 500), (5, 1000), (5, 2000)]
SEEDS = (6,8)           # lote: tuple(range(1, 21))

P_ISO = 120.0
U0 = 5.0
U_HI = 10.0            # U_ik ~ U(0, U_HI)
M_LO, M_HI = 0.4, 0.8  # M_ik ~ U(M_LO, M_HI)
B_LO, B_HI = 30.0, 60.0
DEM_FRAC = 0.8         # d = DEM_FRAC * sum U
RHO_ISO = 10.0         # regularizacao do bloco do ISO
RHO_AG = 0.0           # agentes: fortemente monotonos

TOL_MASTER = 1e-6      # PATH no mestre
TOL_SUB = 1e-8         # PATH nos subproblemas
TOL_VE = 1e-6          # PATH no VE
GAP_TOL = 1e-5         # criterio do DW: gap relativo
KMAX = 500
DIRECT_RESLIM = 7200

VE_TOL_DIRECT = 1e-4   # calibrar com distDirectVE / distDWVE
VE_TOL_DW = 1e-2

PRINT_EVERY = 10
SHOW_GAMS_LOG_DIRECT = False

ws = GamsWorkspace(system_directory=GAMS_SYS_DIR, working_directory=WORKDIR)


def set_path_tol(suffix, idx, tol, extra=""):
    with open(wpath("jams." + suffix), "w") as f:
        f.write("subsolver path\nsubsolveropt %d\n%s" % (idx, extra))
    with open(wpath("path." + suffix), "w") as f:
        f.write("convergence_tolerance %s\n" % repr(float(tol)))


set_path_tol("op2", 2, TOL_MASTER)                 # mestre
set_path_tol("op3", 3, TOL_VE, "SharedEqu\n")      # VE
with open(wpath("path.op4"), "w") as f:            # subproblemas (solve ... using mcp)
    f.write("convergence_tolerance %s\n" % repr(float(TOL_SUB)))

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


def read_gams_par(db, name, shape):
    arr = np.zeros(shape)
    for rec in db[name]:
        idx = tuple(int(s) for s in rec.keys)
        arr[idx] = rec.value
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


def make_data(N, L):
    U = np.random.uniform(0.0, U_HI, (N, L))
    M = np.random.uniform(M_LO, M_HI, (N, L))
    b = np.random.uniform(B_LO, B_HI, (N, L))
    d = DEM_FRAC * U.sum()
    a = -P_ISO / (1.5 * d) ** 2
    return dict(N=N, L=L, U=U, M=M, b=b, d=d, a=a, P=P_ISO, U0=U0)


def static_text(D):
    """Sets, escalares e tabelas fixas da instancia (usado no direto, VE e subproblemas)."""
    N, L = D["N"], D["L"]
    f = io.StringIO()
    f.write("option limrow=0, limcol=0, solprint=off, sysout=on;\n"
            "set i / 0*%d /;\nset k / 0*%d /;\nalias (i,j);\nalias (k,kk);\n"
            "scalars P / %s /, a / %s /, d / %s /, U0 / %s /;\n"
            % (N - 1, L - 1, full(D["P"]), full(D["a"]), full(D["d"]), full(D["U0"])))
    write_delim(f, "U(i,k)", D["U"])
    write_delim(f, "M(i,k)", D["M"])
    write_delim(f, "b(i,k)", D["b"])
    return f.getvalue()


def Fagents(D, Q):
    Qt = Q.sum()
    S = Q.sum(axis=1)
    pr = D["a"] * Qt ** 2 + D["P"]
    return D["M"] * Q + D["b"] - pr - 2.0 * D["a"] * Qt * S[:, None]


def ls_multipliers(D, Q):
    """nu_i: media nas componentes livres; sem componente livre, um ponto do intervalo viavel."""
    F = Fagents(D, Q)
    U = D["U"]
    free = (Q > 1e-8 * U) & (Q < (1.0 - 1e-8) * U)
    cnt = free.sum(axis=1)
    nu_free = -np.where(free, F, 0.0).sum(axis=1) / np.maximum(cnt, 1)
    lo = np.where(Q <= 1e-8 * U, -F, -np.inf).max(axis=1)         # nu >= -F onde q = 0
    hi = np.where(Q >= (1.0 - 1e-8) * U, -F, np.inf).min(axis=1)  # nu <= -F onde q = U
    nu_bnd = np.where(np.isfinite(lo) & np.isfinite(hi), 0.5 * (lo + hi),
                      np.where(np.isfinite(lo), lo, hi))
    return np.where(cnt > 0, nu_free, nu_bnd)



def kkt_res(D, q0, Q, nu):
    """Residuo natural das KKT (norma inf), nu0 = -P (ISO interior), com viabilidade de g=0."""
    F = Fagents(D, Q)
    U = D["U"]
    rA = np.abs(Q - np.clip(Q - (F + nu[:, None]), 0.0, U))
    r0 = abs(q0 - min(max(q0 - 0.0, 0.0), D["U0"]))
    feas = abs(q0 + Q.sum() - D["d"]) / D["d"]
    return max(float(rA.max()), r0, feas)


def sub_residual(D, QM, nu, Y, y0, z0, x0):
    """Residuo natural dos VIs dos subproblemas (operador exato). Fora do tempo."""
    U, M, b, a, P = D["U"], D["M"], D["b"], D["a"], D["P"]
    R = QM.sum() - QM.sum(axis=1)
    Sy = Y.sum(axis=1)
    pi = a * (R + Sy) ** 2 + P + 2.0 * a * (R + Sy) * Sy
    G = M * Y + b - pi[:, None] + nu[:, None] + RHO_AG * (Y - QM)
    r_ag = float(np.abs(Y - np.clip(Y - G, 0.0, U)).max())
    g0 = z0 + RHO_ISO * (y0 - x0)
    r_iso = abs(y0 - min(max(y0 - g0, 0.0), D["U0"]))
    return max(r_ag, r_iso)


def pack_q(q0, Q):
    return np.concatenate([[q0], Q.ravel()])


# ------------------------------------------------------------ modelos GAMS
BODY_GNE = """
variables iso_obj, agent_obj(i);
positive variables q0, q(i,k);
equations iso_defobj, agent_defobj(i), dem0, dem(i);
q0.up = U0;
q.up(i,k) = U(i,k);
q.l(i,k) = 0.8*U(i,k);
iso_defobj.. iso_obj =E= P*q0
   + sum(i, 0.5*sum(k, M(i,k)*sqr(q(i,k))) + sum(k, b(i,k)*q(i,k)))
   - (a*sqr(sum((j,kk), q(j,kk))) + P)*sum((j,kk), q(j,kk));
agent_defobj(i).. agent_obj(i) =E= 0.5*sum(k, M(i,k)*sqr(q(i,k))) + sum(k, b(i,k)*q(i,k))
   - (a*sqr(sum((j,kk), q(j,kk))) + P)*sum(k, q(i,k));
dem0.. q0 + sum((j,kk), q(j,kk)) =E= d;
dem(i).. q0 + sum((j,kk), q(j,kk)) =E= d;
model m_oligop / iso_defobj, agent_defobj, dem0, dem /;
file empinfo / '%emp.info%' /;
put empinfo 'equilibrium' /;
put 'min', iso_obj, q0, iso_defobj, dem0 /;
loop (i,
  put 'min', agent_obj(i);
  loop (k, put q(i,k););
  put agent_defobj(i), dem(i) /;
);
putclose empinfo;
"""

# VE: variavel z (total gerado) para esparsidade + restricao compartilhada com visol
BODY_VEZ = """
variables iso_obj, agent_obj(i), z;
positive variables q0, q(i,k);
equations iso_defobj, agent_defobj(i), demand, defz;
q0.up = U0;
q.up(i,k) = U(i,k);
q.l(i,k) = 0.8*U(i,k);
z.l = sum((j,kk), q.l(j,kk));
iso_defobj.. iso_obj =E= P*q0
   + sum(i, 0.5*sum(k, M(i,k)*sqr(q(i,k))) + sum(k, b(i,k)*q(i,k)))
   - (a*sqr(z) + P)*z;
agent_defobj(i).. agent_obj(i) =E= 0.5*sum(k, M(i,k)*sqr(q(i,k))) + sum(k, b(i,k)*q(i,k))
   - (a*sqr(z) + P)*sum(k, q(i,k));
demand.. q0 + z =E= d;
defz.. z =E= sum((j,kk), q(j,kk));
model m_oligop / iso_defobj, agent_defobj, demand, defz /;
file empinfo / '%emp.info%' /;
put empinfo 'equilibrium' /;
put 'implicit z defz' /;
put 'visol demand' /;
put 'min', iso_obj, q0, iso_defobj, demand /;
loop (i,
  put 'min', agent_obj(i);
  loop (k, put q(i,k););
  put z, agent_defobj(i), demand /;
);
putclose empinfo;
"""

DIRECT_TAIL = """
m_oligop.optfile = %d;
m_oligop.reslim = %s;
solve m_oligop using emp;
scalar msd, ssd, tsd;
msd = m_oligop.modelstat;
ssd = m_oligop.solvestat;
tsd = m_oligop.resusd;
"""

MASTER_BODY = """
positive variables ty(c), tx(c);
ty.up(c) = 1; tx.up(c) = 1;
@WARM@
equations F(c), h0, hp(j);
F(c).. (P*q0c(c) + sum(cc, MM(c,cc)*ty(cc)) + bb(c)
   - (a*sqr(sum(cc, sumc(cc)*ty(cc))) + P)*sumc(c)
   - 2*a*sum(cc, sumc(cc)*ty(cc))*sum(i, Sic(c,i)*sum(cc, Sic(cc,i)*ty(cc))))/d =N= 0;
h0.. sum(cc, ty(cc)) =E= 1;
hp(j).. (sum(cc, ay(cc,j)*ty(cc)) + sum(cc, ax(cc,j)*tx(cc)))/d =E= 1;
model m / F, h0, hp /;
file annotations / '%emp.info%' /;
putclose annotations 'qvi F ty tx h0 hp';
m.optfile = 2;
solve m using emp;
scalar msm, ssm, tsm;
msm = m.modelstat;
ssm = m.solvestat;
tsm = m.resusd;
"""

SUB_BODY = """
option mcp=path;
positive variable y0;
y0.up = U0;
y0.l = x0;
equation f0;
f0.. z0 + rhoiso*(y0 - x0) =N= 0;
model m0 / f0.y0 /;
m0.optfile = 4;
solve m0 using mcp;
scalars ms0, ts0;
ms0 = m0.modelstat;
ts0 = m0.resusd;

positive variable y(k);
parameters Mi(k), bi(k), xi(k);
scalars Ri, nui;
equation Fy(k);
Fy(k).. Mi(k)*y(k) + bi(k) + nui + rhoag*(y(k) - xi(k))
        - (a*sqr(Ri + sum(kk, y(kk))) + P)
        - 2*a*(Ri + sum(kk, y(kk)))*sum(kk, y(kk)) =N= 0;
model msub / Fy.y /;
msub.optfile = 4;
parameters ysol(i,k), msol(i), tsol(i);
loop (i,
  Mi(k) = M(i,k);
  bi(k) = b(i,k);
  xi(k) = xk(i,k);
  Ri = Rr(i);
  nui = nuv(i);
  y.up(k) = U(i,k);
  y.l(k) = xk(i,k);
  solve msub using mcp;
  ysol(i,k) = y.l(k);
  msol(i) = msub.modelstat;
  tsol(i) = msub.resusd;
);
"""


# ------------------------------------------------------------ direto e VE
def run_direct(D, static, form, seed):
    """form: 'gne' (tabela, defaults do GAMS) ou 'vez' (VE, so conferencia)."""
    N, L = D["N"], D["L"]
    body, optf = {"gne": (BODY_GNE, 0), "vez": (BODY_VEZ, 3)}[form]
    fname = wpath("%s_%d.gms" % (form, seed))
    with open(fname, "w") as f:
        f.write(static)
        f.write(body)
        f.write(DIRECT_TAIL % (optf, repr(float(DIRECT_RESLIM))))

    out = dict(ok=False, t=None, ms=float("nan"), res=float("nan"), q=None, wall=float("nan"))
    print("seed=%d: %s..." % (seed, form), flush=True)
    job = ws.add_job_from_file(fname)
    t0 = time.time()
    try:
        log = run_job(job, SHOW_GAMS_LOG_DIRECT)
    except Exception as e:
        print("%s falhou: %s" % (form, repr(e)[:200]), flush=True)
        return out
    out["wall"] = time.time() - t0
    out["ms"] = read_scalar(job.out_db, "msd")
    tsd = read_scalar(job.out_db, "tsd")
    q0 = float(read_gams_var(job.out_db, "q0", ()))
    Q = read_gams_var(job.out_db, "q", (N, L))
    out["q"] = pack_q(q0, Q)
    out["res"] = kkt_res(D, q0, Q, ls_multipliers(D, Q))
    out["ok"] = out["ms"] in (1.0, 2.0)
    if out["ok"]:
        out["t"] = path_time(log, tsd)
    print("   [%s] t_PATH=%s (resusd=%.4f) wall=%.2fs modelstat=%s"
          % (form, out["t"], tsd, out["wall"], out["ms"]), flush=True)
    del job
    _cleanup_gams_iter_files()
    return out


# ------------------------------------------------------------ subproblemas: um MCP por jogador
def solve_players(D, static, QM, nuA, z0, x0, seed):
    N, L = D["N"], D["L"]
    R = QM.sum() - QM.sum(axis=1)
    fname = wpath("sub_iter.gms")
    with open(fname, "w") as f:
        f.write(static)
        f.write("scalars z0 / %s /, x0 / %s /, rhoiso / %s /, rhoag / %s /;\n"
                % (full(z0), full(x0), full(RHO_ISO), full(RHO_AG)))
        write_delim(f, "xk(i,k)", QM)
        write_vec(f, "nuv(i)", nuA)
        write_vec(f, "Rr(i)", R)
        f.write(SUB_BODY)
    job = ws.add_job_from_file(fname)
    log = run_job(job)
    y0 = float(read_gams_var(job.out_db, "y0", ()))
    Y = read_gams_par(job.out_db, "ysol", (N, L))
    msol = read_gams_par(job.out_db, "msol", (N,))
    ms0 = read_scalar(job.out_db, "ms0")
    fallback = float(read_gams_par(job.out_db, "tsol", (N,)).sum()) + read_scalar(job.out_db, "ts0")
    t = path_time(log, fallback)
    n_bad = int(np.sum(~np.isin(msol, (1.0, 2.0)))) + int(ms0 not in (1.0, 2.0))
    del job
    _cleanup_gams_iter_files()
    return y0, np.clip(Y, 0.0, D["U"]), n_bad, t, log, fallback


# ------------------------------------------------------------ DW para QVI
def run_dw(D, static, seed):
    N, L = D["N"], D["L"]
    U, M, b = D["U"], D["M"], D["b"]
    P, a, d, U0_ = D["P"], D["a"], D["d"], D["U0"]

    KC = KMAX + 3
    Q0 = np.zeros(KC)
    QA = np.zeros((KC, N, L))
    SIC = np.zeros((KC, N))
    SUMC = np.zeros(KC)
    BB = np.zeros(KC)
    MMF = np.zeros((KC, KC))

    def add_column(kk, q0, Q):
        Q0[kk] = q0
        QA[kk] = Q
        SIC[kk] = Q.sum(axis=1)
        SUMC[kk] = Q.sum()
        BB[kk] = float((b * Q).sum())
        row = (QA[:kk + 1] * M).reshape(kk + 1, -1) @ Q.ravel()
        MMF[:kk + 1, kk] = row
        MMF[kk, :kk + 1] = row

    # dois pontos iniciais, ambos com q0 + Q = d
    add_column(0, 0.0, DEM_FRAC * U)
    add_column(1, U0_, ((d - U0_) / U.sum()) * U)
    k = 2
    t_prev = np.array([1.0, 0.0])

    q0M, QM = 0.0, DEM_FRAC * U
    Tpath = Tsub = 0.0
    kkt_sub = 0.0
    n_bad_master = n_bad_sub = 0
    abs_gap_1 = None
    gap_rel = float("inf")
    res_dw = float("nan")
    stop_reason = "KMAX"
    master_file = wpath("mestre_iter.gms")

    print("seed=%d: DW..." % seed, flush=True)
    it = 0
    while k <= KMAX:
        it += 1

        # ---- mestre QVI
        ay = np.empty((k, N + 1))
        ax = np.empty((k, N + 1))
        ay[:, 0] = Q0[:k]
        ay[:, 1:] = SIC[:k]
        ax[:, 0] = SUMC[:k]
        ax[:, 1:] = Q0[:k, None] + SUMC[:k, None] - SIC[:k]
        warm = ("parameter t0(c) /\n" + ",\n".join("%d %s" % (j, full(v)) for j, v in enumerate(t_prev))
                + "\n/;\nty.l(c) = t0(c);\ntx.l(c) = t0(c);\n")
        with open(master_file, "w") as f:
            f.write("option limrow=0, limcol=0, solprint=off, sysout=on;\n"
                    "set c / 0*%d /;\nalias (c,cc);\nset j / 0*%d /;\nset i / 0*%d /;\n"
                    "scalars P / %s /, a / %s /, d / %s /;\n"
                    % (k - 1, N, N - 1, full(P), full(a), full(d)))
            write_vec(f, "q0c(c)", Q0[:k])
            write_vec(f, "sumc(c)", SUMC[:k])
            write_vec(f, "bb(c)", BB[:k])
            write_delim(f, "MM(c,cc)", MMF[:k, :k])
            write_delim(f, "ay(c,j)", ay)
            write_delim(f, "ax(c,j)", ax)
            write_delim(f, "Sic(c,i)", SIC[:k])
            f.write(MASTER_BODY.replace("@WARM@", warm))
        job = ws.add_job_from_file(master_file)
        log = run_job(job)
        tsm = read_scalar(job.out_db, "tsm")
        tm = path_time(log, tsm)
        Tpath += tm
        t = read_gams_var(job.out_db, "tx", (k,))
        marg = read_gams_var(job.out_db, "hp", (N + 1,), attr="marginal")
        ms = read_scalar(job.out_db, "msm")
        n_bad_master += int(ms not in (1.0, 2.0))
        del job
        _cleanup_gams_iter_files()
        if it == 1:
            print("   [mestre it=1] t_PATH=%.4f (resusd=%.4f)" % (tm, tsm), flush=True)
            with open(os.path.join(SOL_DIR, "log_mestre_1.txt"), "w") as f:
                f.write(log)

        t = np.clip(t, 0.0, None)
        t = t / t.sum() if t.sum() > 0 else np.full(k, 1.0 / k)
        q0M = float(t @ Q0[:k])
        QM = np.tensordot(t, QA[:k], axes=(0, 0))
        nuM = -marg                                  # nuM[0]: ISO; nuM[1:]: agentes
        res_dw = kkt_res(D, q0M, QM, ls_multipliers(D, QM))

        # ---- subproblema: um VI por jogador (PATH)
        zA = Fagents(D, QM) + nuM[1:, None]
        z0 = P + nuM[0]
        y0, YA, nb, ts, logs, ts_res = solve_players(D, static, QM, nuM[1:], z0, q0M, seed)
        Tsub += ts
        n_bad_sub += nb
        kkt_sub = max(kkt_sub, sub_residual(D, QM, nuM[1:], YA, y0, z0, q0M))
        if it == 1:
            print("   [sub it=1] t_PATH=%.4f (resusd=%.4f)" % (ts, ts_res), flush=True)
            with open(os.path.join(SOL_DIR, "log_sub_1.txt"), "w") as f:
                f.write(logs)

        # ---- gap
        GAP = float((zA * (YA - QM)).sum() + z0 * (y0 - q0M))
        if abs_gap_1 is None:
            abs_gap_1 = abs(GAP)
        gap_rel = abs(GAP) / (1.0 + abs_gap_1)

        if it == 1 or it % PRINT_EVERY == 0:
            print(" [DW] it=%4d k=%4d relgap=%.2e GAP=%.2e RES=%.2e PATH-mestres=%.2fs PATH-sub=%.2fs |z0|=%.2e"
                  % (it, k, gap_rel, GAP, res_dw, Tpath, Tsub, abs(z0)), flush=True)

        if gap_rel <= GAP_TOL:
            stop_reason = "gap"
            break
        if GAP >= 0.0:
            stop_reason = "GAP>=0"
            break

        add_column(k, y0, YA)
        t_prev = np.append(t, 0.0)
        k += 1

    return dict(it=it, stop=stop_reason, t=Tpath + Tsub, Tpath=Tpath, Tsub=Tsub,
                res=res_dw, kkt_sub=kkt_sub, bad_master=n_bad_master, bad_sub=n_bad_sub,
                q=pack_q(q0M, QM))


# ------------------------------------------------------------ uma semente
def ve_dist(q, q_ve):
    if q is None or q_ve is None:
        return None
    return float(np.abs(q - q_ve).max() / max(1.0, np.abs(q_ve).max()))


def run_one(N, L, seed):
    np.random.seed(seed)
    D = make_data(N, L)
    static = static_text(D)

    dc = run_direct(D, static, "gne", seed)
    ve = run_direct(D, static, "vez", seed)
    dw = run_dw(D, static, seed)

    dd = ve_dist(dc["q"] if dc["ok"] else None, ve["q"] if ve["ok"] else None)
    dwd = ve_dist(dw["q"], ve["q"] if ve["ok"] else None)

    print("\nseed=%d | DIRECT t_PATH=%s KKT=%.1e ms=%s | VE ms=%s | distVE direto=%s dw=%s"
          % (seed, dc["t"], dc["res"], dc["ms"], ve["ms"], dd, dwd), flush=True)
    print("         DW it=%d t=%.3f (PATH mestres=%.3f + PATH sub=%.3f) KKT=%.1e stop=%s | "
          "kktSub=%.1e mestre_ruim=%d sub_ruim=%d"
          % (dw["it"], dw["t"], dw["Tpath"], dw["Tsub"], dw["res"], dw["stop"],
             dw["kkt_sub"], dw["bad_master"], dw["bad_sub"]), flush=True)
    return dc, dw, dd, dwd


# ------------------------------------------------------------ main
print("energia | GAMS", GAMS_SYS_DIR, "| RHO_ISO =", RHO_ISO, "| TOL_SUB =", TOL_SUB,
      "| GAP_TOL =", GAP_TOL, "| WORKDIR =", WORKDIR, flush=True)

for (N_, L_) in SIZES:
    print("\n=== N=%d L=%d n=%d (QVI de dimensao %d) ===" % (N_, L_, N_ * L_, N_ * L_ + 1), flush=True)
    td, resDir, msDir = [], [], []
    tDW, itDW, tPath, tSub, kktSub, resDW, stopDW = [], [], [], [], [], [], []
    distDir, distDW, isVEdir, isVEdw = [], [], [], []

    for sd in SEEDS:
        dc, dw, dd, dwd = run_one(N_, L_, sd)
        td.append(dc["t"]); resDir.append(dc["res"]); msDir.append(dc["ms"])
        tDW.append(dw["t"]); itDW.append(dw["it"]); tPath.append(dw["Tpath"])
        tSub.append(dw["Tsub"]); kktSub.append(dw["kkt_sub"]); resDW.append(dw["res"])
        stopDW.append(dw["stop"])
        distDir.append(dd); distDW.append(dwd)
        isVEdir.append(None if dd is None else int(dd <= VE_TOL_DIRECT))
        isVEdw.append(None if dwd is None else int(dwd <= VE_TOL_DW))

    print("\n=== Vetores acumulados (N=%d, L=%d, n=%d) ===" % (N_, L_, N_ * L_))
    print("sementes =", list(SEEDS))
    print("td (PATH direto) =", td)
    print("msDir =", msDir)
    print("resDir (KKT direto) =", resDir)
    print("tDW (PATH mestres + PATH subproblemas) =", tDW)
    print("itDW =", itDW)
    print("tPath (PATH nos mestres) =", tPath)
    print("tSub (PATH nos subproblemas) =", tSub)
    print("kktSub (pior KKT dos subproblemas) =", kktSub)
    print("resDW (KKT do DW) =", resDW)
    print("stopDW =", stopDW)
    print("distDirectVE =", distDir)
    print("distDWVE =", distDW)
    print("isVE_direct (1 = igual ao VE) =", isVEdir)
    print("isVE_dw (1 = igual ao VE) =", isVEdw)
