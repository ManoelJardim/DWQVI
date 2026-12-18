"""
Walras. Tres metodos na mesma instancia:
  1. DIRETO : GAMS/EMP/PATH (referencia de solucao e de tempo).
  2. DW     : decomposicao de Dantzig-Wolfe para QVI; mestre no GAMS/PATH.
  3. ProQVI+: metodo primal-dual.
Subproblemas do DW e do ProQVI+, todos QPs resolvidos com OSQP (polish=False):

Tempos:
  t_dir   : tempo do PATH extraido do log do GAMS.
  t_dw    : PATH nos mestres + sum(info.solve_time) do OSQP.
            Fora: setup, update(q), escrita dos .gms, overhead de Python.
  t_pro   : sum(info.solve_time + info.update_time) do OSQP.
            Aqui a matriz A muda a cada iteracao (linha do preco), entao o
            update_time inclui a refatoracao e entra no tempo.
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
import scipy.sparse as sp
import osqp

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

KEEP_WORKDIR = False   # True: nao apaga a pasta ao sair (para ler .lst)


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
SIZES = [(50, 50)]
SEEDS = (1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20)
MU_LO, MU_HI = 0.1, 1.0
P_LO, P_HI = 0.5, 1.5
E_LO, E_HI = 0.5, 1.5
GAMMA_LO, GAMMA_HI = 0.1, 1.0
RHO_REL = 0.1                  # rho do mercado no DW = RHO_REL * C
RHO_CONS = 0.0

OSQP_EPS = 1e-10               # eps_abs = eps_rel (DW e ProQVI+)
OSQP_MAXITER = 200000

TOL_CRIT = 1e-6                # PATH no direto
TOL_MASTER = 1e-6              # PATH no mestre do DW
GAP_TOL = 1e-5                 # criterio do DW: gap relativo
KMAX = 1000
WARM_START = True
WARM_MULT = True
DIRECT_RESLIM = 3600
RUN_DIRECT = True
RUN_DW = True
RUN_PROQVI = True

# ProQVI+ (norma primal-dual <= 1e-3, r = 1.0)
PD_R = 1.0
PD_LAMBDA_X = 1.0
PD_LAMBDA_Y = 1.0
PD_TOL = 1e-3
PD_MAX_IT = 1500
PD_STAGNATION_WINDOW = 250
PD_STAGNATION_REL = 1e-3
PD_BLOWUP_EPS = 1e6
PD_VERBOSE = False

PRINT_EVERY = 10               # progresso do DW
PD_PRINT_EVERY = 100           # progresso do ProQVI+
SHOW_GAMS_LOG_DIRECT = False

ws = GamsWorkspace(system_directory=GAMS_SYS_DIR, working_directory=WORKDIR)

MASTER_TAIL = """positive variables
    ty(k) 'variable of interest'
    tx(k) 'parameter variable shadowing y'
;
ty.up(k) = 1; tx.up(k) = 1;
equations
    F(i) 'FOC for agent optimization models'
    g(j) 'define feasible set K(tx) for QVI'
    h 'define feasible set K(tx) for QVI'
;
F(i).. sum{k, A(i,k)*ty(k)} + b(i) =N= 0;
g(j).. sum{l,tx(l)*(sum{k, Q(j,l,k)*ty(k)})} - sum{k,tx(k)*Maux(k,j)} =L= 0;
h.. sum{l,ty(l)} =E= 1;
model m / F, h, g /;
file annotations / '%emp.info%' /;
putclose annotations 'qvi F ty tx h g' ;
@WARM@
m.optfile = 2;
solve m using emp;
scalar msm, ssm, tsm;
msm = m.modelstat;
ssm = m.solvestat;
tsm = m.resusd;
"""

DIRECT_TEMPLATE = """
variables iso_obj , agent_obj(i);
positive variables p(k) , x(i,k);

equations iso_defobj , agent_defobj(i), preco, rest(i);

iso_defobj.. iso_obj =E= sum(k,p(k)*sum(i,x(i,k)-ep(i,k)));
agent_defobj(i).. agent_obj(i)=E=-0.5*(sum((r,s),x(i,r)*Q(i,r,s)*x(i,s)))+sum(k,c(i,k)*x(i,k));
preco.. sum(k,p(k))=E=@PSUM@;
rest(i).. sum(k,p(k)*(x(i,k)-ep(i,k)))=L=0;

model m_oligop / iso_defobj , agent_defobj , preco , rest /;

file empinfo / '%emp.info%' /;

put empinfo 'equilibrium' /;
put 'max', iso_obj ,
loop (k, put p(k););
put iso_defobj , preco /;
loop (i,
  put 'max', agent_obj(i);
  loop (k, put x(i,k););
  put agent_defobj(i), rest(i) /; );
putclose empinfo;

@INIT_DIRECT@
m_oligop.optfile = 1;
m_oligop.reslim = @RESLIM@;
solve m_oligop using emp;
scalar msd, ssd, tsd;
msd = m_oligop.modelstat;
ssd = m_oligop.solvestat;
tsd = m_oligop.resusd;
"""


def set_path_tol(suffix, idx, tol):
    with open(wpath("jams." + suffix), "w") as f:
        f.write("subsolver path\nsubsolveropt %d\n" % idx)
    with open(wpath("path." + suffix), "w") as f:
        f.write("convergence_tolerance %s\n" % repr(float(tol)))


def set_master_tol(tol):
    set_path_tol("op2", 2, tol)


set_path_tol("opt", 1, TOL_CRIT)
set_master_tol(TOL_MASTER)

_NUM = r"([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)"
_PATH_TIME_PATTERNS = [
    re.compile(r"(?i)\btotal\s+time\s*[:=]\s*" + _NUM),
    re.compile(r"(?i)\bpath\s+time\s*[:=]\s*" + _NUM),
    re.compile(r"(?i)\bsolver\s+time\s*[:=]\s*" + _NUM),
]


def extract_path_time_from_log(log_text, fallback_sec):
    if log_text:
        for pat in _PATH_TIME_PATTERNS:
            matches = pat.findall(log_text)
            if matches:
                try:
                    return float(matches[-1])
                except ValueError:
                    pass
    return float(fallback_sec) if np.isfinite(fallback_sec) else float("nan")


def run_gams_job_capturing_log(job, echo_stdout=False):
    buf = io.StringIO()

    class _Tee:
        def write(self, s):
            buf.write(s)
            if echo_stdout and s:
                sys.stdout.write(s)
            return len(s)

        def flush(self):
            if echo_stdout:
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


def make_Q_gram(P, mu):
    M = np.random.randn(P, P)
    Q = (M.T @ M) / P + mu * np.eye(P)
    return 0.5 * (Q + Q.T)


def structured_instance(C, P, psum):
    mu_vec = np.random.uniform(MU_LO, MU_HI, C)
    Q = np.empty((C, P, P))
    for i in range(C):
        Q[i] = make_Q_gram(P, mu_vec[i])

    E = np.random.uniform(E_LO, E_HI, (C, P))
    gamma = np.random.uniform(GAMMA_LO, GAMMA_HI, (C, P))
    x_unc = E + gamma
    bC = -np.einsum("ipq,iq->ip", Q, x_unc)

    p0 = np.full(P, psum / P, dtype=float)
    X0 = E.copy()

    p1 = np.random.uniform(P_LO, P_HI, P)
    p1 *= psum / p1.sum()

    X1 = E.copy()
    k_hi = int(np.argmax(p1))
    k_lo = int(np.argmin(p1))
    if p1[k_hi] > p1[k_lo] + 1e-8:
        for i in range(C):
            d_lo = min(0.25 * E[i, k_lo], 0.25 * E[i, k_hi] * (p1[k_hi] / p1[k_lo]))
            d_hi = d_lo * (p1[k_lo] / p1[k_hi])
            X1[i, k_lo] -= d_lo
            X1[i, k_hi] += d_hi
    else:
        for i in range(C):
            d = 0.1 * min(E[i, 0], E[i, 1])
            X1[i, 0] -= d
            X1[i, 1] += d
    return Q, bC, E, (p0, X0), (p1, X1)


def proj_simplex(v, s=1.0):
    """Projecao exata por ordenacao. So como reserva se o OSQP falhar."""
    v = np.asarray(v, dtype=float).ravel()
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - s
    ind = np.arange(1, v.size + 1)
    cond = u - css / ind > 0
    theta = css[cond][-1] / ind[cond][-1]
    return np.maximum(v - theta, 0.0)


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


def write_table3(f, name, T):
    a, b_, c_ = T.shape
    assert np.all(np.isfinite(T))
    W = 24
    rw = len(str(a - 1)) + 1 + len(str(b_ - 1)) + 2
    header_cols = " " * rw + "".join(str(m).rjust(W) for m in range(c_)) + "\n"
    data = T.tolist()
    chunks = ["table " + name + "\n", header_cols]
    for ia in range(a):
        slice_ia = data[ia]
        for ib in range(b_):
            prefix = (str(ia) + "." + str(ib)).ljust(rw)
            vals = "".join(("%.16g" % v).rjust(W) for v in slice_ia[ib])
            chunks.append(prefix + vals + "\n")
    chunks.append(";\n\n")
    f.writelines(chunks)


def warm_block(t_prev, lam_prev):
    parts = []
    if WARM_START:
        t_entries = ",\n".join("%d %s" % (j, full(v)) for j, v in enumerate(t_prev))
        parts.append("parameter t0(k) /" + t_entries + "/;\n"
                     "ty.l(k) = t0(k);\ntx.l(k) = t0(k);\n")
    if WARM_MULT:
        lam_entries = ",\n".join("%d %s" % (j, full(v)) for j, v in enumerate(lam_prev))
        parts.append("parameter lam0(j) /" + lam_entries + "/;\n"
                     "g.m(j) = -lam0(j);\n")
    return "".join(parts)


def qp_kkt(Q, q, x):
    return float(np.max(np.abs(np.minimum(x, Q @ x + q))))


def kkt_residuals_pc(p, X, lam, Q, bC, E, psum):
    C, P = X.shape
    z = (E.sum(axis=0) - X.sum(axis=0)) / C
    nu = z.min()
    r_p = float(np.max(np.abs(np.minimum(p, z - nu))))
    r_s = float(abs(p.sum() - psum) / P)
    bud = (X - E) @ p / P
    mu = np.einsum("ipq,iq->ip", Q, X) + bC + lam[:, None] * p[None, :]
    r_x = float(np.max(np.abs(np.minimum(X, mu))))
    r_l = float(np.max(np.abs(np.minimum(lam, -bud))))
    return max(r_p, r_s, r_x, r_l)


# ------------------------------------------------------------ OSQP: modelos
def osqp_new(P_upper, A, l, u):
    pr = osqp.OSQP()
    pr.setup(P_upper, np.zeros(P_upper.shape[0]), A, l, u,
             eps_abs=OSQP_EPS, eps_rel=OSQP_EPS, polish=False,
             max_iter=OSQP_MAXITER, verbose=False)
    return pr


def make_market_qp(P, psum):
    """min 0.5||y - v||^2  s.a. y >= 0, sum(y) = psum. So q = -v muda."""
    A = sp.vstack([sp.eye(P), sp.csc_matrix(np.ones((1, P)))], format="csc")
    l = np.concatenate([np.zeros(P), [psum]])
    u = np.concatenate([np.full(P, np.inf), [psum]])
    return osqp_new(sp.eye(P, format="csc"), A, l, u)


def info_time(res, with_update):
    t = float(getattr(res.info, "solve_time", 0.0))
    if with_update:
        t += float(getattr(res.info, "update_time", 0.0))
    return t


def project_market(model, v, psum, stat, tim, with_update):
    model.update(q=-np.ascontiguousarray(v, dtype=float))
    res = model.solve()
    tim["solve"] += info_time(res, with_update)
    y = res.x
    if str(res.info.status) != "solved" or y is None or not np.all(np.isfinite(y)):
        stat["bad_mkt"] += 1
        return proj_simplex(v, psum)       # reserva; tempo nao contado
    y = np.maximum(y, 0.0)
    s = y.sum()
    if s <= 0.0:
        stat["bad_mkt"] += 1
        return proj_simplex(v, psum)
    return y * (psum / s)


# ------------------------------------------------------------ 1. DIRETO
DIRECT_CACHE = {}


def run_direct(C, P, seed, Q, bC, E, col0, PSUM):
    key = (C, P, seed, MU_LO, MU_HI, GAMMA_LO)
    if key in DIRECT_CACHE:
        return DIRECT_CACHE[key]
    dc = dict(ok=False, t=None, res=float("nan"), ms=float("nan"),
              p=None, X=None, wall=float("nan"))
    if not RUN_DIRECT:
        DIRECT_CACHE[key] = dc
        return dc

    p_i, X_i = col0
    header = ("option limrow=0, limcol=0, solprint=off, sysout=on;\n"
              "set i / 0*%d /;\nset k / 0*%d /;\n"
              "Alias (r,k);\nAlias (s,k);\nAlias (i,j);\n\n" % (C - 1, P - 1))
    p_e = ",\n".join("%d %s" % (k, full(v)) for k, v in enumerate(p_i))
    x_e = ",\n".join("%d.%d %s" % (i, k, full(X_i[i, k]))
                     for i in range(C) for k in range(P))
    init = ("parameter p_init(k) /" + p_e + "/;\n"
            "parameter x_init(i,k) /" + x_e + "/;\n"
            "p.l(k) = p_init(k);\nx.l(i,k) = x_init(i,k);\n")
    texto = (DIRECT_TEMPLATE.replace("@INIT_DIRECT@", init)
             .replace("@PSUM@", repr(PSUM))
             .replace("@RESLIM@", repr(float(DIRECT_RESLIM))))
    fname = wpath("direto_%d.gms" % seed)
    with open(fname, "w") as f:
        f.write(header)
        write_delim(f, "c(i,k)", -bC)
        write_delim(f, "ep(i,k)", E)
        write_table3(f, "Q(i,r,s)", Q)
        f.write(texto)

    print("seed=%d: direct..." % seed, flush=True)
    job = ws.add_job_from_file(fname)
    t0 = time.time()
    try:
        log = run_gams_job_capturing_log(job, echo_stdout=SHOW_GAMS_LOG_DIRECT)
    except Exception as e:
        print("direct falhou:", repr(e)[:200], flush=True)
        DIRECT_CACHE[key] = dc
        return dc
    dc["wall"] = time.time() - t0
    ms = read_scalar(job.out_db, "msd")
    tsd = read_scalar(job.out_db, "tsd")
    t_path = extract_path_time_from_log(log, tsd)
    X = read_gams_var(job.out_db, "x", (C, P))
    p = read_gams_var(job.out_db, "p", (P,))
    lam_raw = read_gams_var(job.out_db, "rest", (C,), attr="marginal")
    res = min(kkt_residuals_pc(p, X, sg * lam_raw, Q, bC, E, PSUM) for sg in (1.0, -1.0))
    ok = ms in (1.0, 2.0) and np.isfinite(t_path)
    dc.update(ok=ok, t=(float(t_path) if ok else None), res=res, ms=ms, p=p, X=X)
    _cleanup_gams_iter_files()
    DIRECT_CACHE[key] = dc
    return dc


# ------------------------------------------------------------ 2. DW
def run_dw(C, P, seed, A1, bC, Mep, col0, col1, PSUM):
    RHO_MKT = RHO_REL * C
    Esum = Mep.sum(axis=0)
    Qeff = np.ascontiguousarray(A1 + RHO_CONS * np.eye(P)[None, :, :], dtype=float)

    # modelos OSQP persistentes (so q muda)
    t_set0 = time.perf_counter()
    A_c = sp.eye(P, format="csc")
    lo_c, up_c = np.zeros(P), np.full(P, np.inf)
    cons = [osqp_new(sp.csc_matrix(np.triu(Qeff[i])), A_c, lo_c, up_c) for i in range(C)]
    mkt = make_market_qp(P, PSUM)
    T_setup = time.perf_counter() - t_set0

    stat = dict(bad=0, bad_mkt=0)
    tim = dict(solve=0.0, wall=0.0)
    diag = [False]

    def solve_consumers(q_all, x_fallback):
        X = np.empty((C, P))
        for i in range(C):
            cons[i].update(q=np.ascontiguousarray(q_all[i], dtype=float))
            tw = time.perf_counter()
            res = cons[i].solve()
            tw = time.perf_counter() - tw
            tim["solve"] += info_time(res, False)
            if not diag[0]:
                diag[0] = True
                print("[diag DW] info.solve_time=%s | wall solve()=%.6f s | campos: %s"
                      % (getattr(res.info, "solve_time", "n/d"), tw,
                         [a for a in dir(res.info) if "time" in a]), flush=True)
            xi = res.x
            if str(res.info.status) != "solved":
                stat["bad"] += 1
            if xi is None or not np.all(np.isfinite(xi)):
                xi = x_fallback[i]
            X[i] = np.maximum(xi, 0.0)
        return X

    KCAP = KMAX + 3
    S0 = np.zeros((KCAP, P))
    SX = np.zeros((KCAP, C, P))
    Ma = np.zeros((C, KCAP, KCAP))

    def add_column(kk, p_vec, X_mat):
        S0[kk] = p_vec
        SX[kk] = X_mat
        Ma[:, :kk + 1, kk] = np.einsum("lp,ip->il", S0[:kk + 1], SX[kk])
        if kk > 0:
            Ma[:, kk, :kk] = np.einsum("p,mip->im", S0[kk], SX[:kk])

    add_column(0, col0[0], col0[1])
    add_column(1, col1[0], col1[1])
    k = 2
    t_prev = np.array([1.0, 0.0])
    lam_prev = np.zeros(C)
    set_master_tol(TOL_MASTER)

    n_bad = 0
    Tmaster_path = 0.0
    kkt_sub_max = 0.0
    stop_reason = "KMAX"
    res_dw = float("nan")
    gap_rel = float("inf")
    abs_gap_1 = None
    pM = col0[0].copy()
    XM = col0[1].copy()
    master_file = wpath("mestre_iter.gms")

    print("seed=%d: DW (OSQP, setup=%.3fs, fora de t_dw)..." % (seed, T_setup), flush=True)
    it = 0
    while k <= KMAX:
        it += 1
        S0k = S0[:k]
        SXk = SX[:k]
        SumX = SXk.sum(axis=1)
        QX = np.empty_like(SXk)
        for i in range(C):
            QX[:, i, :] = SXk[:, i, :] @ A1[i]
        Ait = -(S0k @ SumX.T) + SXk.reshape(k, C * P) @ QX.reshape(k, C * P).T
        bit = S0k @ Esum + SXk.reshape(k, C * P) @ bC.reshape(C * P)
        Maux = S0k @ Mep.T
        header_m = ("option limrow=0, limcol=0, solprint=off, sysout=on;\n"
                    "set j / 0*%d /;\nset k / 0*%d /;\nset u / 0*1 /;\n"
                    "alias(k,i);\nalias(k,l);\n\n" % (C - 1, k - 1))
        tail = MASTER_TAIL.replace(
            "@WARM@", warm_block(np.clip(t_prev, 0.0, 1.0), np.maximum(lam_prev, 0.0)))
        b_entries = ",\n".join("%d %s" % (r, full(bit[r])) for r in range(k))
        with open(master_file, "w") as f:
            f.write(header_m)
            write_delim(f, "A(i,k)", Ait)
            write_delim(f, "Maux(k,j)", Maux)
            write_table3(f, "Q(j,l,k)", Ma[:, :k, :k])
            f.write("parameters\nb(i)/" + b_entries + "/;\n")
            f.write(tail)

        job1 = ws.add_job_from_file(master_file)
        log1 = run_gams_job_capturing_log(job1, echo_stdout=False)
        tsm = read_scalar(job1.out_db, "tsm")
        tm_i = extract_path_time_from_log(log1, tsm)
        if np.isfinite(tm_i):
            Tmaster_path += tm_i
        t = read_gams_var(job1.out_db, "tx", (k,))
        lam = -read_gams_var(job1.out_db, "g", (C,), attr="marginal")
        ms = read_scalar(job1.out_db, "msm")
        if not (np.isnan(ms) or ms in (1.0, 2.0)):
            n_bad += 1
        del job1
        _cleanup_gams_iter_files()

        if not (np.all(np.isfinite(t)) and np.all(np.isfinite(lam))):
            t = np.full(k, 1.0 / k, dtype=float)
            lam = np.zeros(C, dtype=float)

        pM = t @ S0k
        XM = np.tensordot(t, SXk, axes=(0, 0))
        res_dw = kkt_residuals_pc(pM, XM, lam, A1, bC, Mep, PSUM)

        lam_p = lam[:, None] * pM[None, :]
        grad_c = np.einsum("ipq,iq->ip", A1, XM) + bC + lam_p
        q_all = bC + lam_p
        if RHO_CONS > 0:
            q_all = q_all - RHO_CONS * XM

        t2 = time.perf_counter()
        xs_cons = solve_consumers(q_all, XM)
        zk = Esum - XM.sum(axis=0)
        p_new = project_market(mkt, pM - zk / RHO_MKT, PSUM, stat, tim, False)
        tim["wall"] += time.perf_counter() - t2

        kkt_sub_max = max(kkt_sub_max,
                          max(qp_kkt(Qeff[i], q_all[i], xs_cons[i]) for i in range(C)))

        GAP = float(zk @ (p_new - pM)) + float(np.sum(grad_c * (xs_cons - XM)))
        if abs_gap_1 is None:
            abs_gap_1 = abs(GAP)
        gap_rel = abs(GAP) / (1.0 + abs_gap_1)

        if it == 1 or it % PRINT_EVERY == 0:
            print("  [DW] it=%4d k=%4d relgap=%.2e PATH=%.2fs Ts(solve)=%.3fs Ts(wall)=%.3fs"
                  % (it, k, gap_rel, Tmaster_path, tim["solve"], tim["wall"]), flush=True)

        if gap_rel <= GAP_TOL:
            stop_reason = "gap"
            break

        add_column(k, p_new, xs_cons)
        t_prev = np.clip(np.append(t, 0.0), 0.0, 1.0)
        lam_prev = np.maximum(lam.copy(), 0.0)
        k += 1

    conv = stop_reason == "gap"
    return dict(conv=conv, it=it, stop=stop_reason,
                t=(Tmaster_path + tim["solve"]) if conv else None,
                Tpath=Tmaster_path, Ts=tim["solve"], Ts_wall=tim["wall"],
                setup=T_setup, res=res_dw, kkt_sub=kkt_sub_max,
                bad=stat["bad"], bad_mkt=stat["bad_mkt"], n_bad_master=n_bad,
                p=pM, X=XM)


# ------------------------------------------------------------ 3. ProQVI+
def build_proqvi_osqp(Q, P, r):
    """Um modelo por consumidor. A = [I; p'] com padrao de esparsidade fixo
    (a linha do preco e' densa e explicita, mesmo se algum p_j = 0)."""
    C = Q.shape[0]
    indptr = np.arange(0, 2 * P + 1, 2)
    indices = np.empty(2 * P, dtype=np.int32)
    indices[0::2] = np.arange(P)
    indices[1::2] = P
    A = sp.csc_matrix((np.ones(2 * P), indices, indptr), shape=(P + 1, P))
    l = np.concatenate([np.zeros(P), [-np.inf]])
    u = np.concatenate([np.full(P, np.inf), [1.0]])
    models, diagH = [], []
    for i in range(C):
        Hi = 0.5 * (Q[i] + Q[i].T) + r * np.eye(P)
        models.append(osqp_new(sp.csc_matrix(np.triu(Hi)), A.copy(), l.copy(), u.copy()))
        diagH.append(np.maximum(np.diag(Hi), 1e-12))
    return models, diagH


def run_proqvi_plus(Q, bC, E, psum, p_init, X_init, seed):
    C, P = X_init.shape
    mean_E = E.mean(axis=0)
    r = float(PD_R)
    inv_r = 1.0 / r
    lx = float(PD_LAMBDA_X)
    ly = float(PD_LAMBDA_Y)

    t_s0 = time.perf_counter()
    cons, diagH = build_proqvi_osqp(Q, P, r)
    mkt = make_market_qp(P, psum)
    T_setup = time.perf_counter() - t_s0

    tim = dict(solve=0.0, wall=0.0)
    stat = dict(bad=0, bad_mkt=0)
    diag = [False]

    p_curr = np.asarray(p_init, dtype=float).copy()
    X_curr = np.asarray(X_init, dtype=float).copy()
    y_p = np.zeros(P)
    y_X = np.zeros((C, P))
    lam_hat = np.zeros(C)

    print("seed=%d: ProQVI+ (OSQP, setup=%.3fs, fora de t_pro)..." % (seed, T_setup), flush=True)
    status, epsilon, eps_hist, it = "max_iter", np.inf, [], 0
    t0_wall = time.perf_counter()
    for it in range(1, PD_MAX_IT + 1):
        p_set = p_curr - inv_r * y_p
        budgets = E @ p_set
        q_all = bC - y_X - r * X_curr
        has_budget = float(np.linalg.norm(p_set)) > 1e-14

        ax = np.empty(2 * P)
        ax[0::2] = 1.0
        ax[1::2] = p_set

        t2 = time.perf_counter()
        X_hat = np.empty_like(X_curr)
        for i in range(C):
            u = np.concatenate([np.full(P, np.inf),
                                [float(budgets[i]) if has_budget else np.inf]])
            cons[i].update(q=np.ascontiguousarray(q_all[i], dtype=float), Ax=ax, u=u)
            res = cons[i].solve()
            tim["solve"] += info_time(res, True)    # inclui refatoracao (A muda)
            if not diag[0]:
                diag[0] = True
                print("[diag ProQVI] solve_time=%s update_time=%s campos=%s"
                      % (getattr(res.info, "solve_time", "n/d"),
                         getattr(res.info, "update_time", "n/d"),
                         [a for a in dir(res.info) if "time" in a]), flush=True)
            xi = res.x
            if str(res.info.status) != "solved" or xi is None or not np.all(np.isfinite(xi)):
                stat["bad"] += 1
                X_hat[i] = np.maximum(-q_all[i] / diagH[i], 0.0)
                lam_hat[i] = 0.0
            else:
                X_hat[i] = np.maximum(xi, 0.0)
                lam_hat[i] = max(float(res.y[-1]), 0.0) if has_budget else 0.0

        mean_excess_demand = X_hat.mean(axis=0) - mean_E
        p_hat = project_market(mkt, p_curr + (y_p + mean_excess_demand) / r,
                               psum, stat, tim, True)
        tim["wall"] += time.perf_counter() - t2

        p_next = (1.0 - lx) * p_curr + (lx / 2.0) * (p_hat + p_curr - inv_r * y_p)
        X_next = (1.0 - lx) * X_curr + (lx / 2.0) * (X_hat + X_curr - inv_r * y_X)
        y_p_next = y_p - (ly * r / 2.0) * (p_hat - p_curr + inv_r * y_p)
        y_X_next = y_X - (ly * r / 2.0) * (X_hat - X_curr + inv_r * y_X)

        primal_step = float(np.hypot(np.linalg.norm(p_next - p_curr),
                                     np.linalg.norm(X_next - X_curr)))
        dual_step = float(np.hypot(np.linalg.norm(y_p_next - y_p),
                                   np.linalg.norm(y_X_next - y_X)))
        epsilon = primal_step + inv_r * dual_step
        if PD_VERBOSE:
            print("error=", epsilon)
        p_curr, X_curr = p_next, X_next
        y_p, y_X = y_p_next, y_X_next

        if it % PD_PRINT_EVERY == 0:
            print("  [PD] it=%4d eps=%.2e Ts(solve+update)=%.3fs"
                  % (it, epsilon, tim["solve"]), flush=True)

        if not np.isfinite(epsilon) or epsilon > PD_BLOWUP_EPS:
            status = "diverged"
            break
        if epsilon <= PD_TOL:
            status = "converged"
            break
        eps_hist.append(epsilon)
        if len(eps_hist) >= PD_STAGNATION_WINDOW:
            win = np.asarray(eps_hist[-PD_STAGNATION_WINDOW:], dtype=float)
            if win.min() > PD_TOL * 10.0 and (win.max() - win.min()) <= PD_STAGNATION_REL * max(win.max(), 1.0):
                status = "stagnated"
                break

    t_wall = time.perf_counter() - t0_wall
    res_kkt = kkt_residuals_pc(p_curr, X_curr, lam_hat, Q, bC, E, psum)
    conv = status == "converged"
    return dict(p=p_curr, X=X_curr, conv=conv, status=status, eps=epsilon,
                it=(it if conv else None), it_raw=it,
                t=(tim["solve"] if conv else None), Ts_wall=tim["wall"],
                t_wall_loop=t_wall, setup=T_setup, res=res_kkt,
                bad=stat["bad"], bad_mkt=stat["bad_mkt"])


# ------------------------------------------------------------ uma semente
def dist_to_direct(r, dc):
    if r is None or dc["p"] is None or r.get("p") is None:
        return float("nan"), float("nan")
    dp = float(np.linalg.norm(r["p"] - dc["p"]))
    dXr = float(np.linalg.norm(r["X"] - dc["X"], ord="fro")
                / np.linalg.norm(dc["X"], ord="fro"))
    return dp, dXr


def fmt(x, f="%.4f"):
    return "None" if x is None else (f % x)


def run_one(C, P, seed):
    PSUM = float(P)
    np.random.seed(seed)
    Q, bC, E, col0, col1 = structured_instance(C, P, PSUM)

    dc = run_direct(C, P, seed, Q, bC, E, col0, PSUM)
    dw = run_dw(C, P, seed, Q, bC, E, col0, col1, PSUM) if RUN_DW else None
    pd_ = (run_proqvi_plus(Q, bC, E, PSUM, col0[0], col0[1], seed)
           if RUN_PROQVI else None)

    dp_dw, dX_dw = dist_to_direct(dw, dc)
    dp_pd, dX_pd = dist_to_direct(pd_, dc)

    print("\nseed=%d | DIRECT t_PATH=%s KKT=%.1e modelstat=%s"
          % (seed, fmt(dc["t"]), dc["res"], dc["ms"]), flush=True)
    if dw is not None:
        print("  DW      it=%4d t=%s (PATH=%.2f + Ts=%.3f) KKT=%.1e stop=%s bad_master=%d | "
              "kkt_sub=%.1e nao_solved=%d mkt=%d | ref: setup=%.3f Ts_wall=%.2f | "
              "dp=%.1e dX_rel=%.1e"
              % (dw["it"], fmt(dw["t"]), dw["Tpath"], dw["Ts"], dw["res"], dw["stop"],
                 dw["n_bad_master"], dw["kkt_sub"], dw["bad"], dw["bad_mkt"],
                 dw["setup"], dw["Ts_wall"], dp_dw, dX_dw), flush=True)
    if pd_ is not None:
        print("  ProQVI+ it=%s t=%s KKT=%.1e status=%s eps=%.1e | nao_solved=%d mkt=%d | "
              "ref: setup=%.3f Ts_wall=%.2f loop_wall=%.2f | dp=%.1e dX_rel=%.1e"
              % (pd_["it"], fmt(pd_["t"]), pd_["res"], pd_["status"], pd_["eps"],
                 pd_["bad"], pd_["bad_mkt"], pd_["setup"], pd_["Ts_wall"],
                 pd_["t_wall_loop"], dp_pd, dX_pd), flush=True)
    return dc, dw, pd_


# ------------------------------------------------------------ main
print("osqp", getattr(osqp, "__version__", "?"), "| GAMMA_LO =", GAMMA_LO,
      "| OSQP eps =", OSQP_EPS, "| polish=False", flush=True)

for (C_, P_) in SIZES:
    print("\n=== C=%d P=%d n=%d | rho_mkt=%.2f*C ===" % (C_, P_, P_ * (C_ + 1), RHO_REL),
          flush=True)
    td, tDW, itDW, tPath, tSub, tSubWall, kktSub = [], [], [], [], [], [], []
    tPD, itPD, resDW, resPD, resDir = [], [], [], [], []
    for sd in SEEDS:
        dc, dw, pd_ = run_one(C_, P_, sd)
        td.append(dc["t"])
        resDir.append(dc["res"])
        if dw is not None:
            tDW.append(dw["t"]); itDW.append(dw["it"]); tPath.append(dw["Tpath"])
            tSub.append(dw["Ts"]); tSubWall.append(dw["Ts_wall"])
            kktSub.append(dw["kkt_sub"]); resDW.append(dw["res"])
        if pd_ is not None:
            tPD.append(pd_["t"]); itPD.append(pd_["it"]); resPD.append(pd_["res"])

    print("\n=== Vetores acumulados (C=%d, P=%d) ===" % (C_, P_))
    print("td      (PATH direto)               =", td)
    print("resDir  (KKT direto)                =", resDir)
    print("tDW     (PATH mestres + solve OSQP) =", tDW)
    print("itDW                                =", itDW)
    print("tPath   (PATH nos mestres)          =", tPath)
    print("tSub    (solve_time OSQP, DW)       =", tSub)
    print("tSubWall(ref: parede subproblemas)  =", tSubWall)
    print("kktSub  (pior KKT dos QPs)          =", kktSub)
    print("resDW   (KKT do DW)                 =", resDW)
    print("tPD     (solve+update OSQP)         =", tPD)
    print("itPD                                =", itPD)
    print("resPD   (KKT do ProQVI+)            =", resPD)
