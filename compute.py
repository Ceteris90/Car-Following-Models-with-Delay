"""All numerics behind the paper's figures. Each job writes one file data/<job>.npz and is
skipped if that file already exists (delete it to recompute).

    python compute.py              # every missing job
    python compute.py plane_C      # one job

Class codes used everywhere: 0 string stable, 1 cuu, 2 au, 3 cdu, 4 locally unstable.
"""
import sys, pathlib, warnings, multiprocessing as mp
import numpy as np
from scipy.optimize import brentq, minimize_scalar
warnings.filterwarnings("ignore")
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from core import Model, V, dV
from fast import Fast
from gen_model import LinCF, idm_lin, idm_equilibrium, idm_acc, IDM_CAR
from onset import f as onset_f

DATA = HERE / "data"
CLASSES = ["stable", "cuu", "au", "cdu", "local"]
MODELS = "ABC"                       # A: tau_h = tau; B: tau_h = tau_v = tau; C: tau_v = tau

# ---------------------------------------------------------------- physical-unit models
HT = dict(kappa=0.85, V1=6.75, V2=7.91, C1=0.13, C2=1.57, l=5.0)   # Helbing & Tilch (1998), s = gap
IDM_CAV = dict(IDM_CAR, a=2.0, T=1.0)

def ht_V(s):  return HT["V1"] + HT["V2"] * np.tanh(HT["C1"] * s - HT["C2"])
def ht_dV(s): return HT["V2"] * HT["C1"] / np.cosh(HT["C1"] * s - HT["C2"]) ** 2

def idm_derivs(rho, p):
    """F_h, F_v, F_r of the IDM at the equilibrium of density rho (veh/m)."""
    s, v = idm_equilibrium(rho, p); e = 1e-6
    d = lambda f: (f(e) - f(-e)) / (2 * e)
    return (d(lambda h: idm_acc(s + h, v, 0, p)), d(lambda h: idm_acc(s, v + h, 0, p)),
            d(lambda h: idm_acc(s, v, h, p)))

# ---------------------------------------------------------------- one point of a map
def system(spec, x, y):
    """Linear model at map point (x, y); has .classify() and .rightmost(xi)."""
    kind = spec[0]
    if kind == "plane":                       # x = h_e, y = a, fixed model and tau
        _, k, tau = spec; return Fast(Model(y, x, tau, k))
    if kind == "tau":                         # x = tau, y = a, h_e = 2
        _, k = spec; return Fast(Model(y, 2.0, x, k))
    if kind == "delays":                      # x = tau_h, y = tau_v, h_e = 2
        _, a = spec; return LinCF(a * dV(2.0), -a, 0.0, x, y, 0.0, c=V(2.0) / 2.0)
    if kind == "phys":                        # physical units; x = gap s (m) or rho (veh/km), y = tau (s)
        _, family, k = spec
        th, tv, tr = delays(k, y)
        if family == "ovm":
            kap = HT["kappa"]; return LinCF(kap * ht_dV(x), -kap, 0.0, th, tv, tr, c=ht_V(x) / (x + HT["l"]))
        return idm_lin(x / 1000, y, IDM_CAR if family == "idm" else IDM_CAV, th=th, tv=tv, tr=tr)
    raise ValueError(kind)

def delays(k, tau):
    """(tau_h, tau_v, tau_r) of model k: A delays the leader information (gap and relative speed),
    B everything, C only the own speed."""
    return {"A": (tau, 0.0, tau), "B": (tau, tau, tau), "C": (0.0, tau, 0.0)}[k]

def classify(args):
    spec, x, y = args
    try: return CLASSES.index(system(spec, x, y).classify()["class"])
    except Exception: return -1

def classify_full(args):
    spec, x, y = args
    try: return system(spec, x, y).classify()
    except Exception: return {"class": "err"}

def platoon(args):
    spec, x, y = args
    return system(spec, x, y).rightmost(-40j).real      # > 0: locally unstable

# ---------------------------------------------------------------- adaptive class map
def class_map(spec, xr, yr, pool, n0=31, levels=2):
    """Class on an n0 x n0 grid, refined `levels` times (2n - 1 each) only where the
    corners of a cell disagree. Also returns the continuous platoon eigenvalue P."""
    xs, ys = np.linspace(*xr, n0), np.linspace(*yr, n0)
    C = np.array(pool.map(classify, [(spec, x, y) for y in ys for x in xs])).reshape(n0, n0)
    for _ in range(levels):
        n = 2 * C.shape[0] - 1
        xs, ys = np.linspace(*xr, n), np.linspace(*yr, n)
        F = np.full((n, n), -9); F[::2, ::2] = C
        todo = []
        for i in range(n):
            for j in range(n):
                if F[i, j] != -9: continue
                corners = {F[a, b] for a in {i - i % 2, i + i % 2} for b in {j - j % 2, j + j % 2}}
                if len(corners) == 1: F[i, j] = corners.pop()
                else: todo.append((i, j))
        for (i, j), c in zip(todo, pool.map(classify, [(spec, xs[j], ys[i]) for i, j in todo])):
            F[i, j] = c
        C = F
    P = np.array(pool.map(platoon, [(spec, x, y) for y in ys for x in xs])).reshape(C.shape)
    return dict(xs=xs, ys=ys, C=C, P=P)

MAPS = {   # name: (spec, x range, y range)
    "plane_0":  (("plane", "A", 0.0), (0.5, 4.0), (0.05, 2.5)),
    **{f"plane_{k}": (("plane", k, 0.5), (0.5, 4.0), (0.05, 2.5)) for k in MODELS},
    **{f"tau_{k}": (("tau", k), (0.0, 1.2 if k == "C" else 0.9), (0.05, 2.5)) for k in MODELS},
    "delays_1.6": (("delays", 1.6), (0.0, 1.0), (0.0, 1.0)),
    "delays_2.3": (("delays", 2.3), (0.0, 1.0), (0.0, 1.0)),
    **{f"phys_ovm_{k}": (("phys", "ovm", k), (3.0, 30.0), (0.0, 1.6)) for k in MODELS},
    **{f"phys_idm_{k}": (("phys", "idm", k), (8.0, 125.0), (0.0, 1.6)) for k in MODELS},
    **{f"phys_cav_{k}": (("phys", "cav", k), (8.0, 125.0), (0.0, 1.0)) for k in MODELS},
}

# ---------------------------------------------------------------- Fig. 1: simulations
# One example of each class for each model, all at tau = 0.3 (found by a random search over
# (h_e, a), data/case_search_tau0.3.csv). Key (model, class): (h_e, a, tau).
TAU_CASES = 0.3
CASES = {("A", "cuu"): (1.45, 1.85), ("A", "au"): (2.00, 1.60), ("A", "cdu"): (2.42, 0.30),
         ("B", "cuu"): (2.16, 1.76), ("B", "au"): (1.88, 1.08), ("B", "cdu"): (2.26, 0.24),
         ("C", "cuu"): (1.89, 1.07), ("C", "au"): (1.88, 0.51), ("C", "cdu"): (2.30, 0.18)}

def case_model(k, cl):
    he, a = CASES[(k, cl)]; return Model(a, he, TAU_CASES, k)

def simulate(m, N=1500, T=220.0, dt=0.005, snap=1.0, j0=400, kick=1e-6):
    """Linearised delayed OVM, eq. (2), on an open chain behind a leader at constant speed (y_0 = 0),
    Heun's method with exact delay buffers; car j0 gets a velocity kick at t = 0.
    Returns snapshot times and |dy_j/dt| (time x car)."""
    nh, nv = round(m.th / dt), round(m.tv / dt); L = max(nh, nv) + 2
    Y = np.zeros((L, N)); U = np.zeros((L, N))          # ring buffers of displacement and velocity
    U[0, j0] = kick
    def acc(y, u):
        a = m.a * (m.beta * (np.r_[0.0, y[:-1]] - y) - u); a[0] = 0.0; return a
    ts, A = [0.0], [np.abs(U[0])]
    for n in range(round(T / dt)):
        p, q = n % L, (n + 1) % L
        f0 = acc(Y[(p - nh) % L], U[(p - nv) % L])
        yp, up = Y[p] + dt * U[p], U[p] + dt * f0       # predictor
        Y[q], U[q] = yp, up                              # (needed if a delay is zero)
        f1 = acc(Y[(q - nh) % L], U[(q - nv) % L])
        Y[q], U[q] = Y[p] + dt / 2 * (U[p] + up), U[p] + dt / 2 * (f0 + f1)
        if (n + 1) % round(snap / dt) == 0:
            ts.append((n + 1) * dt); A.append(np.abs(U[q]))
    return np.array(ts), np.array(A)

def job_sims():
    out = {}
    for (k, cl) in CASES:
        m = case_model(k, cl); t, A = simulate(m); r = Fast(m).classify()
        assert r["class"] == cl, (k, cl, r["class"])
        out.update({f"{k}_{cl}_A": A.astype(np.float32), f"{k}_{cl}_Gc": r["Gc"]})
    out["t"] = t
    return out

# ---------------------------------------------------------------- Fig. 2: spectra and saddle
def all_roots(F, m, zeta):
    q = m.beta * (1 - np.exp(-1j * zeta))
    if F.M0 is None: return np.roots([1.0, m.a, m.a * q])
    ev = np.linalg.eigvals(F.M0 + q * F.Mq); ev = ev[np.abs(ev) < 12 / F.tmax]
    r = np.array([m.newton_lam(l, zeta, it=20) for l in ev])
    return r[np.isfinite(r) & (np.abs(m.chi(r, zeta)) < 1e-9)]

def job_spectra():
    out, xis = {}, np.linspace(0, 2 * np.pi, 1500, endpoint=False)
    for (k, cl) in CASES:
        m = case_model(k, cl); F = Fast(m); r = F.classify(); eta = r["eta_star"]; i = f"{k}_{cl}"
        g0 = np.concatenate([all_roots(F, m, x) for x in xis])
        g1 = [(x, z) for x in xis for z in all_roots(F, m, x + 1j * eta)]
        r1 = np.array([z for _, z in g1]); j = np.argmax(r1.real)
        lam_s, zeta_s, _ = m.saddle(m.c, r1[j], g1[j][0] + 1j * eta)
        out.update({f"{i}_g0": g0, f"{i}_g1": r1 - eta * m.c, f"{i}_saddle": lam_s - eta * m.c, f"{i}_Gc": r["Gc"]})
        if cl == "au":      # growth landscape phi(zeta) = lam(zeta) + i zeta c near the saddle
            xr = np.linspace(zeta_s.real - 1, zeta_s.real + 1, 161)
            er = np.linspace(zeta_s.imag - 0.8, zeta_s.imag + 0.8, 129)
            LAM = np.empty((len(er), len(xr)), complex)
            i0, j0 = np.argmin(abs(er - zeta_s.imag)), np.argmin(abs(xr - zeta_s.real))
            LAM[i0, j0] = lam_s
            for jj in [*range(j0 + 1, len(xr))] + [*range(j0 - 1, -1, -1)]:   # continue along the row
                LAM[i0, jj] = m.newton_lam(LAM[i0, jj - 1 if jj > j0 else jj + 1], xr[jj] + 1j * er[i0])
            for ii in [*range(i0 + 1, len(er))] + [*range(i0 - 1, -1, -1)]:   # then up and down
                prev = LAM[ii - 1 if ii > i0 else ii + 1]
                LAM[ii] = [m.newton_lam(prev[jj], xr[jj] + 1j * er[ii]) for jj in range(len(xr))]
            Z = xr[None, :] + 1j * er[:, None]
            out.update({f"{k}_xi": xr, f"{k}_eta": er, f"{k}_phi": LAM + 1j * Z * m.c,
                        f"{k}_zeta_s": zeta_s, f"{k}_phi_s": lam_s + 1j * zeta_s * m.c})
    return out

# ---------------------------------------------------------------- Fig. 4: onset of instability
ONSET_A = {"A": 2.3, "B": 2.3, "C": 1.5}     # sensitivity used for each model (h_e = 2)

def onset_one(kind, a):
    """tau* (S(0) first > 0), tau_au (G(c) first > 0), Re lam_max(xi) near tau*, S(0) and G(c) vs tau."""
    S0 = lambda t: Fast(Model(a, 2.0, t, kind)).S(0.0, nxi=96)
    def Gc(t):
        F = Fast(Model(a, 2.0, t, kind))
        return minimize_scalar(lambda e: F.S(e, nxi=96) - e * F.m.c, bounds=(-4, 4),
                               method="bounded", options={"xatol": 1e-7}).fun
    ts = np.arange(0.005, 1.0, 0.01); s = [S0(t) for t in ts]
    i0 = next(i for i, v in enumerate(s) if v <= 1e-9)                 # first string-stable tau
    k = next(i for i in range(i0 + 1, len(ts)) if s[i] > 1e-9)          # first loss of stability after it
    tstar = brentq(lambda t: S0(t) - 1e-12, ts[k - 1], ts[k], xtol=1e-9)
    up = tstar + np.arange(1, 200) * 0.002
    k = next(i for i, t in enumerate(up) if Gc(t) > 0)
    tau_au = brentq(Gc, up[k - 1] if k else tstar + 1e-5, up[k], xtol=1e-9)
    span = max(3 * (tau_au - tstar), 0.03)
    taus = np.linspace(tstar - 0.25 * span, tstar + span, 61)
    xi = np.linspace(1e-3, 2 * np.pi - 1e-3, 721)
    disp = np.array([[Fast(Model(a, 2.0, tstar + d, kind)).rightmost(x).real for x in xi] for d in (-0.03, 0, 0.03)])
    return dict(a=a, tstar=tstar, tau_au=tau_au, xi=xi, disp=disp, taus=taus,
                S0=np.array([max(S0(t), 0.0) for t in taus]),
                Gc=np.array([Gc(t) if t > tstar + 1e-5 else np.nan for t in taus]))

def job_onset():
    return {f"{k}_{key}": v for k, a in ONSET_A.items() for key, v in onset_one(k, a).items()}

# ---------------------------------------------------------------- Fig. 5: short-wave onset
def job_shortwave():
    g = np.linspace(0, 1, 201); TH, TV = np.meshgrid(g, g); ws = np.linspace(0.02, 40, 4000)
    out = dict(th=g, tv=g)
    for a in (1.6, 2.3):     # min over omega > 0 of f; its zero set is the onset curve (beta = 1)
        out[f"fmin_{a}"] = np.array([onset_f(ws[None, :], a, 1.0, TH[i][:, None], TV[i][:, None]).min(1)
                                     for i in range(len(g))])
        out[f"f0_{a}"] = 1 - 2 * (1 / a + TH - TV)
    return out

JOBS = {**{n: None for n in MAPS}, "sims": job_sims, "spectra": job_spectra,
        "onset": job_onset, "shortwave": job_shortwave}

def run(names):
    DATA.mkdir(exist_ok=True)
    with mp.get_context("fork").Pool() as pool:
        for name in names:
            f = DATA / f"{name}.npz"
            if f.exists(): continue
            res = class_map(*MAPS[name], pool) if name in MAPS else JOBS[name]()
            np.savez(f, **res); print("wrote", f.name, flush=True)

if __name__ == "__main__":
    run(sys.argv[1:] or list(JOBS))
