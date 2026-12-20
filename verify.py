"""Re-verification of every table of the manuscript against the code.

    python verify.py onset validation idm pinch conv p1 counts beta

Each job writes data/verify_<job>.json; table_check.csv is assembled from these files.
"""
import sys, json, pathlib, warnings, multiprocessing as mp
import numpy as np
from scipy.optimize import brentq, minimize_scalar
warnings.filterwarnings("ignore")
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from core import Model, V, dV
from fast import Fast
from gen_model import LinCF, idm_lin, IDM_CAR
from onset import onset_tau, xi_of
from compute import CASES, TAU_CASES, delays

DATA = HERE / "data"

# ------------------------------------------------------------------ simulation
def sim_lin(Fh, Fv, Fr, th, tv, tr, N=1500, T=250.0, dt=0.005, snap=1.0, j0=400, kick=1e-6):
    """y_j'' = Fh (y_{j-1}-y_j)(t-th) + Fv y_j'(t-tv) + Fr (y_{j-1}'-y_j')(t-tr), y_0 = 0 (leader),
    Heun's method with exact ring buffers; velocity kick on car j0. Returns t and |y_j'| snapshots."""
    nh, nv, nr = (round(d / dt) for d in (th, tv, tr)); L = max(nh, nv, nr) + 2
    Y = np.zeros((L, N)); U = np.zeros((L, N)); U[0, j0] = kick
    def acc(yh, uv, ur):
        dy = np.r_[0.0, yh[:-1]] - yh; du = np.r_[0.0, ur[:-1]] - ur
        a = Fh * dy + Fv * uv + Fr * du; a[0] = 0.0; return a
    ts, A = [0.0], [np.abs(U[0])]
    every = round(snap / dt)
    for n in range(round(T / dt)):
        p, q = n % L, (n + 1) % L
        f0 = acc(Y[(p - nh) % L], U[(p - nv) % L], U[(p - nr) % L])
        yp, up = Y[p] + dt * U[p], U[p] + dt * f0
        Y[q], U[q] = yp, up
        f1 = acc(Y[(q - nh) % L], U[(q - nv) % L], U[(q - nr) % L])
        Y[q], U[q] = Y[p] + dt / 2 * (U[p] + up), U[p] + dt / 2 * (f0 + f1)
        if (n + 1) % every == 0:
            ts.append((n + 1) * dt); A.append(np.abs(U[q]))
    return np.array(ts), np.array(A)

def ray_growth(t, A, j0, c, t1, t2=None):
    """Least-squares slope of log|y_j'| along the ray j = j0 + c t (the fixed road point)."""
    sel = (t >= t1) & (t <= (t2 if t2 else t[-1])); tt = t[sel]
    j = np.clip(np.round(j0 + c * tt).astype(int), 0, A.shape[1] - 1)
    return float(np.polyfit(tt, np.log(np.maximum(A[sel, j], 1e-300)), 1)[0])

def sim_ovm(m, **kw):
    return sim_lin(m.a * m.beta, -m.a, 0.0, m.th, m.tv, 0.0, **kw)

def Gc_of(F, c, nxi=48, xatol=1e-7):
    r = minimize_scalar(lambda e: F.S(e, nxi=nxi) - e * c, bounds=(-4, 4), method="bounded",
                        options={"xatol": xatol})
    return float(r.fun), float(r.x)

# ------------------------------------------------------------------ Table 1: short-wave onset
def lam_branch(m, xi, guess):
    return m.newton_lam(guess, xi, it=60)

def job_onset():
    out = []
    for kind, a in [("B", 2.05), ("B", 2.30), ("B", 2.50), ("C", 1.20), ("C", 1.50), ("C", 2.00)]:
        ts, w = onset_tau(a, kind)
        m = Model(a, 2.0, ts, kind)
        xs, _ = xi_of(w, a, m.beta, m.th, m.tv)
        l0 = lam_branch(m, xs, 1j * w)
        h = 1e-3
        lp, lm = lam_branch(m, xs + h, l0), lam_branch(m, xs - h, l0)
        d1 = (lp - lm) / (2 * h); d2 = (lp - 2 * l0 + lm) / h**2
        wg = (1j * d1).real
        ht = 1e-5
        dRe = (lam_branch(Model(a, 2.0, ts + ht, kind), xs, l0).real
               - lam_branch(Model(a, 2.0, ts - ht, kind), xs, l0).real) / (2 * ht)
        c = m.c
        pred = (wg - c)**2 * (-(1 / (2 * d2)).real) / dRe
        # computed width: first tau > tau* with G(c) > 0
        Gc = lambda t: Gc_of(Fast(Model(a, 2.0, t, kind)), c, nxi=96)[0]
        up = ts + np.arange(1, 300) * 0.0005
        k = next(i for i, t in enumerate(up) if Gc(t) > 0)
        tau_au = brentq(Gc, up[k - 1] if k else ts + 1e-6, up[k], xtol=1e-9)
        out.append(dict(model=kind, a=a, tstar=ts, omega=w, xistar=xs, wg=wg, c=c, lam2=[d2.real, d2.imag],
                        dRe_dtau=dRe, dtau_computed=tau_au - ts, dtau_predicted=pred))
        print(out[-1], flush=True)
    return out

# ------------------------------------------------------------------ Table 3: validation
VALID = [("A", 3.38, 0.50, 0.57), ("B", 1.78, 1.09, 0.50), ("A", 2.35, 0.89, 0.47), ("A", 2.81, 1.34, 0.17),
         ("C", 2.00, 2.30, 0.50), ("C", 2.00, 1.60, 0.10), ("A", 1.65, 1.96, 0.31)]

def one_validation(row):
    kind, he, a, tau, src = row
    m = Model(a, he, tau, kind); r = Fast(m).classify()
    G, _ = Gc_of(Fast(m), m.c) if r["class"] not in ("stable", "local") else (np.nan, 0)
    t, A = sim_ovm(m, N=1500, T=250.0, dt=0.005)
    g = ray_growth(t, A, 400, m.c, 120.0)
    return dict(model=kind, he=he, a=a, tau=tau, source=src, cls=r["class"], Gc=G, sim=g,
                sim_cls=("au" if g > 0 else ("cuu" if r.get("eta_star", 0) < 0 else "cdu")))

def job_validation():
    rows = [(*v, "table") for v in VALID] + [(k, *CASES[(k, cl)], TAU_CASES, "fig1") for (k, cl) in CASES]
    with mp.get_context("fork").Pool(2) as pool:
        out = pool.map(one_validation, rows)
    for o in out: print(o, flush=True)
    return out

# ------------------------------------------------------------------ Table 4: IDM
IDMROWS = [("uniform", 45, 0.0), ("uniform", 60, 0.6), ("uniform", 45, 1.0), ("uniform", 20, 1.4), ("A", 70, 0.4)]

def one_idm(row):
    kind, rho, tau = row
    th, tv, tr = (tau, tau, tau) if kind == "uniform" else delays(kind, tau)
    m = idm_lin(rho / 1000, tau, IDM_CAR, th=th, tv=tv, tr=tr)
    r = m.classify()
    G = Gc_of(m, m.c)[0] if "Gc" in r else np.nan
    t, A = sim_lin(m.Fh, m.Fv, m.Fr, th, tv, tr, N=1500, T=500.0, dt=0.01, snap=1.0)
    g = ray_growth(t, A, 400, m.c, 250.0)
    return dict(delays=kind, rho=rho, tau=tau, cls=r["class"], sigma=r.get("sigma"), Gc=G, sim=g, c=m.c)

def job_idm():
    with mp.get_context("fork").Pool(2) as pool:
        out = pool.map(one_idm, IDMROWS)
    for o in out: print(o, flush=True)
    return out

# ------------------------------------------------------------------ Table 6: saddle vs min-max vs simulation
def continue_saddle(m, w0, lam0, xi0, w1, steps=200):
    lam, xi, ok = m.saddle(w0, lam0, xi0)
    ws = np.linspace(w0, w1, steps + 1)
    hist = [(lam, xi)]
    for w in ws[1:]:
        if len(hist) >= 2:
            lp = 2 * hist[-1][0] - hist[-2][0]; xp = 2 * hist[-1][1] - hist[-2][1]
        else:
            lp, xp = hist[-1]
        lam, xi, ok = m.saddle(w, lp, xp)
        if not ok: return None
        hist.append((lam, xi))
    return lam, xi

def one_pinch(row):
    kind, a, tstar, d = row
    m = Model(a, 2.0, tstar + d, kind); F = Fast(m)
    xs = np.linspace(np.pi, 2 * np.pi, 2001)
    lams = np.array([F.rightmost(x) for x in xs]); i = np.argmax(lams.real)
    r = minimize_scalar(lambda x: -F.rightmost(x).real, bounds=(xs[i - 1], xs[i + 1]), method="bounded",
                        options={"xatol": 1e-10})
    xm = r.x; lm = F.rightmost(xm); eps = lm.real
    wg = (1j * (-m.chi_xi(lm, xm) / m.chi_lam(lm, xm))).real
    res = continue_saddle(m, wg, lm, xm + 0j, m.c)
    if res is None:
        sad = np.nan; rightmost_ok = False
    else:
        ls, zs = res; sad = (ls + 1j * zs * m.c).real
        rightmost_ok = bool(abs(F.rightmost(zs) - ls) < 1e-6)
    G, eta = Gc_of(F, m.c)
    # the time step must divide the delay exactly: with dt = 0.005 the delays tau* + 0.002 and
    # tau* + 0.006 round to the same number of steps (this produced repeated entries in draft 4)
    dt = m.tau / np.ceil(m.tau / 0.002)
    t, A = sim_ovm(m, N=2500, T=400.0, dt=dt, j0=400)
    g = ray_growth(t, A, 400, m.c, 200.0)
    return dict(model=kind, a=a, dtau=d, tau=m.tau, dt=dt, eps=eps, wg=wg, saddle=sad,
                saddle_is_rightmost=rightmost_ok, minmax=G, sim=g)

def job_pinch():
    ons = {o["model"] + str(o["a"]): o["tstar"] for o in json.load(open(DATA / "verify_onset.json"))}
    rows = [(k, a, ons[k + str(a)], d) for k, a in (("B", 2.3), ("C", 1.5)) for d in (0.002, 0.006, 0.012, 0.020)]
    with mp.get_context("fork").Pool(2) as pool:
        out = pool.map(one_pinch, rows)
    for o in out: print(o, flush=True)
    return out

# ------------------------------------------------------------------ Table 7: convergence
CONV = [("A", 2.0, 1.6, 0.3), ("B", 2.0, 2.3, 0.4), ("C", 2.0, 2.3, 0.5), ("B", 1.78, 1.09, 0.5)]

def one_conv(p):
    kind, he, a, tau = p; m = Model(a, he, tau, kind)
    o = dict(case=p)
    for N in (8, 14, 20, 30): o[f"N{N}"] = Gc_of(Fast(m, N=N), m.c)[0]
    F = Fast(m)
    for n in (12, 48, 192): o[f"nxi{n}"] = Gc_of(F, m.c, nxi=n)[0]
    raw = []
    for N in (6, 8, 14):
        FN = Fast(m, N=N); xi = 1 + 0.3j
        ev = np.linalg.eigvals(FN.M0 + m.beta * (1 - np.exp(-1j * xi)) * FN.Mq); ev = ev[np.abs(ev) < 30 / FN.tmax]
        r0 = ev[np.argmax(ev.real)]; raw.append(abs(r0 - m.newton_lam(r0, xi)))
    o["raw_err_N6_8_14"] = raw
    for dt in (0.02, 0.01, 0.005, 0.0025):
        t, A = sim_ovm(m, N=1200, T=150.0, dt=dt); o[f"sim{dt}"] = ray_growth(t, A, 400, m.c, 60.0)
    return o

def job_conv():
    with mp.get_context("fork").Pool(2) as pool:
        out = pool.map(one_conv, CONV)
    for o in out: print(o, flush=True)
    return out

# ------------------------------------------------------------------ Remark: (P1), (P2) on an 18x18 grid
def check_p1(args):
    kind, tau, a = args
    m = Model(a, 2.0, tau, kind); F = Fast(m); r = F.classify()
    if r["class"] not in ("cuu", "au", "cdu"): return None
    eta = r["eta_star"]
    xs = np.linspace(0, np.pi, 721)
    v = np.array([F.rightmost(x + 1j * eta).real for x in xs])
    i = int(np.argmax(v))
    # local maxima (interior or endpoints, using symmetry xi -> -xi, so endpoints are critical points)
    ext = np.r_[v[1], v, v[-2]]
    loc = [k for k in range(len(v)) if ext[k + 1] >= ext[k] and ext[k + 1] >= ext[k + 2]]
    others = [v[k] for k in loc if abs(k - i) > 3]
    gap = float(v[i] - max(others)) if others else np.inf
    # refine maximiser, root separation and curvature
    lo, hi = xs[max(i - 1, 0)], xs[min(i + 1, len(xs) - 1)]
    rr = minimize_scalar(lambda x: -F.rightmost(x + 1j * eta).real, bounds=(lo, hi), method="bounded",
                         options={"xatol": 1e-9})
    zs = rr.x + 1j * eta
    q = m.beta * (1 - np.exp(-1j * zs))
    ev = np.linalg.eigvals(F.M0 + q * F.Mq); ev = ev[np.abs(ev) < 30 / F.tmax]
    pol = np.array([m.newton_lam(l, zs) for l in ev]); pol = pol[np.isfinite(pol) & (np.abs(m.chi(pol, zs)) < 1e-8)]
    pol = np.unique(np.round(pol, 7)); pr = np.sort(pol.real)[::-1]
    sep = float(pr[0] - pr[1]) if len(pr) > 1 else np.inf
    h = 1e-3; l0 = F.rightmost(zs)
    lp, lm = m.newton_lam(l0, zs + h), m.newton_lam(l0, zs - h)
    d2 = ((lp - 2 * l0 + lm) / h**2).real
    simple = abs(m.chi_lam(l0, zs)) > 1e-6
    edge = bool(rr.x < 1e-3 or rr.x > np.pi - 1e-3)
    return dict(model=kind, tau=tau, a=a, cls=r["class"], eta=eta, xi_s=float(rr.x), gap=gap, sep=sep,
                re_lam2=float(d2), simple=bool(simple), edge=edge, chi_lam=float(abs(m.chi_lam(l0, zs))))

def job_p1():
    g = [(k, t, a) for k in "ABC" for t in np.linspace(0.05, 0.9, 18) for a in np.linspace(0.2, 2.5, 18)]
    with mp.get_context("fork").Pool(2) as pool:
        out = [o for o in pool.map(check_p1, g, chunksize=8) if o is not None]
    gaps = [o["gap"] for o in out]; seps = [o["sep"] for o in out]
    print(len(out), "unstable points; min gap", min(gaps), "min sep", min(seps),
          "max Re lam''", max(o["re_lam2"] for o in out), "edge", sum(o["edge"] for o in out), flush=True)
    return out

# ------------------------------------------------------------------ Table 2: class counts
def job_counts():
    from compute import classify
    hs, as_ = np.linspace(0.5, 4.0, 56), np.linspace(0.05, 2.5, 40)
    out = {}
    with mp.get_context("fork").Pool(2) as pool:
        for k, tau in [("A", 0.0), ("A", 0.25), ("A", 0.5), ("B", 0.25), ("B", 0.5), ("C", 0.25), ("C", 0.5)]:
            C = pool.map(classify, [(("plane", k, tau), h, a) for a in as_ for h in hs], chunksize=16)
            out[f"{k}_{tau}"] = {n: int(np.sum(np.array(C) == i)) for i, n in
                                 enumerate(["stable", "cuu", "au", "cdu", "local"])}
            out[f"{k}_{tau}"]["err"] = int(np.sum(np.array(C) == -1))
            print(k, tau, out[f"{k}_{tau}"], flush=True)
    return out

def job_beta():
    return [dict(he=h, ve=float(V(h)), beta=float(dV(h))) for h in (1.0, 2.0, 3.0, 4.0)]

JOBS = dict(onset=job_onset, validation=job_validation, idm=job_idm, pinch=job_pinch, conv=job_conv,
            p1=job_p1, counts=job_counts, beta=job_beta)

def _clean(o):
    if isinstance(o, dict): return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)): return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.bool_,)): return bool(o)
    if isinstance(o, complex): return [o.real, o.imag]
    return o

if __name__ == "__main__":
    for name in sys.argv[1:]:
        res = JOBS[name]()
        json.dump(_clean(res), open(DATA / f"verify_{name}.json", "w"), indent=1)
        print("wrote", name, flush=True)
