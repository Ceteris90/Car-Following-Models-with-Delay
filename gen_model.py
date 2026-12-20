"""General linear car-following lattice with delays (acceleration F(h, v, r), r = v_{j-1} - v_j):
   y_j'' = F_h (y_{j-1}-y_j)(t-tau_h) + F_v y_j'(t-tau_v) + F_r (y_{j-1}'-y_j')(t-tau_r)
   chi(lam, xi) = lam^2 - F_v lam e^{-lam tau_v} + q (F_h e^{-lam tau_h} + F_r lam e^{-lam tau_r}),  q = 1 - e^{-i xi}
OVM: F_h = a beta, F_v = -a, F_r = 0.  IDM: derivatives of the IDM acceleration at equilibrium."""
import numpy as np
from scipy.optimize import minimize_scalar, brentq
from core import cheb_diff, bary_weights

class LinCF:
    def __init__(self, Fh, Fv, Fr, th, tv, tr, c, N=14):
        self.Fh, self.Fv, self.Fr, self.th, self.tv, self.tr, self.c = Fh, Fv, Fr, th, tv, tr, c
        self.tmax = max(th, tv, tr)
        if self.tmax == 0: self.M0 = None; return
        k = np.arange(N + 1); x = np.cos(np.pi*k/N); theta = (x - 1)*self.tmax/2
        D = cheb_diff(x)*(2/self.tmax); n = 2*(N + 1)
        M0 = np.kron(D, np.eye(2)).astype(complex); M0[0:2, :] = 0; Mq = np.zeros((n, n), complex)
        M0[0:2, 0:2] += np.array([[0, 1], [0, 0]])
        def add(M, L, d):
            if d == 0: M[0:2, 0:2] += L
            else: M[0:2, :] += np.kron(bary_weights(theta, -d)[None, :], L)
        add(M0, np.array([[0, 0], [0, Fv]]), tv)
        add(Mq, np.array([[0, 0], [-Fh, 0]]), th)
        add(Mq, np.array([[0, 0], [0, -Fr]]), tr)
        self.M0, self.Mq = M0, Mq

    def chi(self, l, xi):
        q = 1 - np.exp(-1j*xi)
        return l**2 - self.Fv*l*np.exp(-l*self.tv) + q*(self.Fh*np.exp(-l*self.th) + self.Fr*l*np.exp(-l*self.tr))
    def chi_lam(self, l, xi):
        q = 1 - np.exp(-1j*xi)
        return (2*l - self.Fv*np.exp(-l*self.tv)*(1 - self.tv*l)
                + q*(-self.th*self.Fh*np.exp(-l*self.th) + self.Fr*np.exp(-l*self.tr)*(1 - self.tr*l)))
    def newton(self, l, xi, it=25):
        for _ in range(it):
            s = self.chi(l, xi)/self.chi_lam(l, xi); l = l - s
            if abs(s) < 1e-13: break
        return l
    def rightmost(self, xi):
        q = 1 - np.exp(-1j*xi)
        if self.M0 is None:
            r = np.roots([1, q*self.Fr - self.Fv, q*self.Fh]); return r[np.argmax(r.real)]
        ev = np.linalg.eigvals(self.M0 + q*self.Mq); ev = ev[np.abs(ev) < 30/self.tmax]
        best = None
        for l in ev[np.argsort(-ev.real)[:3]]:
            l = self.newton(l, xi)
            if np.isfinite(l) and abs(self.chi(l, xi)) < 1e-8 and (best is None or l.real > best.real): best = l
        return best if best is not None else ev[np.argmax(ev.real)]
    def S(self, eta, nxi=48):
        xs = np.linspace(0, np.pi, nxi); v = np.array([self.rightmost(x + 1j*eta).real for x in xs]); i = np.argmax(v)
        r = minimize_scalar(lambda x: -self.rightmost(x + 1j*eta).real, bounds=(xs[max(i-1, 0)], xs[min(i+1, nxi-1)]),
                            method="bounded", options={"xatol": 1e-6})
        return max(v[i], -r.fun)
    def classify(self):
        out = dict(platoon=self.rightmost(-40j).real)
        if out["platoon"] > 1e-9: out["class"] = "local"; return out
        out["sigma"] = self.S(0.0)
        if out["sigma"] <= 1e-10: out["class"] = "stable"; return out
        r = minimize_scalar(lambda e: self.S(e) - e*self.c, bounds=(-4, 4), method="bounded", options={"xatol": 1e-5})
        out["Gc"], out["eta"] = r.fun, r.x
        out["class"] = "au" if r.fun > 0 else ("cuu" if r.x < 0 else "cdu")
        return out
    def longwave_stable(self):
        """Generalised Lemma 1: c2 > 0 with c1 = F_h/F_v (F_v < 0); tau_r does not enter."""
        c1 = self.Fh/self.Fv
        num = c1**2*(1 + self.Fv*(self.tv - self.th)) + self.Fr*c1 - self.Fh/2
        return num/self.Fv > 0
    def onset_g(self, w):
        """Marginal mode lambda = i w exists for real xi iff |1 - q(w)| = 1 (generalised Prop. 3)."""
        l = 1j*w
        q = (w**2 + 1j*w*self.Fv*np.exp(-l*self.tv)) / (self.Fh*np.exp(-l*self.th) + self.Fr*l*np.exp(-l*self.tr))
        return np.abs(1 - q)**2 - 1

# ---------------- IDM ----------------
def idm_acc(s, v, r, p):
    sstar = p["s0"] + v*p["T"] - v*r/(2*np.sqrt(p["a"]*p["b"]))      # r = v_lead - v (approach rate = -r)
    return p["a"]*(1 - (v/p["v0"])**p["delta"] - (sstar/s)**2)

def idm_equilibrium(rho, p):
    """Equilibrium at density rho [veh/m]: gap s_e = 1/rho - l, speed v_e from F(s_e, v_e, 0) = 0."""
    s = 1/rho - p["l"]
    if s <= p["s0"]: return s, 0.0
    v = brentq(lambda v: idm_acc(s, v, 0, p), 0, p["v0"]*(1 - 1e-12)); return s, v

def idm_lin(rho, tau, p, th=None, tv=None, tr=None, N=14):
    s, v = idm_equilibrium(rho, p); e = 1e-6
    Fh = (idm_acc(s + e, v, 0, p) - idm_acc(s - e, v, 0, p))/(2*e)
    Fv = (idm_acc(s, v + e, 0, p) - idm_acc(s, v - e, 0, p))/(2*e)
    Fr = (idm_acc(s, v, e, p) - idm_acc(s, v, -e, p))/(2*e)
    th = tau if th is None else th; tv = tau if tv is None else tv; tr = tau if tr is None else tr
    m = LinCF(Fh, Fv, Fr, th, tv, tr, c=v*rho, N=N); m.s, m.v = s, v; return m

IDM_CAR = dict(v0=120/3.6, delta=4, T=1.5, s0=2.0, a=1.4, b=2.0, l=5.0)   # arXiv:0912.3613 Table 1; l assumed
