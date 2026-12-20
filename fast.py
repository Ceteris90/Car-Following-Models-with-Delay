"""Fast classification via exponential weights.
G(w) = min_eta [ S(eta) - eta w ],  S(eta) = sup_xi Re lam_max(xi + i eta)
Road frame: G(c) > 0  <=> absolutely unstable; sign of minimiser eta* decides cuu (eta*<0) / cdu (eta*>0).
"""
import numpy as np
from scipy.optimize import minimize_scalar
from core import Model, cheb_diff, bary_weights


class Fast:
    def __init__(self, m: Model, N=14):
        self.m = m
        a = m.a
        th, tv = m.th, m.tv
        self.tmax = tmax = max(th, tv)
        if tmax == 0:
            self.M0 = None
            return
        k = np.arange(N + 1)
        x = np.cos(np.pi * k / N)
        theta = (x - 1) * tmax / 2
        D = cheb_diff(x) * (2 / tmax)
        n = 2 * (N + 1)
        M0 = np.kron(D, np.eye(2)).astype(complex)
        M0[0:2, :] = 0
        Mq = np.zeros((n, n), dtype=complex)
        L0 = np.array([[0, 1], [0, 0]], dtype=complex)
        Lv = np.array([[0, 0], [0, -a]], dtype=complex)
        Lq = np.array([[0, 0], [-a, 0]], dtype=complex)      # multiplied by q = beta (1 - e^{-i xi})
        M0[0:2, 0:2] += L0
        if tv == 0:
            M0[0:2, 0:2] += Lv
        else:
            wv = bary_weights(theta, -tv)
            M0[0:2, :] += np.kron(wv[None, :], Lv)
        if th == 0:
            Mq[0:2, 0:2] += Lq
        else:
            wh = bary_weights(theta, -th)
            Mq[0:2, :] += np.kron(wh[None, :], Lq)
        self.M0, self.Mq = M0, Mq

    def rightmost(self, xi):
        m = self.m
        q = m.beta * (1 - np.exp(-1j * xi))
        if self.M0 is None:
            r = np.roots([1.0, m.a, m.a * q])
            return r[np.argmax(r.real)]
        ev = np.linalg.eigvals(self.M0 + q * self.Mq)
        ev = ev[np.abs(ev) < 30 / self.tmax]
        cand = ev[np.argsort(-ev.real)[:3]]
        best = None
        for l in cand:
            l = m.newton_lam(l, xi, it=20)
            if not np.isfinite(l) or abs(m.chi(l, xi)) > 1e-8:
                continue
            if best is None or l.real > best.real:
                best = l
        if best is None:
            best = cand[0]
        return best

    def S(self, eta, nxi=48):
        # symmetry: xi -> -conj(xi) maps lam -> conj(lam): xi_r in [0, pi] suffices
        xs = np.linspace(0, np.pi, nxi)
        vals = np.array([self.rightmost(x + 1j * eta).real for x in xs])
        i = np.argmax(vals)
        # local refinement
        lo, hi = xs[max(i - 1, 0)], xs[min(i + 1, nxi - 1)]
        r = minimize_scalar(lambda x: -self.rightmost(x + 1j * eta).real, bounds=(lo, hi),
                            method="bounded", options={"xatol": 1e-6})
        return max(vals[i], -r.fun)

    def classify(self):
        m = self.m
        plat = self.rightmost(-40j).real          # e^{-i xi} -> 0 : platoon / local eigenvalues
        s0 = self.S(0.0)
        out = dict(sigma=s0, platoon=plat)
        if plat > 1e-9:
            out["class"] = "local"; return out
        if s0 <= 1e-10:
            out["class"] = "stable"; return out
        c = m.c
        f = lambda e: self.S(e) - e * c
        r = minimize_scalar(f, bounds=(-4.0, 4.0), method="bounded", options={"xatol": 1e-5})
        out["Gc"], out["eta_star"] = r.fun, r.x
        if r.fun > 0:
            out["class"] = "au"
        else:
            out["class"] = "cuu" if r.x < 0 else "cdu"
        return out
