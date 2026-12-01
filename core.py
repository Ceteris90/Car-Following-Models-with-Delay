"""
Convective / absolute instability of the optimal velocity (Bando) model with reaction-time delay.

Model (vehicle j follows j-1):
    x_j''(t) = a * ( V(h_j(t - tau_h)) - x_j'(t - tau_v) ),   h_j = x_{j-1} - x_j
    Model A ("delayed perception", Orosz-Stepan type): tau_h = tau, tau_v = 0
    Model B ("delayed reaction",  Bando et al. 1998):  tau_h = tau_v = tau
    Model C ("(delayed own-speed": tau_h_=0, tau_v=tau)

Linearisation about h_e, v_e = V(h_e), beta = V'(h_e), modes y_j ~ exp(lam t + i xi j):
    chi(lam, xi) = lam^2 + a lam e^{-lam tau_v} + a beta e^{-lam tau_h} (1 - e^{-i xi})

Wave packet along the index ray j = w t grows like exp(t * Re[lam + i xi w]) at the saddle
    d lam / d xi = -i w   <=>   chi_xi = i w chi_lam.
Edges w_- < w_+ : growth rate zero. Road point has index speed c = v_e / h_e.
    c < w_-          -> convectively upstream unstable  (cuu)
    w_- < c < w_+    -> absolutely unstable             (au)
    w_+ < c          -> convectively downstream unstable (cdu)
"""

import numpy as np


# ---------- optimal velocity function (as in the thesis) ----------

def V(h):
    return np.tanh(h - 2.0) + np.tanh(2.0)

def dV(h):
    return 1.0 / np.cosh(h - 2.0)**2

class Model:
    def __init__(self):
        self.a = self.a
        self.he = self.he
        self.tau = self.tau
        self.kind = self.kind
        self.beta = dV(self.he)
        self.ve = V(self.he)
        self.c = self.ve / self.he

        # ----- Describing each kind of models base on delay ------ #

        if self.kind == "A":
            self.th = self.tau
            self.tv = 0.0
        elif self.kind == "B":
            self.th = self.tau
            self.tv = self.tau
        elif self.kind == "C":
            self.th = 0.0
            self.tv = self.tau
        else:
            raise ValueError(self.kind)

    # characteristic function and derivatives (holomorphic in lam, xi)

    def chi(self, lam, xi):
        self.a = self.a
        self.beta = self.beta
        self.th = self.th
        self.tv = self.tv

        return lam**2 + self.a * lam * np.exp(-lam * self.tv) + self.a * self.b * np.exp(-lam * self.th) * (1 - np.exp(-1j * xi))

    def chi_lam(self, lam, xi):
        self.a = self.a
        self.beta = self.beta
        self.th = self.th
        self.tv = self.tv

        return (2 * lam + self.a * np.exp(-lam * self.tv) * (1 - self.tv * lam)
                - self.a * self.b * self.th * np.exp(-lam * self.th) * (1 - np.exp(-1j * xi)))

    def chi_xi(self, lam, xi):
        self.a = self.a
        self.beta = self.beta
        self.th = self.th
        self.tv = self.tv

        return self.a * self.b * np.exp(-lam * self.th) * 1j * np.exp(-1j * xi)

    # ---------- rightmost roots for real/complex xi via Chebyshev collocation ----------#
    
    def roots(self, xi, N=24):
        self.a = self.a
        self.beta = self.beta
        q = self.b * (1 - np.exp(-1j * xi))
        self.th = self.th, 
        self.tv = self.tv

        tmax = max(self.th, self.tv)

        if tmax == 0:
             return np.roots([1.0, self.a, self.a * q])

        # state u=(y, y'), u' = L0 u(0) + Lh u(-th) + Lv u(-tv)

        L0 = np.array([[0, 1], [0, 0]], dtype=complex)
        Lh = np.array([[0, 0], [-self.a * q, 0]], dtype=complex)
        Lv = np.array([[0, 0], [0, -self.a]], dtype=complex)

        if self.th == 0: 
            L0 = L0 + Lh; 
            Lh = None
        if self.tv == 0: 
            L0 = L0 + Lv; 
            Lv = None

        k = np.arange(N + 1)
        x = np.cos(np.pi * k / N)                   # 1 ... -1
        theta = (x - 1) * tmax / 2                  # 0 ... -tmax
        D = cheb_diff(x) * (2 / tmax)

        M = np.zeros((2 * (N + 1), 2 * (N + 1)), dtype=complex)
        I2 = np.eye(2)

        for i in range(1, N + 1):
            for j in range(N + 1):
                M[2*i:2*i+2, 2*j:2*j+2] = D[i, j] * I2

        M[0:2, 0:2] += L0

        for Ld, d in ((Lh, self.th), (Lv, self.tv)):
            if Ld is None:
                continue

            w = bary_weights(theta, -d)

            for j in range(N + 1):
                M[0:2, 2*j:2*j+2] += w[j] * Ld

        ev = np.linalg.eigvals(M)
        # polish with Newton on chi

        out = []

        for l in ev:
            if abs(l) > 40 / max(tmax, 0.05):
                continue
            out.append(self.newton_lam(l, xi))

        return np.array(out)


    def newton_lam(self, lam, xi, it=30):
        for _ in range(it):

            f = self.chi(lam, xi)
            d = self.chi_lam(lam, xi)

            step = f / d
            lam = lam - step

            if abs(step) < 1e-13:
                break

        return lam

    def rightmost(self, xi):
        r = self.roots(xi)
        r = r[np.isfinite(r)]
        # discard spurious (non-converged) roots
        r = r[np.abs(self.chi(r, xi)) < 1e-8]
        return r[np.argmax(r.real)]

    def dispersion(self, nxi=400):
        """Rightmost temporal eigenvalue for real xi in (0, 2pi)."""
        xis = np.linspace(1e-3, 2 * np.pi - 1e-3, nxi)
        lams = np.array([self.rightmost(x) for x in xis])
        return xis, lams

    # local (platoon) stability: leader-independent eigenvalues, e^{-i xi} -> 0
    def platoon_rightmost(self):
        # chi with (1 - e^{-i xi}) -> 1  <=> xi -> -i inf
        return self.rightmost(-50j)

     # ---------- saddle point continuation in the ray speed w ----------
    def saddle(self, w, lam, xi, it=40):
        """Newton for F=(chi, chi_xi - i w chi_lam)=0 in complex (lam, xi)."""
        for _ in range(it):
            F = np.array([self.chi(lam, xi), self.chi_xi(lam, xi) - 1j * w * self.chi_lam(lam, xi)])
            h = 1e-7
            J = np.empty((2, 2), dtype=complex)
            for col, (dl, dx) in enumerate(((h, 0), (0, h))):
                Fp = np.array([self.chi(lam + dl, xi + dx),
                               self.chi_xi(lam + dl, xi + dx) - 1j * w * self.chi_lam(lam + dl, xi + dx)])
                J[:, col] = (Fp - F) / h
            try:
                s = np.linalg.solve(J, -F)
            except np.linalg.LinAlgError:
                return lam, xi, False
            lam, xi = lam + s[0], xi + s[1]
            if np.max(np.abs(s)) < 1e-12:
                return lam, xi, True
        return lam, xi, np.max(np.abs(F)) < 1e-9

    def growth(self, w, lam, xi):
        return (lam + 1j * xi * w).real

    def edges(self, nxi=400, verbose=False):
        """Return dict with max growth, group velocity and packet edges (index frame)."""
        xis, lams = self.dispersion(nxi)
        i = np.argmax(lams.real)
        res = dict(sigma_max=lams[i].real, xi_max=xis[i], lam_max=lams[i])
        plat = self.platoon_rightmost()
        res["platoon"] = plat.real
        if lams[i].real <= 0:
            res["class"] = "stable"
            return res
        xi0, lam0 = xis[i], lams[i]
        # refine maximum: saddle at w with real xi
        dl = (self.chi_xi(lam0, xi0) / self.chi_lam(lam0, xi0))  # = -lam'(xi)
        w0 = (1j * (-dl)).real  # w = i lam'
        lam0, xi0, ok = self.saddle(w0, lam0, xi0)
        res["w_group"] = w0
        res["edges"] = []
        for direction in (-1, +1):
            pts = [(w0, lam0, xi0)]
            dw = 0.01 * direction
            nfail = 0
            found = False
            while nfail < 40:
                w, lam, xi = pts[-1]
                wn = w + dw
                if len(pts) >= 2:   # secant predictor
                    w1, l1, x1 = pts[-2]
                    f = (wn - w) / (w - w1)
                    lp, xp = lam + f * (lam - l1), xi + f * (xi - x1)
                else:
                    lp, xp = lam, xi
                lamn, xin, ok = self.saddle(wn, lp, xp)
                if (not ok) or abs(lamn - lp) > 0.02 + 0.2 * abs(lam - lamn) * 0 + 0.02 or abs(xin - xp) > 0.04:
                    dw /= 2; nfail += 1
                    continue
                gn = self.growth(wn, lamn, xin)
                if gn < 0:
                    lo, hi = (w, lam, xi), (wn, lamn, xin)
                    for _ in range(60):
                        wm = 0.5 * (lo[0] + hi[0])
                        t = (wm - lo[0]) / (hi[0] - lo[0])
                        lm, xm, okm = self.saddle(wm, lo[1] + t * (hi[1] - lo[1]), lo[2] + t * (hi[2] - lo[2]))
                        if self.growth(wm, lm, xm) > 0:
                            lo = (wm, lm, xm)
                        else:
                            hi = (wm, lm, xm)
                        if abs(hi[0] - lo[0]) < 1e-10:
                            break
                    res["edges"].append(0.5 * (lo[0] + hi[0]))
                    res.setdefault("edge_saddles", []).append((lo[1], lo[2]))
                    found = True
                    break
                pts.append((wn, lamn, xin))
                nfail = 0
                dw = float(np.clip(dw * 1.2, -0.05, 0.05))
                if abs(wn) > 50:
                    break
            if not found:
                res["edges"].append(np.nan)
        wm_, wp_ = sorted(res["edges"])
        res["w_minus"], res["w_plus"] = wm_, wp_
        c = self.c
        if np.isnan(wm_) or np.isnan(wp_):
            res["class"] = "?"
        elif c < wm_:
            res["class"] = "cuu"
        elif c > wp_:
            res["class"] = "cdu"
        else:
            res["class"] = "au"
        # road-frame edge velocities: dx/dt = v_e - w h_e
        res["road_speeds"] = (self.ve - wp_ * self.he, self.ve - wm_ * self.he)
        return res


def cheb_diff(x):
    N = len(x) - 1
    c = np.ones(N + 1); c[0] = c[-1] = 2
    c = c * (-1) ** np.arange(N + 1)
    X = np.tile(x, (N + 1, 1)).T
    dX = X - X.T
    D = np.outer(c, 1 / c) / (dX + np.eye(N + 1))
    D = D - np.diag(D.sum(axis=1))
    return D


def bary_weights(nodes, t):
    """Lagrange basis values at t for given nodes."""
    n = len(nodes)
    w = np.ones(n)
    for j in range(n):
        for k in range(n):
            if k != j:
                w[j] *= (t - nodes[k]) / (nodes[j] - nodes[k])
    return w


# ---------- exponential-weight (Legendre) formulation: no saddle tracking needed ----------
def weighted_growth(m: Model, eta, nxi=160):
    """S(eta) = sup_{xi real} Re lam_max(xi + i eta): growth rate in the weighted space
    (weight e^{eta j} applied as in thesis eq. (5.52) with c=0, index frame)."""
    xis = np.linspace(0, 2 * np.pi, nxi, endpoint=False)
    best = -np.inf
    for x in xis:
        r = m.rightmost(x + 1j * eta).real
        if r > best:
            best = r
    return best


def spreading(m: Model, etas=None, nxi=160):
    """Return eta grid, S(eta), and function G(w) = min_eta [S(eta) - eta w]."""
    if etas is None:
        etas = np.linspace(-2.5, 1.5, 81)
    S = np.array([weighted_growth(m, e, nxi) for e in etas])
    def G(w):
        return np.min(S - etas * w)
    return etas, S, G


def classify_legendre(m: Model, etas=None, nxi=160, wgrid=None):
    etas, S, G = spreading(m, etas, nxi)
    if S.max() <= 0 and weighted_growth(m, 0.0, 400) <= 0:
        pass
    sig0 = weighted_growth(m, 0.0, 400)
    res = dict(sigma_max=sig0, etas=etas, S=S)
    if sig0 <= 1e-9:
        res["class"] = "stable"; return res
    if wgrid is None:
        wgrid = np.linspace(-1.0, 3.0, 2001)
    g = np.array([G(w) for w in wgrid])
    pos = np.where(g > 0)[0]
    res["w_minus"], res["w_plus"] = wgrid[pos[0]], wgrid[pos[-1]]
    res["G"] = (wgrid, g)
    c = m.c
    res["G_c"] = G(c)          # absolute growth rate seen at a fixed road location
    if res["w_minus"] > c: res["class"] = "cuu"
    elif res["w_plus"] < c: res["class"] = "cdu"
    else: res["class"] = "au"
    return res
