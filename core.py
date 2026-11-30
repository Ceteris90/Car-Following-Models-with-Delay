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





    
