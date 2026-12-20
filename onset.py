"""Short-wave onset: marginal modes lambda = i*omega exist for real xi  <=>  f(omega) = 0, with
f(w) = 1 + w^2/a^2 - (2 beta/a) cos(w tau_h) - 2 beta sin(w delta)/w - (2w/a) sin(w tau_v),  delta = tau_h - tau_v.
f(0) = 1 - 2 beta (1/a + delta)  (long-wave criterion)."""
import numpy as np, warnings; warnings.filterwarnings("ignore")
from scipy.optimize import brentq, minimize_scalar
from core import Model
from fast import Fast

def f(w, a, beta, th, tv):
    d = th - tv
    s = np.where(np.abs(w) < 1e-12, d, np.sin(w * d) / np.where(w == 0, 1, w))
    return 1 + w**2 / a**2 - (2*beta/a) * np.cos(w*th) - 2*beta*s - (2*w/a) * np.sin(w*tv)

def xi_of(w, a, beta, th, tv):
    one_minus_z = ((w**2/a) * np.exp(1j*w*th) - 1j*w*np.exp(1j*w*(th-tv))) / beta
    z = 1 - one_minus_z
    return (-np.angle(z)) % (2*np.pi), abs(z)

def fmin_pos(a, beta, th, tv, wmax=40):
    ws = np.linspace(1e-3, wmax, 8000)
    v = f(ws, a, beta, th, tv); i = np.argmin(v)
    r = minimize_scalar(lambda w: f(w, a, beta, th, tv), bounds=(ws[max(i-1,0)], ws[min(i+1,len(ws)-1)]), method="bounded")
    return r.fun, r.x

def onset_tau(a, kind, he=2.0, tmax=1.5):
    """smallest tau where a short-wave marginal mode appears (min_{w>0} f = 0, f(0) > 0)."""
    beta = 1/np.cosh(he-2)**2
    th = lambda t: t if kind in "AB" else 0.0
    tv = lambda t: t if kind in "BC" else 0.0
    g = lambda t: fmin_pos(a, beta, th(t), tv(t))[0]
    ts = np.linspace(1e-3, tmax, 300); vals = [g(t) for t in ts]
    for k in range(1, len(ts)):
        if vals[k-1] > 0 and vals[k] <= 0:
            t = brentq(g, ts[k-1], ts[k], xtol=1e-10)
            _, w = fmin_pos(a, beta, th(t), tv(t))
            return t, w
    return None, None
