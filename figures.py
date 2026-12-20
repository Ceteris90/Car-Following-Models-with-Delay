"""Draws every figure of the paper from data/*.npz (made by compute.py) into figures/.

    python figures.py            # all figures
    python figures.py fig3       # one figure
    python figures.py --pdf      # PDF instead of PNG (for the LaTeX manuscript)

Models A, B and C appear in every figure that compares the placement of the delay.
"""
import sys, pathlib
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.legend_handler import HandlerTuple
from scipy.ndimage import gaussian_filter, zoom
from scipy.interpolate import RegularGridInterpolator
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper_style as ps
from core import dV
from compute import DATA, CASES, TAU_CASES, ONSET_A, HT, IDM_CAV, IDM_CAR, ht_dV, idm_derivs, case_model

OUT = HERE / "figures"
MODELS, KINDS = "ABC", ("cuu", "au", "cdu")
DARK = {"cuu": "#2F6DB5", "au": "#C8423B", "cdu": "#C98A12"}       # class colours for lines and text
NAMES = {"cuu": "Convectively upstream (cuu)", "au": "Absolutely unstable (au)", "cdu": "Convectively downstream (cdu)"}
DELAYED = {"A": r"$\tau_h = \tau$", "B": r"$\tau_h = \tau_v = \tau$", "C": r"$\tau_v = \tau$"}
DASH = (0, (4, 2))
MINUS = str.maketrans("-", "−")

def load(name): return dict(np.load(DATA / f"{name}.npz"))
def neg(ticks): return [f"{t:g}".translate(MINUS) for t in ticks]

# ---------------------------------------------------------------- shared pieces
def draw_classes(ax, name, f=4, sigma=0.6):
    """Class map with boundaries smoothed below one grid cell; the locally unstable region
    comes from the sign of the continuous platoon eigenvalue P."""
    d = load(name); xs, ys, C = d["xs"], d["ys"], d["C"]
    one_hot = [zoom(gaussian_filter((C == k).astype(float), sigma), f, order=1) for k in range(4)]
    Cs = np.argmax(one_hot, 0)
    X2, Y2 = np.linspace(xs[0], xs[-1], Cs.shape[1]), np.linspace(ys[0], ys[-1], Cs.shape[0])
    P = RegularGridInterpolator((ys, xs), d["P"])(np.stack(np.meshgrid(Y2, X2, indexing="ij"), -1))
    Cs[P > 1e-9] = 4
    ax.pcolormesh(X2, Y2, Cs, cmap=ps.CMAP, norm=ps.NORM, shading="nearest", rasterized=True)
    ax.set_xlim(xs[0], xs[-1]); ax.set_ylim(ys[0], ys[-1])
    return set(np.unique(Cs).tolist())

def class_legend(fig, present, extra=(), y=0.06, ncol=None):
    labels = ["string stable", "cuu", "au", "cdu", "locally unstable"]
    h = [Patch(facecolor=ps.CLASS_COLORS[k], edgecolor="#A0A0A0" if k == 0 else "none", lw=0.4, label=labels[k])
         for k in sorted(present)] + list(extra)
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol or len(h),
               handlelength=1.4, columnspacing=1.4)

LONGWAVE = Line2D([], [], color=ps.THEORY, ls=DASH, lw=1.0, label="long-wave threshold")

def longwave_a(beta, delta):
    """Lemma 1: string stable for a > 2 beta / (1 - 2 beta delta), delta = tau_h - tau_v."""
    den = 1 - 2 * beta * delta
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, 2 * beta / den, np.nan)

def row_label(ax, text, pad=34):
    """Bold model label to the left of a row of panels."""
    ax.annotate(text, xy=(0, 0.5), xycoords="axes fraction", xytext=(-pad, 0), textcoords="offset points",
                rotation=90, ha="center", va="center", fontweight="bold", linespacing=1.3)

FORMAT = "png"            # "pdf" for the LaTeX manuscript: python figures.py --pdf

def save(fig, name):
    OUT.mkdir(exist_ok=True); path = OUT / f"{name}.{FORMAT}"
    fig.savefig(path, dpi=400); plt.close(fig); print("saved", path.name)
    return path

def grid(nrow, ncol, height, **kw):
    fig = plt.figure(figsize=(ps.DOUBLE, height))
    gs = fig.add_gridspec(nrow, ncol, **kw)
    return fig, gs

def letters(axs):
    for ax, l in zip(axs, "abcdefghijkl"): ps.letter(ax, l)

# ---------------------------------------------------------------- Fig. 1: space-time diagrams, 3 models x 3 classes
def fig1():
    d = load("sims"); t = d["t"]
    cmap = ListedColormap(plt.get_cmap("magma_r")(np.linspace(0.04, 0.96, 256))); cmap.set_under("white")
    norm = Normalize(-10, 0)
    fig, gs = grid(3, 4, 6.3, width_ratios=[1, 1, 1, 0.045], wspace=0.10, hspace=0.30,
                   left=0.12, right=0.925, bottom=0.075, top=0.955)
    axs = []
    for r, k in enumerate(MODELS):
        for c, cl in enumerate(KINDS):
            ax = fig.add_subplot(gs[r, c]); axs.append(ax)
            m = case_model(k, cl); A = d[f"{k}_{cl}_A"]; j = np.arange(A.shape[1])
            X = -(j - 400)[None, :] * m.he + m.ve * t[:, None]       # equilibrium road position of car j
            pc = ax.pcolormesh(X, np.repeat(t[:, None], len(j), 1), np.log10(np.maximum(A, 1e-300)),
                               cmap=cmap, norm=norm, shading="gouraud", rasterized=True)
            ax.axvline(0, color="#1f9e89", lw=0.9, ls=(0, (3, 2)))
            ax.set(xlim=(-480, 480), ylim=(0, 220), xticks=[-400, -200, 0, 200, 400], yticks=range(0, 201, 100))
            ax.set_xticklabels(neg(ax.get_xticks()))
            ax.text(0.03, 0.04, rf"$h_e = {m.he:g}$, $a = {m.a:g}$" + "\n" + rf"$G(c) = {d[f'{k}_{cl}_Gc']:+.2f}$".translate(MINUS),
                    transform=ax.transAxes, va="bottom", fontsize=7, linespacing=1.35)
            if r == 0: ax.set_title(NAMES[cl], pad=5)
            if r == 2: ax.set_xlabel(r"road position $x$")
            else: ax.tick_params(labelbottom=False)
            if c: ax.tick_params(labelleft=False)
            else:
                ax.set_ylabel(r"time $t$"); row_label(ax, f"Model {k}\n{DELAYED[k]}".replace(r"\tau$", rf"{TAU_CASES:g}$"), pad=50)
    axs[0].text(14, 110, "fixed\nroad point", fontsize=7, color="#1a7f6e", ha="left", va="center",
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.8))
    cax = fig.add_subplot(gs[1, 3])
    cb = fig.colorbar(pc, cax=cax, extend="both", ticks=range(-10, 1, 2))
    cb.set_label(r"$\log_{10}\,|\dot y_j|$  (kick $10^{-6}$)"); cb.outline.set_linewidth(0.5); cb.ax.set_yticklabels(neg(range(-10, 1, 2)))
    letters(axs)
    return save(fig, "fig1_spacetime")

# ---------------------------------------------------------------- Fig. 2: method, 3 models x (3 spectra + pinch)
def fig2():
    d = load("spectra")
    fig, gs = grid(3, 4, 6.2, wspace=0.42, hspace=0.42, left=0.12, right=0.985, bottom=0.115, top=0.955)
    axs = []; dot = lambda c: Line2D([], [], ls="", marker="o", ms=3, color=c)
    for r, k in enumerate(MODELS):
        for c, cl in enumerate(KINDS):
            ax = fig.add_subplot(gs[r, c]); axs.append(ax); i = f"{k}_{cl}"
            g0, g1, s = d[f"{i}_g0"], d[f"{i}_g1"], complex(d[f"{i}_saddle"])
            ax.scatter(g0.real, g0.imag, s=0.25, c="#A9A9A9", lw=0, rasterized=True)
            ax.scatter(g1.real, g1.imag, s=0.25, c=DARK[cl], lw=0, rasterized=True)
            ax.plot([s.real] * 2, [s.imag, -s.imag], "x", ms=5.5, mew=1.4, color=ps.INK, zorder=5)
            ax.axvline(0, color=ps.INK, lw=0.6, ls=(0, (3, 2)))
            near = np.r_[g0[g0.real > -1.6], g1[g1.real > -1.6]]
            ym = min(np.ceil(1.15 * np.abs(near.imag).max()), 6)
            ax.set(xlim=(-1.6, 0.45), ylim=(-ym, ym), xticks=[-1.5, -1, -0.5, 0])
            ax.set_xticklabels(neg(ax.get_xticks())); ax.set_yticklabels(neg(ax.get_yticks()))
            ax.set_title(f"{cl}:  $G(c) = {d[f'{i}_Gc']:+.2f}$".translate(MINUS), pad=4)
            if r == 2: ax.set_xlabel(r"growth rate  Re $\lambda - \eta c$")
            if c == 0:
                ax.set_ylabel(r"frequency  Im $\lambda$"); row_label(ax, f"Model {k}\n{DELAYED[k]}".replace(r"\tau$", rf"{TAU_CASES:g}$"), pad=50)
        ax = fig.add_subplot(gs[r, 3]); axs.append(ax)        # pinch at this model's au saddle
        Z, zs, phs = d[f"{k}_phi"], complex(d[f"{k}_zeta_s"]), complex(d[f"{k}_phi_s"])
        lo, hi = np.percentile(Z.real, 2), np.percentile(Z.real, 98)
        ax.contourf(d[f"{k}_xi"], d[f"{k}_eta"], Z.real, levels=40, cmap="RdBu_r",
                    norm=TwoSlopeNorm(phs.real, min(lo, phs.real - 1e-3), max(hi, phs.real + 1e-3)), alpha=0.55)
        ax.contour(d[f"{k}_xi"], d[f"{k}_eta"], Z.real, levels=12, colors="#7a7a7a", linewidths=0.35)
        ax.contour(d[f"{k}_xi"], d[f"{k}_eta"], Z.real, levels=[phs.real], colors=ps.INK, linewidths=0.9)
        ax.contour(d[f"{k}_xi"], d[f"{k}_eta"], Z.imag, levels=[phs.imag], colors=DARK["au"], linewidths=1.1)
        if d[f"{k}_eta"][0] < 0 < d[f"{k}_eta"][-1]: ax.axhline(0, color=ps.INK, lw=0.6, ls=(0, (3, 2)))
        ax.plot(zs.real, zs.imag, "x", ms=6, mew=1.5, color=ps.INK, zorder=5)
        ax.set_title("pinch at the au saddle", pad=4); ax.set_ylabel(r"weight $\eta$")
        ax.set_yticklabels(neg(np.round(ax.get_yticks(), 2)))
        if r == 2: ax.set_xlabel(r"wavenumber $\xi$")
    fig.legend([dot("#A9A9A9"), tuple(dot(c) for c in DARK.values()), Line2D([], [], ls="", marker="x", ms=5, mew=1.3, color=ps.INK),
                Line2D([], [], color=ps.INK, lw=0.9), Line2D([], [], color=DARK["au"], lw=1.1), Line2D([], [], color=ps.INK, lw=0.6, ls=(0, (3, 2)))],
               ["spectrum, real $\\xi$ ($\\eta = 0$)", "spectrum at optimal weight $\\eta$*", "pinched saddle",
                r"Re $\phi$ = Re $\phi_s$ (d, h, l)", "steepest path", r"real $\xi$ axis"],
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.1)}, loc="upper center", bbox_to_anchor=(0.5, 0.045),
               ncol=6, handlelength=2.0, columnspacing=1.2)
    letters(axs)
    return save(fig, "fig2_method")

# ---------------------------------------------------------------- Fig. 3: (h_e, a) plane, no delay and models A, B, C
def fig3():
    panels = [("plane_0", "No delay", 0.0)] + [(f"plane_{k}", f"Model {k}, " + r"$\tau = 0.5$", dl)
                                              for k, dl in zip("ABC", (0.5, 0.0, -0.5))]
    fig, gs = grid(1, 4, 2.25, wspace=0.08, left=0.06, right=0.985, bottom=0.27, top=0.9)
    axs = [fig.add_subplot(gs[0, i]) for i in range(4)]
    h = np.linspace(0.5, 4, 600); present = set()
    for i, (ax, (name, title, delta)) in enumerate(zip(axs, panels)):
        present |= draw_classes(ax, name)
        ax.plot(h, longwave_a(dV(h), delta), color=ps.THEORY, ls=DASH, lw=1.0)
        ax.set(title=title, xlabel=r"headway $h_e$", xticks=[1, 2, 3, 4], yticks=[0.5, 1, 1.5, 2, 2.5])
        if i: ax.tick_params(labelleft=False)
        else: ax.set_ylabel(r"sensitivity $a$")
    letters(axs)
    class_legend(fig, present, [LONGWAVE], y=0.075)
    return save(fig, "fig3_planes")

# ---------------------------------------------------------------- Fig. 4: onset, one column per model
def fig4():
    d = load("onset")
    fig, gs = grid(2, 3, 4.6, wspace=0.30, hspace=0.62, left=0.075, right=0.985, bottom=0.13, top=0.94)
    top = [fig.add_subplot(gs[0, i]) for i in range(3)]; bot = [fig.add_subplot(gs[1, i]) for i in range(3)]
    for i, k in enumerate(MODELS):
        g = lambda key: d[f"{k}_{key}"]
        ts, tau_au, xi, a = float(g("tstar")), float(g("tau_au")), g("xi"), float(g("a"))
        ax = top[i]
        for y, c, lw in zip(g("disp"), ("#9A9A9A", ps.INK, DARK["au"]), (1.0, 1.2, 1.0)):
            ax.plot(xi, y, color=c, lw=lw)
        ax.axhline(0, color=ps.INK, lw=0.5, ls=(0, (3, 2)))
        yl, yt = ((-1.2, 0.2), [-1.2, -0.8, -0.4, 0]) if k == "A" else ((-0.7, 0.2), [-0.6, -0.4, -0.2, 0, 0.2])
        ax.set(xlim=(0, 2 * np.pi), ylim=yl, xticks=np.arange(5) * np.pi / 2, xlabel=r"wavenumber $\xi$", yticks=yt)
        ax.set_xticklabels(["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"]); ax.set_yticklabels(neg(np.round(ax.get_yticks(), 1)))
        if i == 2: ax.tick_params(labelleft=False)                 # b and c share a range; a has its own
        ax.set_title(f"Model {k} ({DELAYED[k]}),  $a = {a:g}$, $h_e = 2$", pad=4)
        delta = {"A": ts, "B": 0.0, "C": -ts}[k]               # tau_h - tau_v at onset
        long = abs(1 - 2 * (1 / a + delta)) < 1e-3                # f(0) = 0: Lemma 1 threshold
        lab = ("long-wave onset" if long else "short-wave onset") + (",  " if long else "\n") + f"$\\tau$* = {ts:.4f}"
        ax.text(0.5, 0.97 if long else 0.04, lab, transform=ax.transAxes, ha="center", va="top" if long else "bottom",
                fontsize=7,                                        # free space: above zero (A) or bottom (B, C)
                bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))
        bx = bot[i]; t = g("taus")
        bx.axvspan(ts, tau_au, color=ps.CLASS_COLORS[1], alpha=0.25, lw=0)
        bx.axvspan(tau_au, t[-1], color=ps.CLASS_COLORS[2], alpha=0.18, lw=0)
        for x in (ts, tau_au): bx.axvline(x, color=ps.GREY, lw=0.5, ls=(0, (1, 1.5)))
        bx.plot(t, g("S0"), color=ps.INK, lw=1.2); bx.plot(t, g("Gc"), color=DARK["au"], lw=1.2)
        bx.axhline(0, color=ps.INK, lw=0.5, ls=(0, (3, 2)))
        y0, y1 = np.nanmin(g("Gc")), np.nanmax(g("S0"))
        bx.set(xlim=(t[0], t[-1]), ylim=(y0 - 0.25 * (y1 - y0), y1 + 0.18 * (y1 - y0)), xlabel=r"reaction time $\tau$")
        bx.set_yticklabels(neg(np.round(bx.get_yticks(), 3)))
        yl = bx.get_ylim(); ytxt = yl[1] - 0.06 * (yl[1] - yl[0])
        bx.text((t[0] + ts) / 2, ytxt, "stable", ha="center", va="center", fontsize=7, color=ps.GREY)
        bx.text((tau_au + t[-1]) / 2, ytxt, "au", ha="center", va="center", fontsize=7, color="#A2302A")
        yb = yl[0] + 0.1 * (yl[1] - yl[0])
        bx.annotate("", xy=(ts, yb), xytext=(tau_au, yb), arrowprops=dict(arrowstyle="<->", lw=0.6, shrinkA=0, shrinkB=0))
        bx.text(tau_au + 0.01 * (t[-1] - t[0]), yb, f"cuu: $\\Delta\\tau$ = {tau_au - ts:.4f}", ha="left", va="center",
                fontsize=7, color=DARK["cuu"])
    top[0].set_ylabel(r"Re $\lambda_{\max}(\xi)$"); bot[0].set_ylabel("growth rate")
    fig.legend([Line2D([], [], color=c, lw=1.1) for c in ("#9A9A9A", ps.INK, DARK["au"])],
               [r"$\tau$* − 0.03", r"$\tau$*", r"$\tau$* + 0.03"], loc="center", bbox_to_anchor=(0.5, 0.505), ncol=3, handlelength=1.6)
    fig.legend([Line2D([], [], color=ps.INK, lw=1.2), Line2D([], [], color=DARK["au"], lw=1.2)],
               ["$S(0)$: largest growth rate", "$G(c)$: growth at a fixed road point"],
               loc="upper center", bbox_to_anchor=(0.5, 0.035), ncol=2, handlelength=1.6)
    letters(top + bot)
    return save(fig, "fig4_onset")

# ---------------------------------------------------------------- Fig. 5: (tau_h, tau_v) plane with models A, B, C
def fig5():
    sw = load("shortwave"); TH, TV = np.meshgrid(sw["th"], sw["tv"])
    fig, gs = grid(1, 2, 3.55, wspace=0.07, left=0.075, right=0.985, bottom=0.2, top=0.93)
    axs = [fig.add_subplot(gs[0, i]) for i in range(2)]
    present = set(); box = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9)
    for i, (ax, a) in enumerate(zip(axs, (1.6, 2.3))):
        present |= draw_classes(ax, f"delays_{a}")
        x = np.linspace(0, 1, 50); ax.plot(x, x - (0.5 - 1 / a), color=ps.THEORY, ls=DASH, lw=1.0)
        P = load(f"delays_{a}")["P"]; loc = RegularGridInterpolator((np.linspace(0, 1, P.shape[0]),) * 2, P)(np.stack([TV, TH], -1)) > 0
        ax.contour(TH, TV, np.where((sw[f"f0_{a}"] > 0.02) & ~loc, sw[f"fmin_{a}"], np.nan), levels=[0], colors=ps.ONSET, linewidths=1.4)
        # the three models: A is the tau_h axis, C the tau_v axis, B the diagonal
        ax.plot([0, 1], [0, 1], color=ps.INK, ls=(0, (1, 1.6)), lw=0.8)
        for s, xy in (("A", (0.955, 0.035)), ("B", (0.83, 0.87)), ("C", (0.035, 0.955))):
            ax.text(*xy, s, fontweight="bold", ha="center", va="center", bbox=box, zorder=5)
        ax.set(aspect="equal", xticks=np.arange(0, 1.01, 0.2), yticks=np.arange(0, 1.01, 0.2), xlabel=r"gap-perception delay $\tau_h$",
               title=rf"$a = {a}$ ({'unstable' if a < 2 else 'stable'} without delay)")
        if i: ax.tick_params(labelleft=False)
        else: ax.set_ylabel(r"own-speed delay $\tau_v$")
    letters(axs)
    extra = [Line2D([], [], color=ps.THEORY, ls=DASH, lw=1.0, label=r"long-wave: $\tau_h - \tau_v = \frac{1}{2\beta} - \frac{1}{a}$"),
             Line2D([], [], color=ps.ONSET, lw=1.4, label="short-wave onset"),
             Line2D([], [], color=ps.INK, ls=(0, (1, 1.6)), lw=0.8, label=r"model B ($\tau_h = \tau_v$); A, C on the axes")]
    class_legend(fig, present, extra, y=0.085, ncol=4)
    return save(fig, "fig5_delays")

# ---------------------------------------------------------------- Fig. 7: physical units, 3 vehicle models x 3 delay placements
def fig7():
    sg, rho = np.linspace(3, 30, 400), np.linspace(8, 125, 400)
    def lw_field(Fh, Fv, Fr, dvh):   # generalised Lemma 1, > 0 stable; dvh = tau_v - tau_h
        c1 = Fh / Fv; return (c1 ** 2 * (1 + Fv * dvh) + Fr * c1 - Fh / 2) / Fv
    k_ = HT["kappa"]
    der = {"ovm": (k_ * ht_dV(sg), -k_ + 0 * sg, 0 * sg),
           **{f: tuple(np.array([idm_derivs(r / 1000, q) for r in rho]).T) for f, q in (("idm", IDM_CAR), ("cav", IDM_CAV))}}
    dvh = {"A": -1, "B": 0, "C": 1}                            # tau_v - tau_h = dvh * tau
    rows = [("ovm", "OVM\n(Helbing–Tilch)", sg, 1.6), ("idm", "IDM\n(human)", rho, 1.6), ("cav", "IDM\n(CAV-tuned)", rho, 1.0)]
    cols = {"A": r"A: leader information late ($\tau_h = \tau_r = \tau$)", "B": r"B: uniform delay ($\tau_h = \tau_v = \tau_r = \tau$)",
            "C": r"C: own speed late ($\tau_v = \tau$)"}
    fig, gs = grid(3, 3, 6.4, wspace=0.10, hspace=0.40, left=0.105, right=0.985, bottom=0.12, top=0.955)
    axs = []; present = set()
    for r, (fam, label, x, ymax) in enumerate(rows):
        tg = np.linspace(0, ymax, 300)
        for c, k in enumerate(MODELS):
            ax = fig.add_subplot(gs[r, c]); axs.append(ax)
            present |= draw_classes(ax, f"phys_{fam}_{k}")
            Fh, Fv, Fr = (v[None, :] for v in der[fam])
            ax.contour(x, tg, lw_field(Fh, Fv, Fr, dvh[k] * tg[:, None]), levels=[0], colors=ps.THEORY, linestyles=[DASH], linewidths=1.0)
            if fam == "cav":
                ax.add_patch(Rectangle((8, 0.05), 117, 0.25, fill=False, hatch="////", ec="#333333", lw=0.6))
            else:
                for hr in (0.7, 1.5): ax.axhline(hr, color=ps.INK, lw=0.6, ls=(0, (1.5, 1.5)))
            ax.set_yticks(np.arange(0, ymax + 0.01, 0.4 if ymax > 1.1 else 0.2))
            ax.set_xlabel(r"equilibrium gap $s_e$ (m)" if fam == "ovm" else r"density $\rho$ (veh km$^{-1}$)")
            if fam != "ovm": ax.set_xticks(range(20, 121, 20))
            if r == 0: ax.set_title(cols[k], pad=5)
            if c: ax.tick_params(labelleft=False)
            else: ax.set_ylabel(r"reaction time $\tau$ (s)"); row_label(ax, label, pad=38)
    axs[6].text(12, 0.33, "CAV delays 0.05–0.3 s", fontsize=7, va="bottom", bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.9))
    letters(axs)
    extra = [Line2D([], [], color=ps.THEORY, ls=DASH, lw=1.0, label="long-wave boundary (Lemma 1)"),
             Line2D([], [], color=ps.INK, lw=0.6, ls=(0, (1.5, 1.5)), label="human reaction times 0.7–1.5 s"),
             Patch(facecolor="none", edgecolor="#333333", hatch="////", lw=0.6, label="CAV delays")]
    class_legend(fig, present, extra, y=0.055, ncol=4)
    return save(fig, "fig7_physical")

# ---------------------------------------------------------------- Fig. S: (tau, a) plane for A, B, C
def figS():
    fig, gs = grid(1, 3, 2.35, wspace=0.08, left=0.065, right=0.985, bottom=0.25, top=0.9, width_ratios=[0.9, 0.9, 1.2])
    axs = [fig.add_subplot(gs[0, i]) for i in range(3)]; present = set()
    for i, (ax, k) in enumerate(zip(axs, MODELS)):
        present |= draw_classes(ax, f"tau_{k}")
        t = np.linspace(0, ax.get_xlim()[1], 400)
        ax.plot(t, longwave_a(1.0, {"A": t, "B": 0 * t, "C": -t}[k]), color=ps.THEORY, ls=DASH, lw=1.0)
        ax.set(title=f"Model {k} ({DELAYED[k]})", xlabel=r"reaction time $\tau$", yticks=[0.5, 1, 1.5, 2, 2.5],
               xticks=np.arange(0, t[-1] + 0.01, 0.3 if k == "C" else 0.2))
        if i: ax.tick_params(labelleft=False)
        else: ax.set_ylabel(r"sensitivity $a$  ($h_e = 2$)")
    letters(axs)
    class_legend(fig, present, [LONGWAVE], y=0.06)
    return save(fig, "figS_tau")

# ---------------------------------------------------------------- Fig. 6: nonlinear stop-and-go waves on a ring
MODEL_COL = {"none": ps.INK, "A": "#D95F02", "B": "#1B9E77", "C": "#7570B3"}
MODEL_LAB = {"none": "no delay", "A": r"A: gap late ($\tau_h = 0.2$)", "B": r"B: all late ($\tau_h = \tau_v = 0.2$)",
             "C": r"C: own speed late ($\tau_v = 0.2$)"}

def fig6():
    """Branches of stop-and-go waves (ring of 20 cars, a = 1, one wave). data/fig6_branches.npz holds the curves of
    the earlier figure (harmonic balance + pseudo-arclength continuation), read back from its vector PDF."""
    d = load("fig6_branches")
    fig, gs = grid(1, 3, 2.55, wspace=0.32, left=0.065, right=0.985, bottom=0.34, top=0.89, width_ratios=[1.05, 1, 1])
    ax, bx, cx = (fig.add_subplot(gs[0, i]) for i in range(3))
    for lab in ("none", "A", "B", "C"):
        col = MODEL_COL[lab]
        s = d[f"a_{lab}_stable_0"]; ax.plot(s[:, 0], s[:, 1], color=col, lw=1.3, zorder=3)
        for i in (0, 1):
            u = d[f"a_{lab}_unstable_{i}"]; ax.plot(u[:, 0], u[:, 1], color=col, lw=1.0, ls=(0, (1, 1.4)))
            hopf = u[np.argmin(u[:, 1])]; ax.plot(*hopf, "o", ms=3.2, mfc="white", mec=col, mew=0.9, zorder=4)
        ax.plot(*s[0], "o", ms=2.4, color=col, zorder=4); ax.plot(*s[-1], "o", ms=2.4, color=col, zorder=4)
        b = d[f"b_{lab}_stable_0"]; bx.plot(b[:, 0], b[:, 1], color=col, lw=1.3)
        c = d[f"c_{lab}_stable_0"]; cx.plot(c[:, 0], c[:, 1], color=col, lw=1.3)
        cx.plot(c[-1, 0], c[-1, 1], "|", ms=5, mew=1.0, color=col)
    ax.set(xlim=(0.25, 3.85), ylim=(-0.07, 2.1), xticks=[1, 2, 3], yticks=[0, 0.5, 1, 1.5, 2],
           xlabel=r"headway $h_e$", ylabel=r"velocity amplitude $\max v - \min v$")
    ax.set_title("Stop-and-go amplitude", pad=4)
    for a_ in (ax, bx): a_.axvline(1.75, color=ps.LIGHT, lw=0.7, zorder=0)
    ax.text(1.79, 0.1, "c", fontsize=7, color=ps.GREY, fontweight="bold")
    bx.set(xlim=(0.25, 3.85), ylim=(27.5, 45.5), xticks=[1, 2, 3], xlabel=r"headway $h_e$", ylabel=r"period $T$")
    bx.set_title("Period of the stable waves", pad=4)
    for lab, dy in (("A", 0), ("B", 0.55), ("none", -0.55), ("C", 0)):
        b = d[f"b_{lab}_stable_0"]
        bx.text(2.05, np.interp(2.05, b[:, 0], b[:, 1]) + 0.55 + dy, {"none": "no delay"}.get(lab, lab),
                color=MODEL_COL[lab], fontsize=7, ha="center", va="bottom", fontweight="bold")
    cx.set(xlim=(0, 46), ylim=(0, 2.1), xticks=[0, 10, 20, 30, 40], yticks=[0, 0.5, 1, 1.5, 2],
           xlabel=r"time $t$ within one period", ylabel=r"speed $v_1$ of one car")
    cx.set_title(r"One period at $h_e = 1.75$", pad=4)
    letters([ax, bx, cx])
    h = [Line2D([], [], color=MODEL_COL[k], lw=1.3, label=MODEL_LAB[k]) for k in ("none", "A", "B", "C")]
    h2 = [Line2D([], [], color=ps.GREY, lw=1.3, label="stable"),
          Line2D([], [], color=ps.GREY, lw=1.0, ls=(0, (1, 1.4)), label="unstable"),
          Line2D([], [], ls="", marker="o", ms=3.2, mfc="white", mec=ps.GREY, mew=0.9, label="Hopf point"),
          Line2D([], [], ls="", marker="o", ms=2.4, color=ps.GREY, label="fold")]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.115), ncol=4, columnspacing=1.6, handlelength=1.8)
    fig.legend(handles=h2, loc="upper center", bbox_to_anchor=(0.5, 0.045), ncol=4, columnspacing=1.6, handlelength=1.8)
    return save(fig, "fig6_models")

FIGS = dict(fig1=fig1, fig2=fig2, fig3=fig3, fig4=fig4, fig5=fig5, fig6=fig6, fig7=fig7, figS=figS)

if __name__ == "__main__":
    ps.apply()
    if "--pdf" in sys.argv: FORMAT = "pdf"
    for name in [a for a in sys.argv[1:] if a != "--pdf"] or FIGS: FIGS[name]()
