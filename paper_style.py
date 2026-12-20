
"""Shared house style for the paper's figures (Nature-style widths, sans-serif type).
Usage:  import paper_style as ps; ps.apply();  fig = plt.figure(figsize=(ps.DOUBLE, 3.0))"""
import numpy as np, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

MM = 1/25.4
SINGLE, ONEHALF, DOUBLE = 89*MM, 120*MM, 183*MM          # journal column widths (in)

# instability classes: 0 stable, 1 cuu, 2 au, 3 cdu, 4 locally unstable
CLASS_COLORS = ["#F0F0F0", "#2F6DB5", "#C8423B", "#F2B134", "#8E949C"]
CLASS_LABELS = ["string stable", "convectively upstream (cuu)", "absolutely unstable (au)",
                "convectively downstream (cdu)", "locally (platoon) unstable"]
CLASS_SHORT = ["stable", "cuu", "au", "cdu", "local"]
CMAP = ListedColormap(CLASS_COLORS); NORM = BoundaryNorm(np.arange(-0.5, 5.5), 5)
INK, GREY, LIGHT = "#222222", "#6B6B6B", "#BDBDBD"
THEORY = "#111111"          # analytic curves
ONSET = "#7B3294"           # short-wave onset curve (purple, outside the class palette)

def _font():
    """First installed TrueType Helvetica-like font (TrueType embeds cleanly in PDF for journal checks)."""
    from matplotlib import font_manager as fm
    have = {f.name for f in fm.fontManager.ttflist if f.fname.lower().endswith((".ttf", ".ttc"))}
    return next((f for f in ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans") if f in have), "DejaVu Sans")

def apply(base=8, small=7):
    f = _font()
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [f, "DejaVu Sans"],
        "mathtext.fontset": "custom", "mathtext.rm": f, "mathtext.it": f"{f}:italic",
        "mathtext.bf": f"{f}:bold", "mathtext.sf": f, "mathtext.fallback": "stixsans",
        "font.size": base, "axes.labelsize": base, "axes.titlesize": base, "legend.fontsize": small,
        "xtick.labelsize": small, "ytick.labelsize": small,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.45, "ytick.minor.width": 0.45,
        "xtick.major.size": 2.8, "ytick.major.size": 2.8, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
        "xtick.direction": "out", "ytick.direction": "out", "xtick.major.pad": 2.5, "ytick.major.pad": 2.5,
        "axes.labelpad": 3.0, "axes.titlepad": 4.0, "axes.titlelocation": "left", "axes.titleweight": "normal",
        "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "lines.linewidth": 1.1, "lines.solid_capstyle": "round",
        "legend.frameon": False, "legend.handlelength": 1.6, "legend.handletextpad": 0.5,
        "legend.borderaxespad": 0.3, "legend.columnspacing": 1.2, "legend.labelspacing": 0.35,
        "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "image.interpolation": "nearest",
    })

def letter(ax, s, dx=-0.02, dy=0.0, fig=None):
    """Bold lowercase panel letter at the top-left corner of the axes' tight box."""
    fig = fig or ax.figure
    fig.canvas.draw(); bb = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    pos = ax.get_position()
    fig.text(bb.x0 + dx, pos.y1 + dy, s, fontsize=mpl.rcParams["font.size"] + 1, fontweight="bold",
             va="bottom", ha="left")

def class_map(ax, xs, ys, C, **kw):
    return ax.pcolormesh(xs, ys, np.ma.masked_less(C, 0), cmap=CMAP, norm=NORM, shading="nearest",
                         rasterized=True, linewidth=0, **kw)

def class_handles(present=range(5), short=False):
    labs = CLASS_SHORT if short else CLASS_LABELS
    return [Patch(facecolor=CLASS_COLORS[i], edgecolor="#9A9A9A" if i == 0 else CLASS_COLORS[i], lw=0.4,
                  label=labs[i]) for i in present]
