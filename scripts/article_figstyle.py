"""House style shared with the article's existing figures (Computer Modern, article palette)."""
import matplotlib as mpl

INK, INK2, INK3 = "#1F1F1D", "#4A4945", "#72716C"
RULE, GRID, GUIDE = "#BDBCB7", "#E9E8E4", "#A9A8A3"
QUAD, ADD, PERM, OBS = "#2A78D6", "#EB6834", "#EDA100", "#008300"   # as in the article's Figure 3

ARMS = {
    "quadratic": dict(label="Quadratic 2-CNF", color=QUAD, marker="o", ls="-", lw=2.2, ms=5.2, filled=True, z=10),
    "additive": dict(label="Additive 2-CNF", color=ADD, marker="s", ls="-", lw=1.35, ms=4.2, filled=True, z=8),
    "permuted": dict(label="Permuted-label 2-CNF", color=PERM, marker="D", ls=(0, (3.4, 1.4)), lw=1.15, ms=3.9, filled=True, z=7),
    "observed": dict(label="Observed support", color=OBS, marker="P", ls=(0, (4.5, 1.5, 1.2, 1.5)), lw=1.05, ms=4.8, filled=False, z=6),
    "interval": dict(label="Marginal interval", color="#7E7D78", marker="^", ls=(0, (5, 2)), lw=1.0, ms=4.6, filled=False, z=5),
    "cdioc": dict(label="CDioC", color="#ABAAA5", marker="v", ls=(0, (1.1, 1.3)), lw=1.1, ms=4.6, filled=False, z=4),
}
BOLD = dict(family="cmb10")


def apply():
    mpl.rcParams.update({
        "font.family": "cmr10", "font.size": 8.5,
        "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
        "axes.edgecolor": RULE, "axes.linewidth": 0.7, "axes.labelcolor": INK, "axes.labelsize": 8.5,
        "xtick.color": RULE, "ytick.color": RULE, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600,
    })
