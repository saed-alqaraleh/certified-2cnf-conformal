"""Figure 2: achieved coverage against mean log2 set size on the official test sets.

Reads fig2_frontier_data.csv (exact Phase B values, cal+assess|test block) and
fig2_registered_contrast.json. Usage: python make_fig2_frontier.py <figure_data dir> <output pdf>
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import article_figstyle as S

S.apply()
import argparse
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("data_dir", type=Path)
parser.add_argument("out", type=Path)
args = parser.parse_args()
data_dir, out = args.data_dir, args.out
out.parent.mkdir(parents=True, exist_ok=True)
ARM = {"RD_WR": "quadratic", "2CNF_M0": "additive", "RD_PERM": "permuted",
       "BOX_M0": "interval", "CDIOC": "cdioc", "LP_RESTRICTED": "observed"}
D = defaultdict(list)
for r in csv.DictReader(open(data_dir / "fig2_frontier_data.csv")):
    D[(r["track"], ARM[r["method"]])].append({
        "eps": float(r["epsilon"]), "x": 100 * float(r["achieved_coverage"]),
        "xlo": 100 * float(r["coverage_ci95_low"]), "xhi": 100 * float(r["coverage_ci95_high"]),
        "y": float(r["mean_log2_size"]), "ylo": float(r["size_ci95_low"]), "yhi": float(r["size_ci95_high"])})
for v in D.values():
    v.sort(key=lambda r: -r["eps"])
assert len(D) == 24 and all(len(v) == 4 for v in D.values())
reg = json.load(open(data_dir / "fig2_registered_contrast.json"))


def pt(track, arm, eps):
    return next(r for r in D[(track, arm)] if abs(r["eps"] - eps) < 1e-9)


DRAW = ["cdioc", "interval", "permuted", "observed", "additive", "quadratic"]
TARGETS = [80, 85, 90, 95]


def draw(ax, track, big=False, top_labels=False):
    for t in TARGETS:
        ax.axvline(t, color=S.GUIDE, lw=0.7, ls=(0, (3, 2.2)), zorder=1)
    k = 1.0 if big else 0.85
    for arm in DRAW:
        st = S.ARMS[arm]
        rows = D[(track, arm)]
        ax.plot([r["x"] for r in rows], [r["y"] for r in rows], color=st["color"], ls=st["ls"],
                lw=st["lw"] * k, zorder=st["z"], solid_capstyle="round", dash_capstyle="round")
        for r in rows:
            ax.errorbar(r["x"], r["y"], xerr=[[r["x"] - r["xlo"]], [r["xhi"] - r["x"]]],
                        yerr=[[r["y"] - r["ylo"]], [r["yhi"] - r["y"]]], fmt="none", ecolor=st["color"],
                        elinewidth=0.55, capsize=1.3 if big else 1.0, capthick=0.55, alpha=0.85,
                        zorder=st["z"] - 0.5)
        ax.plot([r["x"] for r in rows], [r["y"] for r in rows], ls="none", marker=st["marker"],
                ms=st["ms"] * k, mfc=st["color"] if st["filled"] else "white",
                mec="white" if st["filled"] else st["color"], mew=0.6 if st["filled"] else 0.95,
                zorder=st["z"] + 0.5)
    ax.grid(axis="y", color=S.GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if top_labels:
        top = ax.secondary_xaxis("top")
        top.set_xticks(TARGETS)
        top.set_xticklabels([f"{t}%" for t in TARGETS])
        top.tick_params(length=0, pad=2, labelsize=7.6, labelcolor=S.INK3)
        top.spines["top"].set_visible(False)
        top.set_xlabel("Target coverage", fontsize=8, color=S.INK3, labelpad=3)


W = 6.29
fig = plt.figure(figsize=(W, 4.85))
handles = []
for arm in ["quadratic", "additive", "permuted", "observed", "interval", "cdioc"]:
    st = S.ARMS[arm]
    handles.append(Line2D([], [], color=st["color"], ls=st["ls"], lw=st["lw"], marker=st["marker"],
                          ms=st["ms"], mfc=st["color"] if st["filled"] else "white",
                          mec="white" if st["filled"] else st["color"], mew=0.8, label=st["label"]))
leg = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.997), ncol=3, frameon=False,
                 fontsize=8.2, handlelength=2.9, columnspacing=2.0, handletextpad=0.6, borderaxespad=0)
for t in leg.get_texts():
    t.set_color(S.INK)
    if t.get_text() == "Quadratic 2-CNF":
        t.set_fontfamily("cmb10")

# (a) Re-DocRED-28
axA = fig.add_axes([0.085, 0.47, 0.895, 0.365])
draw(axA, "ReD_q28", big=True, top_labels=True)
axA.set_xlim(74.0, 96.4)
axA.set_ylim(1.2, 15.6)
axA.set_xticks([75, 80, 85, 90, 95])
axA.set_xticklabels(["75%", "80%", "85%", "90%", "95%"])
axA.set_yticks([3, 6, 9, 12, 15])
axA.set_xlabel("Achieved coverage", labelpad=3)
axA.set_ylabel(r"Mean $\log_2$ set size (bits)", labelpad=4)
axA.text(0.0, 1.16, "(a)", transform=axA.transAxes, fontsize=9.5, va="bottom", **S.BOLD)
axA.text(0.045, 1.16, "Re-DocRED-28", transform=axA.transAxes, fontsize=9.5, va="bottom")

A, B, C = pt("ReD_q28", "quadratic", 0.10), pt("ReD_q28", "additive", 0.10), pt("ReD_q28", "quadratic", 0.05)
assert abs((B["y"] - A["y"]) - reg["mean_bits"]) < 1e-6
HALO = [pe.withStroke(linewidth=2.6, foreground="white")]
for P, ls in ((A, (0, (2.4, 1.6))), (C, "-")):
    axA.add_patch(FancyArrowPatch((B["x"], B["y"]), (P["x"], P["y"]), shrinkA=5.5, shrinkB=3.4,
                                  connectionstyle="arc3,rad=-0.18" if P is C else "arc3,rad=0",
                                  linestyle=ls, arrowstyle="-|>,head_length=4.2,head_width=2.4",
                                  color=S.INK, lw=0.95, zorder=25, path_effects=HALO))


def badge(P, s, color, dx, dy, note=None, side="right"):
    axA.annotate(s, xy=(P["x"], P["y"]), xytext=(dx, dy), textcoords="offset points", ha="center",
                 va="center", fontsize=8, color="white", zorder=30, family="cmb10",
                 bbox=dict(boxstyle="round,pad=0.3,rounding_size=0.35", fc=color, ec="white", lw=0.8),
                 arrowprops=dict(arrowstyle="-", color=color, lw=0.7, shrinkA=0, shrinkB=3.2))
    if note:
        axA.annotate(note, xy=(P["x"], P["y"]), xytext=(dx + (8 if side == "right" else -8), dy),
                     textcoords="offset points", ha="left" if side == "right" else "right", va="center",
                     fontsize=8.6, color=color, zorder=30, family="cmb10",
                     path_effects=[pe.withStroke(linewidth=2.4, foreground="white")])


ratio = lambda P: 2 ** (B["y"] - P["y"])
badge(B, "B", S.ADD, -10, 10)
badge(A, "A", S.QUAD, 0, -14, rf"{ratio(A):.1f}$\times$ smaller")
badge(C, "C", S.QUAD, 0, -14, rf"{ratio(C):.1f}$\times$ smaller", side="left")

small = [("GoE_q6", "(b)", "GoEmotions-6", (1.0, 4.1), [1, 2, 3, 4]),
         ("GoE_q28", "(c)", "GoEmotions-28", (3.4, 20.6), [4, 8, 12, 16, 20]),
         ("ReD_q6", "(d)", "Re-DocRED-6", (1.4, 4.4), [2, 3, 4])]
for (track, tag, title, ylim, yt), x0 in zip(small, [0.085, 0.41, 0.735]):
    ax = fig.add_axes([x0, 0.085, 0.245, 0.27])
    draw(ax, track)
    ax.set_xlim(77.8, 96.8)
    ax.set_ylim(*ylim)
    ax.set_xticks(TARGETS)
    ax.set_xticklabels([f"{t}%" for t in TARGETS])
    ax.set_yticks(yt)
    ax.text(0.0, 1.05, tag, transform=ax.transAxes, fontsize=9, va="bottom", **S.BOLD)
    ax.text(0.13, 1.05, title, transform=ax.transAxes, fontsize=9, va="bottom")
    if track == "GoE_q6":
        ax.set_ylabel(r"Mean $\log_2$ set size (bits)", labelpad=4)
    if track == "GoE_q28":
        ax.set_xlabel("Achieved coverage", labelpad=3)

fig.savefig(out, metadata={"Title": None, "Author": None, "Creator": None, "Producer": None,
                           "CreationDate": None})
fig.savefig(out.with_suffix(".png"), dpi=300, metadata={"Software": None})
print("wrote", out, f"A {ratio(A):.3f}x  C {ratio(C):.3f}x")
