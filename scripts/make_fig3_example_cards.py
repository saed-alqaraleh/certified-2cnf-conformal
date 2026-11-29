"""Figure 3: held-out GoEmotions-6 example (card design), in the article's type and colours.

Reads fig1_example.json (vote_counts keyed neutral,disapproval).
Usage: python make_fig3_example_cards.py <figure_data dir> <output pdf>
"""
import json
import math
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import FancyBboxPatch, Circle, Wedge, FancyArrowPatch, Rectangle

import argparse
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("data_dir", type=Path)
parser.add_argument("out", type=Path)
args = parser.parse_args()
data_dir, out = args.data_dir, args.out
out.parent.mkdir(parents=True, exist_ok=True)
ex = json.load(open(data_dir / "fig1_example.json"))
votes = ex["vote_counts"]                        # key = neutral, disapproval
assert tuple(votes[k] for k in ("00", "10", "01", "11")) == (2, 1, 2, 0)
assert (ex["interval_size"], ex["quadratic_size"], ex["annotations"]) == (4, 3, 5)

mpl.rcParams.update({"font.family": "cmr10", "mathtext.fontset": "cm", "axes.unicode_minus": False, "axes.formatter.use_mathtext": True,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
BOLD = "cmb10"
INK, INK2, INK3 = "#1F1F1D", "#4A4945", "#8A8983"
RULE = "#C9C8C3"
BLUE = "#2A78D6"                 # observed vectors and quadratic 2-CNF (Figure 1, Figure 2)
IN_BG, IN_EDGE = "#EAF2FC", "#9CC0EC"
ORANGE, ORANGE_BG = "#D9581F", "#FDEDE5"   # union: Figure 1 orange, darkened for text contrast
EXCL, EXCL_BG = "#B42318", "#FDECEA"

W, H = 6.29, 2.24
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_axis_off()


def box(x, y, w, h, fc="white", ec=RULE, lw=0.8, r=0.06, ls="-", z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec,
                                lw=lw, ls=ls, zorder=z))


def person(x, y, color, hollow=False):
    fc = "white" if hollow else color
    ax.add_patch(Circle((x, y + 0.05), 0.025, fc=fc, ec=color, lw=0.7, zorder=6))
    ax.add_patch(Wedge((x, y - 0.012), 0.044, 0, 180, fc=fc, ec=color, lw=0.7, zorder=6))


def t(x, y, s, size=8.0, color=INK, bold=False, **kw):
    kw.setdefault("va", "center")
    return ax.text(x, y, s, fontsize=size, color=color, family=BOLD if bold else "cmr10", zorder=10, **kw)


# Label-only illustration: source text is not distributed.
# panels
PY0, PH, PW = 0.06, 2.08, 2.98
PX = [0.04, W - 0.04 - PW]
COLX, CW, CHt = [0.93, 2.01], 0.92, 0.47
ROWY = [1.07, 0.46]                 # disapproval = 0, 1
NAMES = {"00": "No tracked label", "10": "Neutral", "01": "Disapproval"}


def panel(px, tag, title, mode):
    box(px, PY0, PW, PH, ec=RULE, lw=0.8, r=0.07)
    t(px + 0.12, PY0 + PH - 0.18, tag, size=9.4, color=BLUE if mode == "cnf" else INK2, bold=True)
    t(px + 0.40, PY0 + PH - 0.18, title, size=9.6, bold=True)
    for j in (0, 1):
        t(px + COLX[j] + CW / 2, PY0 + 1.67, f"neutral = {j}", size=7.6, color=INK2, ha="center")
    for i in (0, 1):
        t(px + 0.12, PY0 + ROWY[i] + CHt / 2, f"disapproval = {i}", size=7.4, color=INK2)
    cells = {}
    for i in (0, 1):
        for j in (0, 1):
            key = f"{j}{i}"
            x, y = px + COLX[j], PY0 + ROWY[i]
            cells[key] = (x, y)
            if key == "11":
                col, bg = (ORANGE, ORANGE_BG) if mode == "box" else (EXCL, EXCL_BG)
                box(x, y, CW, CHt, fc=bg, ec=col, lw=1.1, r=0.05, ls=(0, (3, 1.6)), z=2)
                t(x + 0.08, y + CHt - 0.13, "Both labels", size=7.6, color=col, bold=True)
                person(x + 0.12, y + 0.095, col, hollow=True)
                t(x + 0.22, y + 0.115, "0", size=7.4, color=col)
                t(x + CW - 0.07, y + 0.115, "forced in" if mode == "box" else "excluded", size=8.0, color=col,
                  bold=True, ha="right")
                if mode == "cnf":
                    cx, cy, r = x + CW - 0.13, y + CHt - 0.13, 0.055
                    for a, b in (((cx - r, cy - r), (cx + r, cy + r)), ((cx - r, cy + r), (cx + r, cy - r))):
                        ax.plot([a[0], b[0]], [a[1], b[1]], color=col, lw=1.6, solid_capstyle="round", zorder=7)
            else:
                box(x, y, CW, CHt, fc=IN_BG, ec=IN_EDGE, lw=0.8, r=0.05, z=2)
                t(x + 0.08, y + CHt - 0.13, NAMES[key], size=7.6, bold=True)
                for k in range(votes[key]):
                    person(x + 0.12 + k * 0.115, y + 0.095, BLUE)
    n = ex["interval_size"] if mode == "box" else ex["quadratic_size"]
    t(px + 0.12, PY0 + 0.2, f"{n}", size=21, color=INK2 if mode == "box" else BLUE, bold=True)
    t(px + 0.42, PY0 + 0.27, "label vectors", size=8.0, bold=True)
    t(px + 0.42, PY0 + 0.12, f"{math.log2(n):.2f} bits", size=7.6, color=INK2)
    return cells


cA = panel(PX[0], "(a)", "Interval projection", "box")
akw = dict(arrowstyle="-|>,head_length=4.0,head_width=2.4", color=ORANGE, lw=1.2, zorder=9,
           path_effects=[pe.withStroke(linewidth=3.0, foreground="white")])
xN, yN = cA["10"]
xD, yD = cA["01"]
xU, yU = cA["11"]
ax.add_patch(FancyArrowPatch((xN + CW / 2, yN + 0.02), (xN + CW / 2, yU + CHt + 0.004), **akw))
ax.add_patch(FancyArrowPatch((xD + CW - 0.03, yD + CHt / 2), (xU + 0.004, yD + CHt / 2), **akw))
t(PX[0] + PW - 0.12, PY0 + 0.2, "union of the two\nrater vectors", size=7.6, color=ORANGE, ha="right",
  linespacing=1.15)

panel(PX[1], "(b)", "Quadratic 2-CNF set", "cnf")
t(PX[1] + PW - 0.12, PY0 + 0.27, "certified clause", size=7.4, color=INK3, ha="right")
t(PX[1] + PW - 0.12, PY0 + 0.1, r"$\neg\mathrm{neutral}\,\vee\,\neg\mathrm{disapproval}$", size=10.5,
  color=BLUE, ha="right")
ax.add_patch(FancyArrowPatch((PX[0] + PW + 0.035, PY0 + PH / 2), (PX[1] - 0.035, PY0 + PH / 2),
                             arrowstyle="-|>,head_length=4.4,head_width=2.6", color=BLUE, lw=1.3, zorder=9))

fig.savefig(out, metadata={"Title": None, "Author": None, "Creator": None, "Producer": None, "CreationDate": None})
fig.savefig(out.with_suffix(".png"), dpi=300, metadata={"Software": None})
print("wrote", out)
