"""Generate the two Hasse-diagram panels of Figure 1 as TikZ code and check the worked example.

The example: two covered label vectors y1 = 1001 and y2 = 0110 over q = 4 labels.
(a) The smallest interval set containing both is the whole cube {0,1}^4 (16 vectors), which contains
    their union 1111 and intersection 0000.
(b) The 2-CNF formula (y1 v y2)(~y1 v ~y2)(~y1 v y4)(y1 v ~y4)(~y2 v y3)(y2 v ~y3) retains exactly the two.
"""
import argparse
import itertools
import sys
from pathlib import Path

Q = 4
V = ["".join(map(str, b)) for b in itertools.product((0, 1), repeat=Q)]
OBS = {"1001", "0110"}
CLAUSES = [((0, 1), (1, 1)), ((0, 0), (1, 0)), ((0, 0), (3, 1)), ((0, 1), (3, 0)), ((1, 0), (2, 1)), ((1, 1), (2, 0))]


def sat(v):
    return all(int(v[a]) == sa or int(v[b]) == sb for (a, sa), (b, sb) in CLAUSES)


def interval_hull(vs):
    lo = [min(int(v[j]) for v in vs) for j in range(Q)]
    hi = [max(int(v[j]) for v in vs) for j in range(Q)]
    return [v for v in V if all(lo[j] <= int(v[j]) <= hi[j] for j in range(Q))]


def check():
    hull = interval_hull(OBS)
    cnf = [v for v in V if sat(v)]
    assert len(hull) == 16 and "1111" in hull and "0000" in hull
    assert set(cnf) == OBS, cnf
    return len(hull), cnf


def coords():
    pos = {}
    xs, ys = 0.78, 0.66
    for w in range(Q + 1):
        lvl = [v for v in V if v.count("1") == w]
        lvl.sort(reverse=True)
        n = len(lvl)
        for i, v in enumerate(lvl):
            pos[v] = ((i - (n - 1) / 2) * xs, w * ys)
    return pos


def picture(mode):
    pos = coords()
    out = ["\\begin{tikzpicture}[font=\\scriptsize]"]
    for a in V:
        for b in V:
            if a < b and sum(x != y for x, y in zip(a, b)) == 1:
                lo, hi = (a, b) if a.count("1") < b.count("1") else (b, a)
                keep = mode == "a" or (lo in OBS and hi in OBS)
                col = "edgeA" if mode == "a" else "edgeB"
                out.append(f"\\draw[{col}] ({pos[lo][0]:.3f},{pos[lo][1]:.3f}) -- ({pos[hi][0]:.3f},{pos[hi][1]:.3f});")
    for v in V:
        x, y = pos[v]
        if v in OBS:
            style = "obsnode"
        elif mode == "a":
            style = "chimnode" if v in ("1111", "0000") else "innode"
        else:
            style = "outnode"
        out.append(f"\\node[{style}] at ({x:.3f},{y:.3f}) {{{v}}};")
    out.append("\\end{tikzpicture}")
    return "\n".join(out)


if __name__ == "__main__":
    n_hull, cnf = check()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    d = parser.parse_args().output
    d.mkdir(parents=True, exist_ok=True)
    (d / "fig1_hasse_a.tex").write_text(picture("a") + "\n")
    (d / "fig1_hasse_b.tex").write_text(picture("b") + "\n")
    print(f"interval hull: {n_hull} vectors; 2-CNF set: {cnf}")
