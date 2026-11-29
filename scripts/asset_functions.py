"""Regenerate manuscript tables and quantitative figures from the archived result files.

Usage:
    python make_assets.py TEST_RESULTS DEV_RESULTS OUT_DIR [--pro PRO_SUITE --redocred-dir DIR --doc-splits FILE]

Inputs are read only. Outputs: OUT_DIR/tables/*.tex, OUT_DIR/figures/*.pdf, OUT_DIR/build/numbers.json.
Numerical results are computed from the archived confirmatory, development and additional results.
"""
import argparse
import importlib.util
import json
import math
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "pdf.fonttype": 42,
    "axes.unicode_minus": False, "axes.formatter.use_mathtext": True, "font.size": 8,
    "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.compression": 9,
})

PRIMARY = "cal+assess|test"
EPS = ["0.05", "0.10", "0.15", "0.20"]
NLP = ["GoE_q6", "GoE_q28", "ReD_q6", "ReD_q28"]
E6 = ["E6_emotions", "E6_scene", "E6_yeast", "E6_enron"]
TRACK_NAME = {"GoE_q6": "GoEmotions-6", "GoE_q28": "GoEmotions-28", "ReD_q6": "Re-DocRED-6", "ReD_q28": "Re-DocRED-28",
              "E6_emotions": "emotions", "E6_scene": "scene", "E6_yeast": "yeast", "E6_enron": "enron"}
ARM_NAME = {"RD_WR": "Quadratic 2-CNF", "2CNF_M0": "Additive 2-CNF", "BOX_M0": "Interval", "BOX_WR": "Interval projection",
            "RD_PERM": "Permuted-label 2-CNF", "CDIOC": "CDioC", "LP_RESTRICTED": "Observed support"}
MEM_ORDER = ["BOX_M0", "CDIOC", "BOX_WR", "2CNF_M0", "RD_PERM", "LP_RESTRICTED", "RD_WR"]
PRIMARY_COMPARATORS = ["BOX_M0", "2CNF_M0", "RD_PERM", "CDIOC"]
# Categorical palette in fixed slot order (validated: light mode, adjacent pairs; markers give secondary encoding).
COLOR = {"RD_WR": "#2a78d6", "2CNF_M0": "#eb6834", "BOX_M0": "#1baf7a", "RD_PERM": "#eda100", "CDIOC": "#e87ba4",
         "LP_RESTRICTED": "#008300", "BOX_WR": "#6250d6"}
MARKER = {"RD_WR": "o", "2CNF_M0": "s", "BOX_M0": "^", "RD_PERM": "D", "CDIOC": "v", "LP_RESTRICTED": "P", "BOX_WR": "X"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
NUM = {}


def rec(key, val):
    NUM[key] = val
    return val


def f(x, d):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "--"
    s = f"{x:,.{d}f}"
    if s.startswith("-") and float(s[1:].replace(",", "")) == 0:
        s = s[1:]
    return s.replace("-", "\\textminus ") if s.startswith("-") else s


def ci(c, d):
    return f"[{f(c[0], d)}, {f(c[1], d)}]"


def ratio_fmt(r):
    if r >= 100:
        return f"{r:,.0f}"
    if r >= 10:
        return f"{r:.1f}"
    return f"{r:.2f}"


def summ(t, track, arm, eps="0.10", block=PRIMARY, mode="mem"):
    return t["tracks"][track][block][f"eps_{eps}"]["summary"][f"{arm}|{mode}"]


def contrast(t, track, a, b="RD_WR", eps="0.10", block=PRIMARY, mode="mem"):
    return t["tracks"][track][block][f"eps_{eps}"]["contrasts"][f"{a}|{mode} - {b}|{mode}"]


def write(out, name, text):
    p = out / "tables" / name
    p.write_text(text.strip() + "\n")


# ------------------------------------------------------------------------------------------------
# Data counts for the internal Re-DocRED splits (recomputed from the pinned training file).
# ------------------------------------------------------------------------------------------------

def redocred_internal_counts(pro_path, red_dir, splits_path, rels):
    spec = importlib.util.spec_from_file_location("pro", pro_path)
    pro = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pro)
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "cache" / "raw"
        raw.mkdir(parents=True)
        for fn in ("train_revised.json", "dev_revised.json"):
            shutil.copyfile(Path(red_dir) / fn, raw / fn)
        docs = pro.load_and_firewall_redocred(tmp)
    splits = json.loads(Path(splits_path).read_text())["splits"]
    out = {}
    for track, rl in rels.items():
        r2s = {r: k for k, r in enumerate(rl)}
        K = len(rl)
        res = {}
        for s, idx in splits.items():
            nd = npair = 0
            for i in idx:
                pl = defaultdict(lambda: np.zeros(2 * K))
                for lab in docs[i]["labels"]:
                    if lab["r"] not in r2s or int(lab["h"]) == int(lab["t"]):
                        continue
                    h, tt = int(lab["h"]), int(lab["t"])
                    pl[(min(h, tt), max(h, tt))][r2s[lab["r"]] + (0 if h < tt else K)] = 1
                ys = [v for v in pl.values() if v.sum() > 0]
                if len(ys) >= 2:
                    nd += 1
                    npair += len(ys)
            res[s] = (nd, npair)
        out[track] = res
    return out


# ------------------------------------------------------------------------------------------------
# Tables
# ------------------------------------------------------------------------------------------------

def table_data(t, out, red_counts, goe_sizes):
    e6 = t["data"]["e6"]
    rows = []
    for tr in NLP:
        s = summ(t, tr, "RD_WR")
        if tr.startswith("GoE"):
            dom = "GoEmotions" if tr == "GoE_q6" else ""
            lab = "6 most frequent labels" if tr == "GoE_q6" else "all 28 labels"
            unit = "comment"
            calp, fit = f"{goe_sizes['cal'] + goe_sizes['assess']:,}", f"{goe_sizes['fit']:,} / {goe_sizes['tune']:,}"
        else:
            dom = "Re-DocRED" if tr == "ReD_q6" else ""
            lab = "3 relations, 2 directions" if tr == "ReD_q6" else "14 relations, 2 directions"
            unit = "document"
            c = red_counts[tr]
            calp = f"{c['cal'][0] + c['assess'][0]:,} ({c['cal'][1] + c['assess'][1]:,})"
            fit = f"{c['fit'][0]:,} / {c['tune'][0]:,}"
            rec(f"data.{tr}.cal_docs", c["cal"][0]); rec(f"data.{tr}.assess_docs", c["assess"][0])
            rec(f"data.{tr}.fit_docs", c["fit"][0]); rec(f"data.{tr}.tune_docs", c["tune"][0])
        q = 6 if tr.endswith("q6") else 28
        rows.append(f"{dom} & {lab} & {q} & {unit} & {s['n_clusters']:,} & {s['n_regions']:,} & {s['n_units']:,} & {calp} & {fit} \\\\")
        rec(f"data.{tr}.test_clusters", s["n_clusters"]); rec(f"data.{tr}.test_regions", s["n_regions"]); rec(f"data.{tr}.test_units", s["n_units"])
    rows.append("\\addlinespace")
    for tr in E6:
        ds = tr.split("_")[1]
        m = e6[ds]
        sp = m["split_sizes"]
        rows.append(f"{ds} & $n={m['n']:,}$, $d={m['d']:,}$ & {m['q']} & instance & {sp['test']:,} & {sp['test']:,} & {sp['test']:,} & {sp['cal'] + sp['assess']:,} & {sp['fit']:,} / {sp['tune']:,} \\\\")
    body = "\n".join(rows)
    write(out, "tab_data.tex", rf"""
\begin{{table}}[t]
\centering
\caption{{Samples after the eligibility and overlap filters (Section~\ref{{sec:design}}). Each region receives one set. Comments may have multiple rater vectors, and documents may contain multiple regions. The calibration column combines the internal calibration and assessment splits. Parentheses give Re-DocRED pair counts. For the standard benchmarks $n$ is the number of instances and $d$ the feature dimension.}}
\label{{tab:data}}
\footnotesize
\setlength{{\tabcolsep}}{{3.2pt}}
\begin{{tabular}}{{@{{}}llrlrrrrr@{{}}}}
\toprule
Data & Labels & $q$ & Cluster & \multicolumn{{3}}{{c}}{{Test}} & Calibration & Fit / tune \\
\cmidrule(lr){{5-7}}
 & & & & clusters & regions & vectors & clusters & clusters \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


def table_primary(t, out):
    arms = MEM_ORDER
    lines = []
    best = {tr: min(summ(t, tr, a)["mean_log2_size"] for a in arms) for tr in NLP}
    for a in arms:
        cells = []
        for tr in NLP:
            s = summ(t, tr, a)
            cov, bits = s["coverage_cluster_weighted"], s["mean_log2_size"]
            rec(f"primary.{tr}.{a}.cov", cov); rec(f"primary.{tr}.{a}.bits", bits)
            rec(f"primary.{tr}.{a}.cov_ci", s["coverage_ci95"]); rec(f"primary.{tr}.{a}.bits_ci", s["log2_size_ci95"])
            b = f(bits, 2)
            if abs(bits - best[tr]) < 1e-12:
                b = f"\\textbf{{{b}}}"
            cells += [f(cov, 3), b]
        name = ARM_NAME[a] + (" (proposed)" if a == "RD_WR" else "")
        lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
        if a == "BOX_WR":
            lines.append("\\addlinespace")
    body = "\n".join(lines)
    write(out, "tab_primary.tex", rf"""
\begin{{table}}[t]
\centering
\caption{{Achieved coverage and mean log size on the official test sets at 90\% nominal coverage. The common calibration pool sets a threshold for each method's own membership score. Both metrics give clusters equal weight. Bold marks the minimum size among the seven methods. Supplementary Table~S1 gives 95\% cluster-bootstrap intervals.}}
\label{{tab:primary}}
\small
\setlength{{\tabcolsep}}{{4.2pt}}
\begin{{tabular}}{{@{{}}lrrrrrrrr@{{}}}}
\toprule
 & \multicolumn{{2}}{{c}}{{GoEmotions-6}} & \multicolumn{{2}}{{c}}{{GoEmotions-28}} & \multicolumn{{2}}{{c}}{{Re-DocRED-6}} & \multicolumn{{2}}{{c}}{{Re-DocRED-28}} \\
\cmidrule(lr){{2-3}}\cmidrule(lr){{4-5}}\cmidrule(lr){{6-7}}\cmidrule(lr){{8-9}}
Set & Cov. & Bits & Cov. & Bits & Cov. & Bits & Cov. & Bits \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


def table_contrasts(t, out):
    holm = t["primary_family_holm"]["holm_adjusted"]
    lines = []
    for tr in NLP:
        first = True
        for a in PRIMARY_COMPARATORS:
            c = contrast(t, tr, a)
            hp = holm[f"{tr}: {a}|mem - RD_WR|mem"]
            for k, v in (("mean", c["mean"]), ("ci", c["ci95"]), ("ratio", c["geometric_mean_size_ratio"]),
                         ("dcov", c["coverage_difference"]), ("holm", hp), ("p", c["p_boot"])):
                rec(f"contrast.{tr}.{a}.{k}", v)
            hp_s = f"{hp:.4f}"
            digits = 4 if abs(c["mean"]) < 0.01 else 3
            ratio = c["geometric_mean_size_ratio"]
            ratio_text = f"{ratio:.4f}" if abs(ratio - 1) < 0.01 else ratio_fmt(ratio)
            lines.append(f"{TRACK_NAME[tr] if first else ''} & {ARM_NAME[a]} & {f(c['mean'], digits)} & {ci(c['ci95'], digits)} & {ratio_text} & {f(100 * c['coverage_difference'], 1)} & {hp_s} \\\\")
            first = False
        if tr != NLP[-1]:
            lines.append("\\addlinespace")
    body = "\n".join(lines)
    write(out, "tab_contrasts.tex", rf"""
\begin{{table}}[t]
\centering
\caption{{Prespecified paired size and coverage contrasts at the 90\% target. $\Delta$ is comparator minus quadratic mean log size, and $\Delta$cov is comparator minus quadratic coverage in percentage points. Positive $\Delta$ denotes a smaller quadratic set. Size ratios are $2^\Delta$ (Section~\ref{{sec:metrics}}). Intervals use 10,000 paired cluster-bootstrap resamples. Two-sided $p$-values are Holm-adjusted across the 16 contrasts.}}
\label{{tab:contrasts}}
\small
\setlength{{\tabcolsep}}{{5.1pt}}
\begin{{tabular}}{{@{{}}llrlrrr@{{}}}}
\toprule
Track & Comparator & $\Delta$ (bits) & 95\% interval & Size ratio & $\Delta$cov (pp) & Holm $p$ \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


def table_secondary(t, out):
    lines = []
    for tr in NLP:
        m = contrast(t, tr, "BOX_M0", "2CNF_M0")
        s = contrast(t, tr, "BOX_M0", "2CNF_M0", mode="score")
        bw = contrast(t, tr, "BOX_WR")
        lp = contrast(t, tr, "LP_RESTRICTED")
        sc = summ(t, tr, "BOX_M0", mode="score")
        for k, c in (("box_vs_add_mem", m), ("box_vs_add_score", s), ("boxwr", bw), ("lp", lp)):
            rec(f"secondary.{tr}.{k}.mean", c["mean"]); rec(f"secondary.{tr}.{k}.ci", c["ci95"])
            rec(f"secondary.{tr}.{k}.dcov", c["coverage_difference"])
        rec(f"secondary.{tr}.box_score.cov", sc["coverage_cluster_weighted"]); rec(f"secondary.{tr}.box_score.bits", sc["mean_log2_size"])
        dl = 4 if abs(lp["mean"]) < 0.01 else (3 if abs(lp["mean"]) < 0.1 else 2)
        lines.append(f"{TRACK_NAME[tr]} & {f(m['mean'], 2)} {ci(m['ci95'], 2)} & {f(s['mean'], 2)} & {f(sc['coverage_cluster_weighted'], 3)} & {f(bw['mean'], 2)} {ci(bw['ci95'], 2)} & {f(lp['mean'], dl)} {ci(lp['ci95'], dl)} \\\\")
    body = "\n".join(lines)
    write(out, "tab_secondary.tex", rf"""
\begin{{table}}[t]
\centering
\caption{{Effects of calibration and representation on test-set log size at $\varepsilon=0.10$. For interval minus additive 2-CNF, direct calibration uses each set's own membership score and shared-score calibration uses the additive score for both. Coverage refers to the score-calibrated interval. The last two columns subtract quadratic 2-CNF size from each comparator after membership calibration. Brackets give paired 95\% cluster-bootstrap intervals.}}
\label{{tab:secondary}}
\small
\setlength{{\tabcolsep}}{{2.2pt}}
\begin{{tabular}}{{@{{}}lllrll@{{}}}}
\toprule
 & \multicolumn{{3}}{{c}}{{Interval $-$ additive 2-CNF}} & Interval projection & Observed support \\
\cmidrule(lr){{2-4}}
Track & Membership calibration & Score calib. & Cov. & $-$ quadratic & $-$ quadratic \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


def table_chimera(t, out):
    arms = ["2CNF_M0", "RD_PERM", "LP_RESTRICTED", "RD_WR"]
    lines = []
    for tr in NLP:
        den = int(summ(t, tr, "RD_WR")["chimera_common_denominator"]["denominator"])
        rec(f"chimera.{tr}.denominator", den)
        cells = []
        for a in arms:
            cc = summ(t, tr, a)["chimera_common_denominator"]
            cd = summ(t, tr, a)["chimera_conditional"]
            rec(f"chimera.{tr}.{a}.common", cc["rate"]); rec(f"chimera.{tr}.{a}.common_ci", cc["ci95"])
            rec(f"chimera.{tr}.{a}.cond", cd["rate"]); rec(f"chimera.{tr}.{a}.cond_n", [cd["numerator"], cd["denominator"]])
            cells.append(f"{f(100 * cc['rate'], 1)} {ci([100 * cc['ci95'][0], 100 * cc['ci95'][1]], 1)}")
        lines.append(f"{TRACK_NAME[tr]} & {den:,} & " + " & ".join(cells) + " \\\\")
    body = "\n".join(lines)
    write(out, "tab_chimera.tex", rf"""
\begin{{table}}[t]
\centering
\caption{{Rejection of eligible chimeric unions at $\varepsilon=0.10$ with 95\% cluster-bootstrap intervals. The common denominator contains candidates whose two constituents are admitted by all six methods apart from observed support (Section~\ref{{sec:metrics}}). It applies to all seven methods. The marginal interval, interval projection and CDioC have zero rejection by union closure.}}
\label{{tab:chimera}}
\small
\setlength{{\tabcolsep}}{{3.5pt}}
\begin{{tabular}}{{@{{}}lrllll@{{}}}}
\toprule
Track & Candidates & Additive & Permuted-label & Observed support & Quadratic \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


def table_e6(t, out):
    arms = ["BOX_M0", "CDIOC", "2CNF_M0", "RD_PERM", "LP_RESTRICTED", "RD_WR"]
    lines = []
    for tr in E6:
        best = min(summ(t, tr, a)["mean_log2_size"] for a in arms)
        cells = []
        for a in arms:
            s = summ(t, tr, a)
            rec(f"e6.{tr}.{a}.cov", s["coverage_cluster_weighted"]); rec(f"e6.{tr}.{a}.bits", s["mean_log2_size"])
            b = f(s["mean_log2_size"], 2)
            if abs(s["mean_log2_size"] - best) < 1e-12:
                b = f"\\textbf{{{b}}}"
            cells.append(f"{f(s['coverage_cluster_weighted'], 3)} & {b}")
        q = t["data"]["e6"][tr.split("_")[1]]["q"]
        lines.append(f"{TRACK_NAME[tr]} ({q}) & " + " & ".join(cells) + " \\\\")
    body1 = "\n".join(lines)
    lines = []
    for tr in E6:
        cells = []
        for a in PRIMARY_COMPARATORS:
            c = contrast(t, tr, a)
            rec(f"e6c.{tr}.{a}.mean", c["mean"]); rec(f"e6c.{tr}.{a}.ci", c["ci95"]); rec(f"e6c.{tr}.{a}.ratio", c["geometric_mean_size_ratio"])
            cells.append(f"{f(c['mean'], 2)} {ci(c['ci95'], 2)}")
        nc = [summ(t, tr, a)["never_cooccurring_pairs"] for a in ("RD_WR", "2CNF_M0", "RD_PERM")]
        for a, x in zip(("RD_WR", "2CNF_M0", "RD_PERM"), nc):
            rec(f"e6nc.{tr}.{a}.rate", x["rate"]); rec(f"e6nc.{tr}.{a}.n", [x["certified"], x["eligible"]])
        lp = contrast(t, tr, "LP_RESTRICTED")
        rec(f"e6c.{tr}.LP_RESTRICTED.mean", lp["mean"]); rec(f"e6c.{tr}.LP_RESTRICTED.ci", lp["ci95"])
        lines.append(f"{TRACK_NAME[tr]} & " + " & ".join(cells) + f" & {f(100 * nc[0]['rate'], 1)} & {f(100 * nc[1]['rate'], 1)} & {f(100 * nc[2]['rate'], 1)} \\\\")
    body2 = "\n".join(lines)
    write(out, "tab_e6.tex", rf"""
\begin{{table}}[t]
\centering
\caption{{Achieved coverage, mean log size and joint-label exclusions on the four standard benchmarks at a common 90\% target. Bold marks the smallest size among the reported methods. The lower panel subtracts quadratic mean log size from comparator size and gives paired 95\% bootstrap intervals over instances. An input--pair combination is eligible when the two labels never co-occurred in fit and tune data and the set admits each individually. Exclusion rates use each method's eligibility denominator.}}
\label{{tab:e6}}
\small
\setlength{{\tabcolsep}}{{2.6pt}}
\begin{{tabular}}{{@{{}}lrrrrrrrrrrrr@{{}}}}
\toprule
 & \multicolumn{{2}}{{c}}{{Interval}} & \multicolumn{{2}}{{c}}{{CDioC}} & \multicolumn{{2}}{{c}}{{Additive}} & \multicolumn{{2}}{{c}}{{Permuted}} & \multicolumn{{2}}{{c}}{{Obs.\ support}} & \multicolumn{{2}}{{c}}{{Quadratic}} \\
\cmidrule(lr){{2-3}}\cmidrule(lr){{4-5}}\cmidrule(lr){{6-7}}\cmidrule(lr){{8-9}}\cmidrule(lr){{10-11}}\cmidrule(lr){{12-13}}
Data ($q$) & Cov. & Bits & Cov. & Bits & Cov. & Bits & Cov. & Bits & Cov. & Bits & Cov. & Bits \\
\midrule
{body1}
\bottomrule
\end{{tabular}}

\vspace{{6pt}}
\footnotesize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{@{{}}lllllrrr@{{}}}}
\toprule
 & \multicolumn{{4}}{{c}}{{Comparator $-$ quadratic 2-CNF (bits)}} & \multicolumn{{3}}{{c}}{{Exclusions certified (\%)}} \\
\cmidrule(lr){{2-5}}\cmidrule(lr){{6-8}}
Data & Interval & Additive 2-CNF & Permuted-label & CDioC & Quadr. & Addit. & Perm. \\
\midrule
{body2}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


def table_dev(d, out):
    tr_all = NLP + E6
    lines = []
    for tr in tr_all:
        T = d["tracks"][tr]
        e3 = T.get("E3", {}).get("eps_0.10")
        q = 6 if tr in ("GoE_q6", "ReD_q6", "E6_emotions", "E6_scene") else (14 if tr == "E6_yeast" else (53 if tr == "E6_enron" else 28))
        if e3 is None:
            e3s = "-- & -- & --"
        elif "rd_vs_exact_superlevel_mean_bits" in e3:
            g, z = e3["rd_vs_exact_superlevel_mean_bits"], e3["share_regions_zero_gap"]
            o = e3["oracle_exact_joint_cp"]["mean_log2_size"]
            rd = e3["rd_mem_mean_log2_size_enumerated"]
            rec(f"e3.{tr}.gap", g); rec(f"e3.{tr}.zero", z); rec(f"e3.{tr}.oracle_bits", o); rec(f"e3.{tr}.rd_bits", rd)
            rec(f"e3.{tr}.oracle_cov", e3["oracle_exact_joint_cp"]["coverage_cluster_weighted"])
            e3s = f"{f(g, 3)} ({f(100 * z, 1)}\\%) & {f(rd, 2)} / {f(o, 2)} & --"
        else:
            z, m, gp = e3["share_zero_slack"], e3["missed_clause_share_of_admitted_pairs"], e3["log2_size_gap_bound_minus_exactpair_mean"]
            rec(f"e3.{tr}.zero_slack", z); rec(f"e3.{tr}.missed", m); rec(f"e3.{tr}.size_gap", gp)
            e3s = f"-- & -- & {f(100 * m, 2)}\\% ({f(100 * z, 1)}\\%)"
        e9 = T.get("E9")
        e9s = f"{f(100 * e9['share_lp_tighter'], 2)}\\%" if e9 else "--"
        if e9:
            rec(f"e9.{tr}.lp_tighter", e9["share_lp_tighter"]); rec(f"e9.{tr}.rd_tighter", e9["share_clamped_bound_tighter_than_lp"])
            rec(f"e9.{tr}.clamps", e9["clamps"])
        c = T["E5"]["paired_contrasts_vs_anchored_selected"]["joint_unary_same_pwd_gamma|mem - anchored_selected|mem"]
        rec(f"e5.{tr}.joint", c["mean"]); rec(f"e5.{tr}.joint_ci", c["ci95"])
        base = T["per_eps"]["eps_0.10"]["summary"]["RD_WR|mem"]["mean_log2_size"]
        sd = [T["sensitivity"][s]["summary"]["RD_WR|mem"]["mean_log2_size"] for s in ("seed_23", "seed_37")]
        dev = max(abs(x - base) for x in sd)
        rec(f"seed.{tr}.maxdev", dev)
        order_ok = all(T["sensitivity"][s]["summary"]["RD_WR|mem"]["mean_log2_size"] < min(T["sensitivity"][s]["summary"][a]["mean_log2_size"] for a in ("2CNF_M0|mem", "RD_PERM|mem")) for s in ("seed_23", "seed_37"))
        order_ok &= base < min(T["per_eps"]["eps_0.10"]["summary"][a]["mean_log2_size"] for a in ("2CNF_M0|mem", "RD_PERM|mem"))
        rec(f"seed.{tr}.order_ok", bool(order_ok))
        e8 = T["E8_runtime"]["RD_WR|mem@0.10"]["seconds_struct_per_region"]
        rec(f"e8.{tr}.struct_ms", 1000 * e8)
        lines.append(f"{TRACK_NAME[tr]} & {q} & {e3s} & {e9s} & {f(c['mean'], 2)} {ci(c['ci95'], 2)} & {f(dev, 3)} \\\\")
        if tr == NLP[-1]:
            lines.append("\\addlinespace")
    body = "\n".join(lines)
    write(out, "tab_dev.tex", rf"""
\begin{{table}}[t]
\centering
\caption{{Assessment-set diagnostics at $\varepsilon=0.10$. The fixed-cutoff gap compares the formula and exact superlevel set in bits, with the zero-gap rate in parentheses. Exact joint sets calibrate distance from the true score maximum. At $q=28$, the table gives the share of bound-admitted pairs that exact clamping excludes and the share of all clamps at zero slack (50 inputs per track). LP gives the rate of strictly tighter linear-programming bounds. Joint minus anchored is the paired size difference with a 95\% interval. Seeds gives the largest absolute change in mean size under seeds 23 and 37.}}
\label{{tab:dev}}
\footnotesize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{@{{}}lrlllrlr@{{}}}}
\toprule
 & & Gap & Sizes: 2-CNF & Missed clauses & LP & & \\
Track & $q$ & (zero gap) & / exact joint & (zero slack) & tighter & Joint $-$ anchored & Seeds \\
\midrule
{{body}}
\bottomrule
\end{{tabular}}
\end{{table}}
""".replace("{body}", body))


# ------------------------------------------------------------------------------------------------
# Supplementary tables
# ------------------------------------------------------------------------------------------------

def supp_full(t, out, block, name, label, caption, tracks):
    lines = []
    for tr in tracks:
        if block not in t["tracks"][tr]:
            continue
        lines.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{TRACK_NAME[tr]}}}}} \\\\")
        for mode in ("mem", "score"):
            arms = MEM_ORDER if mode == "mem" else ["BOX_M0", "BOX_WR", "2CNF_M0", "RD_PERM", "RD_WR"]
            for a in arms:
                cells = []
                for e in EPS:
                    s = summ(t, tr, a, e, block, mode)
                    cells.append(f"{f(s['coverage_cluster_weighted'], 3)} / {f(s['mean_log2_size'], 2)}")
                s10 = summ(t, tr, a, "0.10", block, mode)
                lab = ARM_NAME[a] + (" (score)" if mode == "score" else "")
                lines.append(f"{lab} & " + " & ".join(cells) + f" & {ci(s10['coverage_ci95'], 3)} & {ci(s10['log2_size_ci95'], 2)} \\\\")
        lines.append("\\addlinespace")
    body = "\n".join(lines[:-1])
    write(out, name, rf"""
\begin{{longtable}}{{@{{}}lllllll@{{}}}}
\caption{{{caption}}}\label{{{label}}}\\
\toprule
 & & & & & \multicolumn{{2}}{{c}}{{95\% intervals, $\varepsilon=0.10$}} \\
Set & $\varepsilon=0.05$ & $0.10$ & $0.15$ & $0.20$ & Coverage & Bits \\
\midrule
\endfirsthead
\toprule
Set & $\varepsilon=0.05$ & $0.10$ & $0.15$ & $0.20$ & Coverage & Bits \\
\midrule
\endhead
\bottomrule
\endfoot
{body}
\end{{longtable}}
""")


def supp_contrasts_blocks(t, out):
    lines = []
    for tr in NLP:
        for a in PRIMARY_COMPARATORS:
            cells = []
            for blk in (PRIMARY, "cal|test", "cal+assess|test_all", "cal|test_all"):
                if blk not in t["tracks"][tr]:
                    cells.append("--")
                    continue
                c = contrast(t, tr, a, block=blk)
                rec(f"sens.{blk}.{tr}.{a}.mean", c["mean"]); rec(f"sens.{blk}.{tr}.{a}.ci", c["ci95"])
                dd = 3 if abs(c["mean"]) < 1 else 2
                cells.append(f"{f(c['mean'], dd)} {ci(c['ci95'], dd)}")
            lines.append(f"{TRACK_NAME[tr] if a == 'BOX_M0' else ''} & {ARM_NAME[a]} & " + " & ".join(cells) + " \\\\")
        lines.append("\\addlinespace")
    body = "\n".join(lines[:-1])
    write(out, "supp_sensitivity.tex", rf"""
\begin{{table}}[ht]
\centering
\caption{{Primary contrasts (comparator $-$ quadratic 2-CNF, bits, 95\% intervals; $\varepsilon=0.10$) under the pre-specified sensitivity analyses. Primary: calibration on the internal calibration and assessment splits, overlapping GoEmotions test comments excluded. Cal.\ only: calibration on the internal calibration split. Retained: the 242 GoEmotions test comments that share text or a thread with the internal pool are kept. Resamples: 10{{,}}000 for the primary block, 2{{,}}000 otherwise.}}
\label{{tab:s-sens}}
\scriptsize
\setlength{{\tabcolsep}}{{1.8pt}}
\begin{{tabular}}{{@{{}}llllll@{{}}}}
\toprule
Track & Comparator & Primary & Cal.\ only & Retained & Retained, cal.\ only \\
\midrule
{{body}}
\bottomrule
\end{{tabular}}
\end{{table}}
""".replace("{body}", body))


def supp_e4(d, out):
    lines = []
    for tr in NLP + E6:
        E4 = d["tracks"][tr]["E4"]
        cells = []
        for a in ("BOX_M0|mem", "CDIOC|mem", "2CNF_M0|mem", "RD_PERM|mem", "RD_WR|mem"):
            x = E4[a]["eps_0.10"]
            rec(f"e4.{tr}.{a}.mean", x["mean"]); rec(f"e4.{tr}.{a}.p05", x["p05"]); rec(f"e4.{tr}.{a}.p95", x["p95"])
            cells.append(f"{f(x['mean'], 3)} [{f(x['p05'], 3)}, {f(x['p95'], 3)}]")
        lines.append(f"{TRACK_NAME[tr]} & " + " & ".join(cells) + " \\\\")
    worst = min(min(d["tracks"][tr]["E4"][a][f"eps_{e}"]["mean"] - (1 - float(e)) for a in d["tracks"][tr]["E4"] for e in EPS) for tr in NLP + E6)
    rec("e4.worst_mean_minus_nominal", worst)
    body = "\n".join(lines)
    write(out, "supp_e4.tex", rf"""
\begin{{table}}[ht]
\centering
\caption{{Coverage over 1{{,}}000 random group-level re-partitions of the internal calibration pool into calibration and test parts of the original sizes, with the models fixed ($\varepsilon=0.10$; mean and 5th--95th percentiles; development data). Over all arms, modes and $\varepsilon$, the lowest mean coverage is {f(worst, 4)} relative to nominal.}}
\label{{tab:s-e4}}
\scriptsize
\setlength{{\tabcolsep}}{{2.5pt}}
\begin{{tabular}}{{@{{}}llllll@{{}}}}
\toprule
Track & Interval & CDioC & Additive 2-CNF & Permuted-label & Quadratic 2-CNF \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


def supp_selected(d, out):
    lines = []
    for tr in NLP + E6:
        sel = d["tracks"][tr]["selected"]
        w, p = sel["WR"], sel["PERM"]
        cap = lambda c: "$\\infty$ (99)" if c >= 99 else f"{c:g}"
        rec(f"sel.{tr}.WR", [w["pwd"], w["cap"]]); rec(f"sel.{tr}.PERM", [p["pwd"], p["cap"]])
        lines.append(f"{TRACK_NAME[tr]} & {w['pwd']:g} & {cap(w['cap'])} & {p['pwd']:g} & {cap(p['cap'])} \\\\")
    body = "\n".join(lines)
    write(out, "supp_selected.tex", rf"""
\begin{{table}}[ht]
\centering
\caption{{Configurations selected by the tune-split rule (pairwise weight decay $\lambda$ and positive-coupling cap $\gamma_+$), applied separately to the true-label and permuted-label models. A cap of 99 never binds and acts as no cap.}}
\label{{tab:s-selected}}
\small
\begin{{tabular}}{{@{{}}lrrrr@{{}}}}
\toprule
 & \multicolumn{{2}}{{c}}{{Quadratic 2-CNF}} & \multicolumn{{2}}{{c}}{{Permuted-label 2-CNF}} \\
\cmidrule(lr){{2-3}}\cmidrule(lr){{4-5}}
Track & $\lambda$ & $\gamma_+$ & $\lambda$ & $\gamma_+$ \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


def supp_e5(d, out):
    keys = [("joint_unary_same_pwd_gamma", "Joint unary"), ("perm_matched_to_WR_hyperparameters", "Permuted$^{a}$"),
            ("anchored_gamma=0.0", "$\\gamma_+=0$"), ("anchored_gamma=0.05", "$\\gamma_+=0.05$"), ("anchored_gamma=0.15", "$\\gamma_+=0.15$"),
            ("anchored_gamma=0.5", "$\\gamma_+=0.5$"), ("anchored_gamma=99.0", "$\\gamma_+=\\infty$")]
    lines = []
    for tr in NLP + E6:
        P = d["tracks"][tr]["E5"]["paired_contrasts_vs_anchored_selected"]
        cells = []
        for k, _ in keys:
            c = P.get(f"{k}|mem - anchored_selected|mem")
            cells.append("sel." if c is None else f"{f(c['mean'], 2)}")
            if c is not None:
                rec(f"e5full.{tr}.{k}", [c["mean"]] + list(c["ci95"]))
        lines.append(f"{TRACK_NAME[tr]} & " + " & ".join(cells) + " \\\\")
    body = "\n".join(lines)
    write(out, "supp_e5.tex", rf"""
\begin{{table}}[ht]
\centering
\caption{{One-factor ablations on the internal assessment split ($\varepsilon=0.10$, membership calibration): change in mean $\log_2|\Gamma|$ (bits) of each variant relative to the selected anchored model (positive: the variant is larger). ``sel.'' marks the selected cap. $^{{a}}$Permuted-label model fitted with the configuration selected for the true-label model. Intervals are in the released results file.}}
\label{{tab:s-e5}}
\footnotesize
\setlength{{\tabcolsep}}{{2.4pt}}
\begin{{tabular}}{{@{{}}lrrrrrrr@{{}}}}
\toprule
Track & {" & ".join(n for _, n in keys)} \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


def supp_chimera_cond(t, out):
    arms = ["2CNF_M0", "RD_PERM", "LP_RESTRICTED", "RD_WR"]
    lines = []
    for tr in NLP:
        cells = []
        for a in arms:
            cd = summ(t, tr, a)["chimera_conditional"]
            cells.append(f"{f(100 * cd['rate'], 1)} ({int(cd['numerator']):,}/{int(cd['denominator']):,})")
        lines.append(f"{TRACK_NAME[tr]} & " + " & ".join(cells) + " \\\\")
    body = "\n".join(lines)
    write(out, "supp_chimera.tex", rf"""
\begin{{table}}[ht]
\centering
\caption{{Chimeric-union rejection with arm-specific denominators (official test sets, $\varepsilon=0.10$): among candidate pairs whose two vectors are both inside the named set, the percentage whose union the set excludes (rejected / candidates).}}
\label{{tab:s-chimera}}
\footnotesize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{@{{}}lllll@{{}}}}
\toprule
Track & Additive 2-CNF & Permuted-label 2-CNF & Observed support & Quadratic 2-CNF \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


# ------------------------------------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------------------------------------

def fig_ratio_strip(t, out):
    fig, ax = plt.subplots(figsize=(2.3, 1.7))
    comps = ["BOX_M0", "CDIOC", "2CNF_M0", "RD_PERM"]
    tracks = NLP
    tmark = {"GoE_q6": "o", "GoE_q28": "s", "ReD_q6": "^", "ReD_q28": "D"}
    for i, a in enumerate(comps):
        y = len(comps) - 1 - i
        for tr in tracks:
            r = contrast(t, tr, a)["geometric_mean_size_ratio"]
            fill = INK if tr.startswith("GoE") else "white"
            ax.plot(r, y, tmark[tr], ms=4.2, mfc=fill, mec=INK, mew=0.7, zorder=3)
        ax.axhline(y, color=GRID, lw=0.5, zorder=1)
    ax.axvline(1, color=INK2, lw=0.7, ls=(0, (2, 2)))
    ax.set_xscale("log")
    ax.set_xlim(0.85, 2500)
    ax.set_yticks(range(len(comps)))
    ax.set_yticklabels([ARM_NAME[a] if a != "RD_PERM" else "Permuted-label" for a in comps][::-1])
    ax.set_xlabel("Geometric-mean size ratio\n(comparator / quadratic 2-CNF)", fontsize=7)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    h = [Line2D([], [], ls="", marker=tmark[tr], mfc=INK if tr.startswith("GoE") else "white", mec=INK, mew=0.7, ms=4.2, label=TRACK_NAME[tr]) for tr in tracks]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.4, 1.47), ncol=2, frameon=False, handletextpad=0.1, columnspacing=0.6, fontsize=6.8)
    fig.savefig(out / "figures" / "fig1_ratios.pdf", bbox_inches="tight", pad_inches=0.02, metadata={"Creator": None, "Producer": None, "CreationDate": None})
    plt.close(fig)


def fig_frontier(t, out):
    settings = {
        "font.family": "DejaVu Serif",
        "font.size": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 8.0,
        "axes.titlesize": 9.1,
        "axes.linewidth": .6,
        "xtick.major.width": .55,
        "ytick.major.width": .55,
        "legend.fontsize": 7.1,
        "pdf.fonttype": 42,
    }
    with plt.rc_context(settings):
        fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.8))
        arms = ["BOX_M0", "CDIOC", "2CNF_M0", "RD_PERM", "LP_RESTRICTED", "RD_WR"]
        targets = (0.80, 0.85, 0.90, 0.95)
        for ax, tr in zip(axes.flat, NLP):
            for target in targets:
                ax.axvline(target, color="#72716c", linestyle=(0, (2.8, 2.4)), lw=.66, zorder=1)
            for a in arms:
                xs, ys, xe, ye = [], [], [], []
                for e in EPS:
                    s = summ(t, tr, a, e)
                    cov, bits = s["coverage_cluster_weighted"], s["mean_log2_size"]
                    ca, cb = s["coverage_ci95"]
                    ba, bb = s["log2_size_ci95"]
                    xs.append(cov)
                    ys.append(bits)
                    xe.append([cov - ca, cb - cov])
                    ye.append([bits - ba, bb - bits])
                quadratic = a == "RD_WR"
                ax.errorbar(xs, ys, xerr=np.array(xe).T, yerr=np.array(ye).T,
                            color=COLOR[a], marker=MARKER[a], label=ARM_NAME[a],
                            lw=1.45 if quadratic else .93, ms=4.3 if quadratic else 3.7,
                            mec="white", mew=.46, elinewidth=.6, capsize=0,
                            zorder=4 if quadratic else 3)
            ax.set_title(TRACK_NAME[tr], loc="left")
            ax.set_xlabel("Achieved coverage")
            ax.set_ylabel("Mean log size (bits)")
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, integer=True))
            ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.3g"))
            xlo, xhi = ax.get_xlim()
            ax.set_xticks([x for x in (0.75, *targets) if xlo < x < xhi])
            ylo, yhi = ax.get_ylim()
            ax.set_ylim(max(0, ylo), yhi)
            ax.grid(axis="y", color="#ddddda", lw=.50)
            ax.set_axisbelow(True)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.01),
                   frameon=False, handletextpad=.5, columnspacing=1.75)
        fig.tight_layout(rect=(0, 0, 1, .91), h_pad=1.1, w_pad=1.4)
        fig.savefig(out / "figures" / "fig2_frontier.pdf", bbox_inches="tight", pad_inches=.03,
                    metadata={"Creator": None, "Producer": None, "CreationDate": None})
        plt.close(fig)


def fig_coherence(t, out):
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.2), gridspec_kw={"width_ratios": [1, 1]})
    arms = ["2CNF_M0", "RD_PERM", "LP_RESTRICTED", "RD_WR"]
    off = {a: o for a, o in zip(arms, (-0.27, -0.09, 0.09, 0.27))}
    ax = axes[0]
    for i, tr in enumerate(NLP):
        for a in arms:
            cc = summ(t, tr, a)["chimera_common_denominator"]
            x = i + off[a]
            ax.bar(x, 100 * cc["rate"], width=0.16, color=COLOR[a], edgecolor="white", lw=0.4, label=ARM_NAME[a] if i == 0 else None)
            ax.plot([x, x], [100 * cc["ci95"][0], 100 * cc["ci95"][1]], color=INK, lw=0.6)
    ax.set_xticks(range(len(NLP)))
    ax.set_xticklabels(["\n".join(TRACK_NAME[x].rsplit("-", 1)) for x in NLP])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Chimeric unions rejected (%)")
    ax.set_title("(a) Official test sets", loc="left")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax = axes[1]
    arms2 = ["2CNF_M0", "RD_PERM", "RD_WR"]
    off2 = {"2CNF_M0": -0.2, "RD_PERM": 0.0, "RD_WR": 0.2}
    for i, tr in enumerate(E6):
        for a in arms2:
            nc = summ(t, tr, a)["never_cooccurring_pairs"]
            ax.bar(i + off2[a], 100 * nc["rate"], width=0.18, color=COLOR[a], edgecolor="white", lw=0.4)
    ax.set_xticks(range(len(E6)))
    ax.set_xticklabels([TRACK_NAME[x] for x in E6])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Exclusions certified (%)")
    ax.set_title("(b) Never co-occurring label pairs", loc="left")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.06), handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=2.0)
    fig.savefig(out / "figures" / "fig3_coherence.pdf", bbox_inches="tight", pad_inches=0.02, metadata={"Creator": None, "Producer": None, "CreationDate": None})
    plt.close(fig)


def fig_coverage(t, d, out):
    tracks = NLP + E6
    fig, axes = plt.subplots(1, 4, figsize=(6.3, 2.75), sharey=True)
    arms = ["BOX_M0", "CDIOC", "2CNF_M0", "RD_PERM", "LP_RESTRICTED", "BOX_WR"]
    for ax, e in zip(axes, EPS):
        nom = 1 - float(e)
        for i, tr in enumerate(tracks):
            y = len(tracks) - 1 - i
            E4 = d["tracks"][tr]["E4"]["RD_WR|mem"][f"eps_{e}"]
            ax.plot([100 * (E4["p05"] - nom), 100 * (E4["p95"] - nom)], [y, y], color="#c9d8ef", lw=5.5, solid_capstyle="butt", zorder=1)
            for a in arms:
                s = summ(t, tr, a, e)
                ax.plot(100 * (s["coverage_cluster_weighted"] - nom), y, "|", color=INK2, ms=6, mew=0.8, zorder=2)
            s = summ(t, tr, "RD_WR", e)
            ax.plot(100 * (s["coverage_cluster_weighted"] - nom), y, "o", color=COLOR["RD_WR"], ms=4.2, mec="white", mew=0.5, zorder=3)
        ax.axvline(0, color=INK, lw=0.7)
        ax.set_title(rf"$\varepsilon={e}$", loc="center")
        ax.set_xlim(-14.5, 12)
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.axhline(3.5, color=GRID, lw=0.6)
        ax.set_xlabel("Coverage $-$ nominal (pp)")
    axes[0].set_yticks(range(len(tracks)))
    axes[0].set_yticklabels([TRACK_NAME[x] for x in tracks][::-1])
    axes[0].tick_params(axis="y", length=0)
    h = [Line2D([], [], ls="", marker="o", color=COLOR["RD_WR"], mec="white", ms=4.5, label="Quadratic 2-CNF (test)"),
         Line2D([], [], ls="", marker="|", color=INK2, ms=7, mew=0.9, label="Other sets (test)"),
         Line2D([], [], color="#c9d8ef", lw=5.5, label="Re-partition band, quadratic 2-CNF")]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07), handletextpad=0.8, handlelength=2.2, columnspacing=2.0)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=0.6)
    fig.savefig(out / "figures" / "fig4_coverage.pdf", bbox_inches="tight", pad_inches=0.02, metadata={"Creator": None, "Producer": None, "CreationDate": None})
    plt.close(fig)


# ------------------------------------------------------------------------------------------------
# Derived quantities used in the text
# ------------------------------------------------------------------------------------------------

def derived(t, d):
    # Size-coverage dominance on the epsilon grid: comparator points dominated by some quadratic-set point.
    arms = ["BOX_M0", "CDIOC", "2CNF_M0", "RD_PERM", "LP_RESTRICTED", "BOX_WR"]
    for tr in NLP:
        rdp = [(summ(t, tr, "RD_WR", e)["coverage_cluster_weighted"], summ(t, tr, "RD_WR", e)["mean_log2_size"]) for e in EPS]
        undominated = []
        for a in arms:
            for e in EPS:
                s = summ(t, tr, a, e)
                c, b = s["coverage_cluster_weighted"], s["mean_log2_size"]
                if not any(rc >= c and rb <= b for rc, rb in rdp):
                    undominated.append(f"{a}@{e}")
        rec(f"frontier.{tr}.undominated", undominated)
    # coverage ranges across arms per track and epsilon (primary block, membership arms)
    allarms = MEM_ORDER
    for tr in NLP + E6:
        for e in EPS:
            covs = [summ(t, tr, a, e)["coverage_cluster_weighted"] for a in allarms]
            rec(f"covrange.{tr}.{e}", [min(covs), max(covs)])
        for blk in ("cal|test",):
            covs = [summ(t, tr, a, "0.10", blk)["coverage_cluster_weighted"] for a in allarms]
            rec(f"covrange_calonly.{tr}.0.10", [min(covs), max(covs)])
    # membership versus score calibration of the quadratic set
    for tr in NLP + E6:
        m = summ(t, tr, "RD_WR")["mean_log2_size"]
        s = summ(t, tr, "RD_WR", mode="score")["mean_log2_size"]
        rec(f"memscore.{tr}", [m, s, summ(t, tr, "RD_WR", mode="score")["coverage_cluster_weighted"]])
    # ranges of primary ratios
    for a in PRIMARY_COMPARATORS:
        r = [contrast(t, tr, a)["geometric_mean_size_ratio"] for tr in NLP]
        rec(f"ratio_range.{a}", [min(r), max(r)])
    rates = [summ(t, tr, "RD_WR")["chimera_common_denominator"]["rate"] for tr in NLP]
    rec("chimera_range.RD_WR", [min(rates), max(rates)])
    # empty sets and counting fallback
    for tr in NLP + E6:
        for a in MEM_ORDER:
            for e in EPS:
                s = summ(t, tr, a, e)
                if s["share_regions_empty"] > 0:
                    rec(f"empty.{tr}.{a}.{e}", s["share_regions_empty"])
                if s["share_regions_size_upper_bound"] > 0:
                    rec(f"fallback.{tr}.{a}.{e}", s["share_regions_size_upper_bound"])
    rec("holm.max", max(t["primary_family_holm"]["holm_adjusted"].values()))
    # annotated entity pairs per document: official test file versus the internal calibration pool
    rc = NUM.get("redocred_internal_counts")
    if rc:
        for tr in ("ReD_q6", "ReD_q28"):
            s = summ(t, tr, "RD_WR")
            c = rc[tr]
            rec(f"pairs_per_doc.{tr}.test", s["n_regions"] / s["n_clusters"])
            rec(f"pairs_per_doc.{tr}.calpool", (c["cal"][1] + c["assess"][1]) / (c["cal"][0] + c["assess"][0]))
    rec("plan_sha256", t["plan_sha256"]); rec("frozen_config_sha256", t["frozen_config_sha256"])
    rec("completed_utc", t["completed_utc"]); rec("environment", t["environment"])


def supp_provenance(t, out, extra):
    tt = lambda x: "\\texttt{" + x + "}"
    env = t["environment"]
    g, r = t["data"]["goemotions"], t["data"]["redocred"]
    rows = [("Analysis plan (SHA-256)", tt(t["plan_sha256"])),
            ("Frozen model configuration (SHA-256)", tt(t["frozen_config_sha256"])),
            ("Execution script (SHA-256)", tt(extra["script_sha256"])),
            ("Result validator (SHA-256)", tt(extra["validator_sha256"])),
            ("Confirmatory results file (SHA-256)", tt(extra["results_sha256"])),
            ("Confirmatory run completed (UTC)", t["completed_utc"][:19].replace("T", " ")),
            ("GoEmotions test file (SHA-256)", tt(g["test"]["test_tsv_sha256"])),
            ("GoEmotions embedding fingerprint", tt(g["embedding_fingerprint"])),
            ("GoEmotions test comments: official / excluded for overlap", f"{g['test']['official_test_ids']:,} / {g['test']['excluded_for_text_or_thread_overlap_with_internal_pool']:,}"),
            ("Re-DocRED test file (SHA-256)", tt(r["test"]["test_revised_sha256"])),
            ("Re-DocRED pinned commit", tt(r["test"]["commit"].split("/")[-3])),
            ("Re-DocRED test documents: total / duplicates removed / eligible", f"{r['test']['test_docs']} / {r['test']['removed_by_duplicate_firewall']} / {r['test']['eligible_docs']}")]
    for ds, m in t["data"]["e6"].items():
        rows.append((f"OpenML {ds} (data ID {m['openml_data_id']}, version {m['openml_version']}; SHA-256)", tt(m["data_sha256"])))
    rows.append(("Software", f"Python {env['python']}, NumPy {env['numpy']}, SciPy {env['scipy']}, scikit-learn {env['sklearn']}, PyTorch {env['torch']}, sentence-transformers {env['sentence_transformers']}"))
    rows.append(("Hardware (confirmatory run)", f"{env['cpu_count']} CPU cores, {env['cuda_device']} GPU (Re-DocRED sentence encoding only)"))
    body = "\n".join(f"{a} & {b} \\\\" for a, b in rows)
    write(out, "supp_provenance.tex", rf"""
\begin{{table}}[ht]
\centering
\caption{{Provenance of the confirmatory evaluation.}}
\label{{tab:s-provenance}}
\scriptsize
\begin{{tabular}}{{@{{}}p{{5.4cm}}p{{9.6cm}}@{{}}}}
\toprule
Item & Value \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


# ------------------------------------------------------------------------------------------------
# Analyses registered after the confirmatory run (addendum plan): tree-structured comparators,
# calibration under the test annotation protocol, computation on one machine.
# ------------------------------------------------------------------------------------------------

B2ARMS = ["PGM_IO|score", "PGM_IO|mem", "PGM_UNION|score"]
B2NAME = {"PGM_IO|score": "Published interval", "PGM_IO|mem": "Own-membership interval", "PGM_UNION|score": "Union ($m=2$)"}
QUAD = "RD_WR|mem"


def ratio_big(r):
    if r >= 1e5:
        e = int(math.floor(math.log10(r)))
        return f"${r / 10 ** e:.1f}\\times10^{{{e}}}$"
    return ratio_fmt(r)


def b2s(b2, tr, arm, eps="0.10"):
    return b2["E13"][tr]["eps"][f"eps_{eps}"]["summary"][arm]


def b2c(b2, tr, arm, eps="0.10"):
    return b2["E13"][tr]["eps"][f"eps_{eps}"]["contrasts"][f"{arm} - {QUAD}"]


def b2_register(b2, t):
    for tr in NLP + E6:
        rec(f"b2.repro.{tr}", [b2["reproduction"][tr]["exact"], b2["reproduction"][tr]["n_sets_checked"], b2["reproduction"][tr]["tau_max_abs_diff"]])
        for e in EPS:
            for a in [QUAD] + B2ARMS:
                s_ = b2s(b2, tr, a, e)
                v = [s_["coverage_cluster_weighted"], s_["mean_log2_size"], s_["coverage_ci95"], s_["log2_size_ci95"], s_["share_regions_empty"]]
                if a != QUAD:
                    c = b2c(b2, tr, a, e)
                    v += [c["mean"], c["ci95"], c["geometric_mean_size_ratio"], c["coverage_difference"]]
                rec(f"b2.tree.{tr}.{e}.{a}", v)
    rec("b2.tree.holm", b2["E13_holm"]["holm_adjusted"])
    for tr in ("ReD_q28", "ReD_q6"):
        r = b2["E12"][tr]
        rec(f"b2.e12.{tr}.rule", r["E12a_reading_rule"])
        rec(f"b2.e12.{tr}.density", r["density"])
        for a, dd in r["E12a"].items():
            for ek, v in dd.items():
                rec(f"b2.e12a.{tr}.{a}.{ek[4:]}", [v["matched"]["mean"], v["matched"]["p05"], v["matched"]["p95"], v["pool"]["mean"], v["pool"]["p05"], v["pool"]["p95"], v["pool_whole_dev_file"]])
        for k, v in r["E12b"]["coverage_all_eps"].items():
            arm, e = k.split("@")
            pool = t["tracks"][tr][PRIMARY][f"eps_{e}"]["summary"][arm]
            rec(f"b2.e12b.{tr}.{arm}.{e}", [v["coverage_cluster_weighted"], v["coverage_ci95"], v["threshold"], pool["coverage_cluster_weighted"], pool["coverage_ci95"],
                                           v["coverage_cluster_weighted"] - pool["coverage_cluster_weighted"]])
        for a, s_ in r["E12b"]["eps_0.10"]["summary"].items():
            rec(f"b2.e12b.size.{tr}.{a}", [s_["coverage_cluster_weighted"], s_["mean_log2_size"], t["tracks"][tr][PRIMARY]["eps_0.10"]["summary"][a]["mean_log2_size"],
                                           s_["mean_log2_size"] - t["tracks"][tr][PRIMARY]["eps_0.10"]["summary"][a]["mean_log2_size"]])
        for k, c in r["E12b"]["eps_0.10"]["contrasts"].items():
            rec(f"b2.e12b.contrast.{tr}.{k}", [c["mean"], c["ci95"], c["geometric_mean_size_ratio"], b2["E12b_holm"]["holm_adjusted"][f"{tr}: {k}"]])
    rec("b2.e12.data", b2["E12_data"])
    for tr, r in b2["E14"].items():
        rec(f"b2.e14.{tr}", r)
    rec("b2.tree.fit", {tr: [b2["E13"][tr]["fit"]["converged"], b2["E13"][tr]["fit"]["single_edge_fits"], b2["E13"][tr]["units_fit"]] for tr in NLP + E6})


def b2_derived(b2, t):
    allc = [(tr, e, a, b2c(b2, tr, a, e)) for tr in NLP + E6 for e in EPS for a in B2ARMS]
    rec("b2.d.n_contrasts", [len(allc), sum(c["ci95"][0] > 0 for *_, c in allc)])
    m = min(allc, key=lambda x: x[3]["mean"])
    rec("b2.d.smallest_diff", [m[0], m[1], m[2], m[3]["mean"], m[3]["ci95"]])
    rec("b2.d.largest_diff", max(c["mean"] for *_, c in allc))
    for grp, trs in (("lang", NLP), ("bench", E6)):
        rr = [b2c(b2, tr, a)["geometric_mean_size_ratio"] for tr in trs for a in B2ARMS]
        rec(f"b2.d.ratio_range_010.{grp}", [min(rr), max(rr)])
    for a in [QUAD] + B2ARMS:
        cv = [b2s(b2, tr, a)["coverage_cluster_weighted"] for tr in NLP + E6]
        rec(f"b2.d.cov_range_010.{a}", [min(cv), max(cv)])
        rec(f"b2.d.max_empty.{a}", max(b2s(b2, tr, a, e)["share_regions_empty"] for tr in NLP + E6 for e in EPS))
    red = [b2s(b2, tr, "PGM_IO|score", e)["mean_log2_size"] - b2s(b2, tr, "PGM_IO|mem", e)["mean_log2_size"] for tr in NLP + E6 for e in EPS]
    rec("b2.d.own_membership_reduction", [min(red), max(red), sum(x > 0 for x in red), len(red)])
    dom = above = between = 0
    for tr in NLP + E6:
        Q = [(b2s(b2, tr, QUAD, e)["coverage_cluster_weighted"], b2s(b2, tr, QUAD, e)["mean_log2_size"]) for e in EPS]
        qmax = max(c for c, _ in Q)
        for a in B2ARMS:
            for e in EPS:
                s_ = b2s(b2, tr, a, e)
                c, v = s_["coverage_cluster_weighted"], s_["mean_log2_size"]
                if any(qc >= c and qv <= v for qc, qv in Q):
                    dom += 1
                elif c > qmax:
                    above += 1
                else:
                    between += 1
    rec("b2.d.frontier", [dom, above, between])
    ch = {tr: b2s(b2, tr, "PGM_UNION|score")["chimera_joint_with_quadratic"] for tr in NLP}
    rec("b2.d.union_chimera_010", {tr: [v["comparator"]["rate"], v["quadratic"]["rate"], v["comparator"]["denominator"]] for tr, v in ch.items()})
    rec("b2.d.interval_chimera_max", max(b2s(b2, tr, a, e)["chimera_joint_with_quadratic"]["comparator"]["rate"] for tr in NLP for e in EPS for a in ("PGM_IO|score", "PGM_IO|mem")))
    nc = {}
    for tr in E6:
        nc[tr] = {a: [b2s(b2, tr, a)["never_cooccurring_pairs"]["certified"], b2s(b2, tr, a)["never_cooccurring_pairs"]["eligible"], b2s(b2, tr, a)["never_cooccurring_pairs"]["rate"]] for a in [QUAD] + B2ARMS}
    rec("b2.d.never_cooccurring_010", nc)
    larger = [tr for tr in NLP + E6 if b2s(b2, tr, "PGM_IO|mem")["mean_log2_size"] > summ(t, tr, "BOX_M0")["mean_log2_size"]]
    rec("b2.d.tree_vs_marginal_interval", [len(larger), sorted(set(NLP + E6) - set(larger)), b2s(b2, "GoE_q28", "PGM_IO|mem")["mean_log2_size"], summ(t, "GoE_q28", "BOX_M0")["mean_log2_size"]])
    add = {tr: [summ(t, tr, "2CNF_M0")["mean_log2_size"], b2s(b2, tr, "PGM_IO|mem")["mean_log2_size"]] for tr in NLP + E6}
    rec("b2.d.additive_vs_tree_interval", [sum(v[0] < v[1] for v in add.values()), add])
    big = max(b2c(b2, tr, a_)["geometric_mean_size_ratio"] for tr in E6 for a_ in B2ARMS)
    rec("b2.d.ratio_bench_max_mantissa", big / 10 ** math.floor(math.log10(big)))
    rec("b2.d.frontier_not_dominated", 96 - rec("b2.d.frontier_dominated", [x for x in [NUM["b2.d.frontier"][0]]][0]))
    rec("b2.design", {"reading_rule": [0.895, 0.90], "halvings": 1000, "ridge": 1e-4, "hidden_units": 16, "epochs": 500,
                      "cpu_ghz": 2.0, "max_inputs": 1000, "batch": 64, "sets_checked_per_dataset": 48})
    # calibration under the test annotation protocol
    for tr in ("ReD_q28", "ReD_q6"):
        r = b2["E12"][tr]
        reach = lambda c, nom: c[1] >= nom
        pool_n = dev_n = 0
        for a in MEM_ORDER:
            for e in EPS:
                nom = 1 - float(e)
                pool_n += reach(summ(t, tr, a, e)["coverage_ci95"], nom)
                dev_n += reach(r["E12b"]["coverage_all_eps"][f"{a}|mem@{e}"]["coverage_ci95"], nom)
        rec(f"b2.d.e12.{tr}.ci_reach_nominal", [pool_n, dev_n, len(MEM_ORDER) * len(EPS)])
        q_pool = [summ(t, tr, "RD_WR", e)["coverage_cluster_weighted"] for e in EPS]
        q_dev = [r["E12b"]["coverage_all_eps"][f"RD_WR|mem@{e}"]["coverage_cluster_weighted"] for e in EPS]
        rec(f"b2.d.e12.{tr}.quadratic_shift", [b - a_ for a_, b in zip(q_pool, q_dev)])
        rec(f"b2.d.e12.{tr}.quadratic_gap_dev", [1 - float(e) - v for e, v in zip(EPS, q_dev)])
        rec(f"b2.d.e12.{tr}.quadratic_gap_pool", [1 - float(e) - v for e, v in zip(EPS, q_pool)])
        rr = [c["geometric_mean_size_ratio"] for c in r["E12b"]["eps_0.10"]["contrasts"].values()]
        rec(f"b2.d.e12.{tr}.ratio_range", [min(rr), max(rr)])
    rr = [c["geometric_mean_size_ratio"] for tr in ("ReD_q28", "ReD_q6") for c in b2["E12"][tr]["E12b"]["eps_0.10"]["contrasts"].values()]
    rec("b2.d.e12.ratio_range_both", [min(rr), max(rr)])
    # computation
    E = b2["E14"]
    rec("b2.d.e14.bounds_by_q", {tr: [E[tr]["q"], E[tr]["per_input_ms"]["clamped_bounds"]] for tr in E})
    rec("b2.d.e14.closure_median_by_q", {tr: [E[tr]["q"], E[tr]["clause_extraction_and_closure"]["median_ms"]] for tr in E})
    rec("b2.d.e14.pgm_median_by_q", {tr: [E[tr]["q"], E[tr]["pgm_max_marginals"]["median_ms"]] for tr in E})
    rec("b2.d.e14.membership_range", [min(E[tr]["membership_test"]["median_ms"] for tr in E), max(E[tr]["membership_test"]["median_ms"] for tr in E)])
    rec("b2.d.e14.counting_max_median", max(E[tr]["exact_counting"]["median_ms"] for tr in E))
    rec("b2.d.e14.couplings_range", [min(E[tr]["per_input_ms"]["couplings"] for tr in E), max(E[tr]["per_input_ms"]["couplings"] for tr in E)])


def table_tree(b2, out):
    lines = []
    for tr in NLP + E6:
        q = b2s(b2, tr, QUAD)
        cells = [f(q["coverage_cluster_weighted"], 3), f(q["mean_log2_size"], 2)]
        for a in B2ARMS:
            s_, c = b2s(b2, tr, a), b2c(b2, tr, a)
            cells += [f(s_["coverage_cluster_weighted"], 3), f(s_["mean_log2_size"], 2), ratio_big(c["geometric_mean_size_ratio"])]
        lines.append(f"{TRACK_NAME[tr]} & " + " & ".join(cells) + " \\\\")
        if tr == NLP[-1]:
            lines.append("\\addlinespace")
    body = "\n".join(lines)
    write(out, "tab_tree.tex", rf"""
\begin{{table}}[t]
\centering
\caption{{Explicit tree-score outputs at the common 90\% target in the post hoc comparison with PGM-CQC \citep{{cauchois2021knowing}}. The published interval and two-label union use score calibration. The membership-calibrated interval uses the same unary max-marginals and its own entry score. Ratios compare the geometric-mean size of each tree output with quadratic 2-CNF. Supplementary Table~S10 gives paired 95\% intervals at all four targets.}}
\label{{tab:tree}}
\small
\setlength{{\tabcolsep}}{{1.9pt}}
\begin{{tabular}}{{@{{}}l@{{\hspace{{5pt}}}}rr@{{\hspace{{9pt}}}}rrr@{{\hspace{{9pt}}}}rrr@{{\hspace{{9pt}}}}rrr@{{}}}}
\toprule
 & \multicolumn{{2}}{{c}}{{Quadratic 2-CNF}} & \multicolumn{{3}}{{c}}{{Published interval}} & \multicolumn{{3}}{{c}}{{Own membership}} & \multicolumn{{3}}{{c}}{{Union ($m=2$)}} \\
\cmidrule(lr){{2-3}}\cmidrule(lr){{4-6}}\cmidrule(lr){{7-9}}\cmidrule(lr){{10-12}}
Data & Cov. & Bits & Cov. & Bits & Ratio & Cov. & Bits & Ratio & Cov. & Bits & Ratio \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


def table_annotation(b2, t, out):
    lines = []
    for tr in ("ReD_q28", "ReD_q6"):
        r = b2["E12"][tr]
        for i, e in enumerate(EPS):
            a12 = r["E12a"]["RD_WR"][f"eps_{e}"]
            pool = summ(t, tr, "RD_WR", e)
            dev = r["E12b"]["coverage_all_eps"][f"RD_WR|mem@{e}"]
            cells = [f"{f(a12['pool']['mean'], 3)} [{f(a12['pool']['p05'], 3)}, {f(a12['pool']['p95'], 3)}]",
                     f"{f(a12['matched']['mean'], 3)} [{f(a12['matched']['p05'], 3)}, {f(a12['matched']['p95'], 3)}]",
                     f"{f(pool['coverage_cluster_weighted'], 3)} {ci(pool['coverage_ci95'], 3)}",
                     f"{f(dev['coverage_cluster_weighted'], 3)} {ci(dev['coverage_ci95'], 3)}"]
            lines.append(f"{TRACK_NAME[tr] if i == 0 else ''} & {f(1 - float(e), 2)} & " + " & ".join(cells) + " \\\\")
        if tr == "ReD_q28":
            lines.append("\\addlinespace")
    body = "\n".join(lines)
    write(out, "tab_annotation.tex", rf"""
\begin{{table}}[t]
\centering
\caption{{Quadratic 2-CNF coverage under training-pool and development-file calibration on Re-DocRED. Development columns give mean coverage and 5th--95th percentiles over 1,000 title-group halvings. Matched calibrates on the complementary half and Pool uses the original internal training pool. The two post hoc test columns evaluate the same documents and give 95\% document-bootstrap intervals. Development there calibrates on all eligible development documents. Supplementary Table~S12 gives the seven-method results.}}
\label{{tab:annotation}}
\small
\setlength{{\tabcolsep}}{{2.8pt}}
\begin{{tabular}}{{@{{}}lrllll@{{}}}}
\toprule
 & & \multicolumn{{2}}{{c}}{{Development-file halves (no test data)}} & \multicolumn{{2}}{{c}}{{Test file (post hoc)}} \\
\cmidrule(lr){{3-4}}\cmidrule(lr){{5-6}}
Track & $1-\varepsilon$ & Pool & Matched & Pool & Development \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


def table_timing(b2, out):
    E = b2["E14"]
    order = sorted(E, key=lambda tr: (E[tr]["q"], (NLP + E6).index(tr)))
    lines = []
    for tr in order:
        r = E[tr]
        md = lambda k: f(r[k]["median_ms"], 2)
        lines.append(f"{TRACK_NAME[tr]} & {r['q']} & {r['regions']:,} & {f(r['per_input_ms']['couplings'], 3)} & {f(r['per_input_ms']['clamped_bounds'], 2)} & "
                     f"{md('clause_extraction_and_closure')} & {md('membership_test')} & {md('exact_counting')} & {md('pgm_max_marginals')} \\\\")
    body = "\n".join(lines)
    cpu = E[order[0]]["cpu_model"].replace("(R)", "").replace("CPU ", "").replace("  ", " ").replace(" @ ", " ").replace("GHz", r"\,GHz")
    write(out, "tab_timing.tex", rf"""
\begin{{table}}[t]
\centering
\caption{{Per-input stage times in milliseconds on one {cpu} core with one process and one numerical-library thread. Couplings and bounds give batch averages, with 64 inputs per batch for bounds. Clauses, membership, counting and tree give medians for extraction with implication-graph closure, a single membership test, exact model counting and exact unary max-marginals. Counting measures size for evaluation.}}
\label{{tab:timing}}
\small
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{@{{}}lrrrrrrrr@{{}}}}
\toprule
Data & $q$ & Inputs & Couplings & Bounds & Clauses & Membership & Counting & Tree \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


def supp_tree_all(b2, out):
    short = {QUAD: "Quadratic 2-CNF", "PGM_IO|score": "Published interval", "PGM_IO|mem": "Own-membership interval", "PGM_UNION|score": "Union ($m=2$)"}
    lines = []
    for tr in NLP + E6:
        for i, e in enumerate(EPS):
            for j, a in enumerate([QUAD] + B2ARMS):
                s_ = b2s(b2, tr, a, e)
                if a == QUAD:
                    tail = "-- & -- & --"
                else:
                    c = b2c(b2, tr, a, e)
                    tail = f"{f(c['mean'], 2)} & {ci(c['ci95'], 2)} & {ratio_big(c['geometric_mean_size_ratio'])}"
                lab = TRACK_NAME[tr] if (i == 0 and j == 0) else ""
                lines.append(f"{lab} & {e if j == 0 else ''} & {short[a]} & {f(s_['coverage_cluster_weighted'], 3)} & {f(s_['mean_log2_size'], 2)} & {tail} \\\\")
            if not (tr == E6[-1] and e == EPS[-1]):
                lines.append("\\addlinespace[1pt]" if e != EPS[-1] else "\\addlinespace")
    body = "\n".join(lines)
    write(out, "supp_tree_all.tex", rf"""
\begin{{longtable}}{{@{{}}lllrrrlr@{{}}}}
\caption{{Tree-structured comparators at every level (post hoc; test data; calibration on the internal pool). Coverage, mean $\log_2|\Gamma|$ (bits), the paired size difference $\Delta$ to the quadratic 2-CNF set (bits; positive: the quadratic set is smaller) with its 95\% cluster-bootstrap interval (10{{,}}000 resamples at $\varepsilon=0.10$ and 2{{,}}000 otherwise), and the ratio of geometric-mean sizes $2^\Delta$.}}\label{{tab:s-tree}}\\
\toprule
Data & $\varepsilon$ & Set & Cov. & Bits & $\Delta$ (bits) & 95\% interval & Ratio \\
\midrule
\endfirsthead
\toprule
Data & $\varepsilon$ & Set & Cov. & Bits & $\Delta$ (bits) & 95\% interval & Ratio \\
\midrule
\endhead
{body}
\bottomrule
\end{{longtable}}
""")


def supp_tree_coherence(b2, out):
    lines = []
    for tr in NLP:
        for i, e in enumerate(EPS):
            s_ = b2s(b2, tr, "PGM_UNION|score", e)
            jc = s_["chimera_joint_with_quadratic"]
            lines.append(f"{TRACK_NAME[tr] if i == 0 else ''} & {e} & {int(jc['comparator']['denominator']):,} & {f(100 * jc['comparator']['rate'], 1)} & {f(100 * jc['quadratic']['rate'], 1)} & {f(100 * s_['share_regions_refined'], 1)} \\\\")
        if tr != NLP[-1]:
            lines.append("\\addlinespace")
    body1 = "\n".join(lines)
    lines = []
    for tr in E6:
        cells = []
        for a in [QUAD, "PGM_IO|score", "PGM_IO|mem", "PGM_UNION|score"]:
            n = b2s(b2, tr, a)["never_cooccurring_pairs"]
            cells.append(f"{n['certified']:,} / {n['eligible']:,}")
        lines.append(f"{TRACK_NAME[tr]} & " + " & ".join(cells) + " \\\\")
    body2 = "\n".join(lines)
    write(out, "supp_tree_coherence.tex", rf"""
\begin{{table}}[ht]
\centering
\caption{{Coherence of the tree-structured comparators (post hoc; test data). Top: chimeric unions rejected by the union refinement and by the quadratic 2-CNF set, over the candidates whose two vectors lie inside both sets (\%), and the share of regions in which the union refinement splits a pair of free labels. The two tree intervals reject no chimeric union at any level. Bottom: never co-occurring label pairs whose exclusion each set certifies, over the pairs whose two labels are individually admissible, at $\varepsilon=0.10$.}}
\label{{tab:s-tree-coherence}}
\small
\begin{{tabular}}{{@{{}}llrrrr@{{}}}}
\toprule
Track & $\varepsilon$ & Candidates & Union (\%) & Quadratic (\%) & Regions refined (\%) \\
\midrule
{body1}
\bottomrule
\end{{tabular}}

\vspace{{6pt}}
\begin{{tabular}}{{@{{}}lrrrr@{{}}}}
\toprule
Data & Quadratic 2-CNF & Published interval & Own-membership interval & Union ($m=2$) \\
\midrule
{body2}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


def supp_e12_all(b2, t, out):
    lines = []
    for tr in ("ReD_q28", "ReD_q6"):
        r = b2["E12"][tr]
        for ia, a in enumerate(MEM_ORDER):
            for i, e in enumerate(EPS):
                a12 = r["E12a"][a][f"eps_{e}"]
                pool = summ(t, tr, a, e)
                dev = r["E12b"]["coverage_all_eps"][f"{a}|mem@{e}"]
                lab = (TRACK_NAME[tr] if ia == 0 and i == 0 else "")
                lines.append(f"{lab} & {ARM_NAME[a] if i == 0 else ''} & {e} & {f(a12['pool']['mean'], 3)} & {f(a12['matched']['mean'], 3)} & "
                             f"{f(pool['coverage_cluster_weighted'], 3)} {ci(pool['coverage_ci95'], 3)} & {f(dev['coverage_cluster_weighted'], 3)} {ci(dev['coverage_ci95'], 3)} \\\\")
            lines.append("\\addlinespace")
    body = "\n".join(lines[:-1])
    write(out, "supp_e12_all.tex", rf"""
\begin{{longtable}}{{@{{}}lllrrll@{{}}}}
\caption{{Coverage of every set on Re-DocRED under calibration on the training pool and on development-file documents. Development halves: mean evaluation-half coverage over 1,000 random halvings by title (no test data). Test file (post hoc): coverage with 95\% cluster-bootstrap intervals (2{{,}}000 resamples).}}\label{{tab:s-e12}}\\
\toprule
 & & & \multicolumn{{2}}{{c}}{{Development halves}} & \multicolumn{{2}}{{c}}{{Test file}} \\
Track & Set & $\varepsilon$ & Pool & Matched & Pool threshold & Development threshold \\
\midrule
\endfirsthead
\toprule
Track & Set & $\varepsilon$ & Pool & Matched & Pool threshold & Development threshold \\
\midrule
\endhead
{body}
\bottomrule
\end{{longtable}}
""")


def supp_e12_sizes(b2, t, out):
    lines = []
    for tr in ("ReD_q28", "ReD_q6"):
        r = b2["E12"][tr]
        for i, a in enumerate(MEM_ORDER):
            s_ = r["E12b"]["eps_0.10"]["summary"][f"{a}|mem"]
            pool_bits = summ(t, tr, a)["mean_log2_size"]
            c = r["E12b"]["eps_0.10"]["contrasts"].get(f"{a}|mem - {QUAD}")
            tail = (f"{f(c['mean'], 2)} {ci(c['ci95'], 2)} & {ratio_fmt(c['geometric_mean_size_ratio'])} & "
                    f"{'0.002' if b2['E12b_holm']['holm_adjusted'][f'{tr}: {a}|mem - {QUAD}'] < 0.0025 else f(b2['E12b_holm']['holm_adjusted'][f'{tr}: {a}|mem - {QUAD}'], 3)}") if c else " & & "
            lines.append(f"{TRACK_NAME[tr] if i == 0 else ''} & {ARM_NAME[a]} & {f(s_['coverage_cluster_weighted'], 3)} & {f(s_['mean_log2_size'], 2)} & {f(pool_bits, 2)} & {tail} \\\\")
        if tr == "ReD_q28":
            lines.append("\\addlinespace")
    body = "\n".join(lines)
    write(out, "supp_e12_sizes.tex", rf"""
\begin{{table}}[ht]
\centering
\caption{{Re-DocRED test file with thresholds calibrated on development-file documents (post hoc), $\varepsilon=0.10$: coverage and mean $\log_2|\Gamma|$, the size under the training-pool threshold for reference, and the four primary contrasts against the quadratic 2-CNF set ($\Delta$ in bits with 95\% paired cluster-bootstrap interval, 10{{,}}000 resamples; size ratio $2^\Delta$; Holm-adjusted $p$ over the 8 contrasts of both tracks, 0.002 being the smallest attainable value).}}
\label{{tab:s-e12-sizes}}
\small
\begin{{tabular}}{{@{{}}llrrrlrr@{{}}}}
\toprule
Track & Set & Cov. & Bits & Bits (pool) & $\Delta$ (bits) & Ratio & Holm $p$ \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


def supp_b2_provenance(b2, out, extra):
    tt = lambda x: "\\texttt{" + x + "}"
    p, dd = b2["provenance"], b2["E12_data"]
    env = p["environment"]
    rep = b2["reproduction"]
    rows = [("Addendum analysis plan (SHA-256)", tt(p["addendum_plan_sha256"])),
            ("Analysis script (SHA-256)", tt(p["script_sha256"])),
            ("Results file (SHA-256)", tt(extra["b2_results_sha256"])),
            ("Run (UTC)", f"{p['started_utc'][:19].replace('T', ' ')} to {p['completed_utc'][11:19]}"),
            ("Confirmatory script, frozen configuration and results file", "hashes checked equal to Table~S9"),
            ("Reproduction of the confirmatory test inputs", f"exact on {sum(r['exact'] for r in rep.values())} of {len(rep)} datasets ({min(r['n_sets_checked'] for r in rep.values())} sets each: every threshold and every membership)"),
            ("Re-DocRED development file (SHA-256)", tt(dd["dev_sha256"])),
            ("Development documents: total / duplicates of training or test documents / eligible", f"{dd['dev_documents']} / {dd['duplicates_of_training_documents'] + dd['duplicates_of_evaluated_test_documents']} / {dd['eligible_documents']}"),
            ("Development documents per track (6 / 28 labels)", f"{dd['tracks']['ReD_q6']['documents']} / {dd['tracks']['ReD_q28']['documents']}"),
            ("Encoder revision", tt(dd["encoder_revision"])),
            ("Software", f"Python {env['python']}, NumPy {env['numpy']}, SciPy {env['scipy']}, PyTorch {env['torch']}, sentence-transformers {env['sentence_transformers']}"),
            ("Hardware", f"{p['cpu_model'].replace('(R)', '')}, {p['cpu_count']} cores, {env['cuda_device']} GPU (Re-DocRED sentence encoding only)"),
            ("Seeds", "development halvings 20261201; quantile networks 20261202--20261205; bootstrap 20261121")]
    body = "\n".join(f"{a} & {b} \\\\" for a, b in rows)
    write(out, "supp_b2_provenance.tex", rf"""
\begin{{table}}[ht]
\centering
\caption{{Provenance of the analyses added after the confirmatory run.}}
\label{{tab:s-b2-provenance}}
\scriptsize
\begin{{tabular}}{{@{{}}p{{5.4cm}}p{{9.6cm}}@{{}}}}
\toprule
Item & Value \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


