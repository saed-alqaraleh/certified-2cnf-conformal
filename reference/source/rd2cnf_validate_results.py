#!/usr/bin/env python3
"""Results-ingestion check for RD-2CNF Phase B.

Validates dev_results.json, frozen_config.json and test_results.json against the frozen analysis plan,
applies the pre-registered decision rules R1, R2, R5 mechanically to the confirmatory results, and writes
summary CSV tables. Exit code 0 = all structural checks pass; 1 = at least one check failed.

Usage: python rd2cnf_validate_results.py RESULTS_DIR PLAN_FILE [--expect-tracks GoE_q6,GoE_q28,ReD_q6,ReD_q28]
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

EPS = ("0.05", "0.10", "0.15", "0.20")
NLP_TRACKS = ("GoE_q6", "GoE_q28", "ReD_q6", "ReD_q28")
MEM_ARMS = ("BOX_M0|mem", "2CNF_M0|mem", "BOX_WR|mem", "RD_WR|mem", "RD_PERM|mem", "CDIOC|mem", "LP_RESTRICTED|mem")
SCORE_ARMS = ("BOX_M0|score", "2CNF_M0|score", "BOX_WR|score", "RD_WR|score", "RD_PERM|score")
PRIMARY = ("BOX_M0|mem - RD_WR|mem", "2CNF_M0|mem - RD_WR|mem", "RD_PERM|mem - RD_WR|mem", "CDIOC|mem - RD_WR|mem")
FIELDS = ("coverage_cluster_weighted", "coverage_unit_weighted", "mean_log2_size", "share_regions_size_upper_bound",
          "share_regions_empty", "n_clusters", "coverage_ci95", "log2_size_ci95")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(rdir, plan, expect):
    rdir = Path(rdir)
    errs, notes = [], []
    need = ["dev_results.json", "frozen_config.json", "test_results.json", "CONFIRM_LOCK.json"]
    for f in need:
        if not (rdir / f).exists():
            errs.append(f"missing {f}")
    if errs:
        print("\n".join(errs))
        return 1
    dev, fz, test, lock = (json.loads((rdir / f).read_text()) for f in need)
    psha = sha(plan)
    if not (dev["plan_sha256"] == fz["plan_sha256"] == test["plan_sha256"] == lock["plan_sha256"] == psha):
        errs.append("plan hash differs across files or from the plan file")
    if test["frozen_config_sha256"] != sha(rdir / "frozen_config.json") or lock["frozen_config_sha256"] != test["frozen_config_sha256"]:
        errs.append("frozen_config.json changed after the confirmatory run started")
    if "completed_utc" not in test:
        errs.append("confirmatory run did not complete")
    for t in expect:
        if t not in fz["tracks"]:
            errs.append(f"track {t} missing from frozen_config")
        if t not in test["tracks"]:
            errs.append(f"track {t} missing from test results")
            continue
        blocks = test["tracks"][t]
        for bkey in ("cal+assess|test", "cal|test"):
            if bkey not in blocks:
                errs.append(f"{t}: block {bkey} missing")
                continue
            if blocks[bkey].get("membership_consistency_mismatches"):
                errs.append(f"{t}/{bkey}: membership/score inconsistency {blocks[bkey]['membership_consistency_mismatches']}")
            for e in EPS:
                eb = blocks[bkey].get(f"eps_{e}")
                if eb is None:
                    errs.append(f"{t}/{bkey}: eps {e} missing")
                    continue
                for arm in MEM_ARMS + SCORE_ARMS:
                    s = eb["summary"].get(arm)
                    if s is None:
                        errs.append(f"{t}/{bkey}/eps {e}: arm {arm} missing")
                        continue
                    for f in FIELDS:
                        if f not in s:
                            errs.append(f"{t}/{bkey}/eps {e}/{arm}: field {f} missing")
                for c in PRIMARY:
                    if c not in eb["contrasts"]:
                        errs.append(f"{t}/{bkey}/eps {e}: contrast {c} missing")
        if t.startswith("GoE") and "cal+assess|test_all" not in blocks:
            errs.append(f"{t}: overlap-inclusive sensitivity block missing")
    holm = test.get("primary_family_holm", {}).get("holm_adjusted", {})
    if len([k for k in holm if any(k.startswith(t + ":") for t in NLP_TRACKS)]) != 4 * len([t for t in expect if t in NLP_TRACKS]):
        errs.append("primary family does not contain 4 contrasts per NLP track")

    # Decision rules on the confirmatory results (primary block, eps = 0.10)
    rules = {"R1": {}, "R2": {}, "R5": {}}
    rows = []
    for t in [x for x in expect if x in test["tracks"]]:
        eb = test["tracks"][t]["cal+assess|test"]["eps_0.10"]
        c, s = eb["contrasts"], eb["summary"]
        lo = lambda k: c[k]["ci95"][0] if k in c else float("nan")
        rules["R1"][t] = bool(lo("2CNF_M0|mem - RD_WR|mem") > 0 and lo("BOX_M0|mem - 2CNF_M0|mem") > 0)
        if "BOX_M0|score - 2CNF_M0|score" in c and "BOX_M0|mem - 2CNF_M0|mem" in c:
            g_s, g_m = c["BOX_M0|score - 2CNF_M0|score"]["mean"], c["BOX_M0|mem - 2CNF_M0|mem"]["mean"]
            rules["R2"][t] = {"score_calibrated_gap": g_s, "membership_calibrated_gap": g_m, "shrinks_materially": bool(g_m < 0.5 * g_s)}
        for k in PRIMARY:
            hk = f"{t}: {k}"
            if hk in holm:
                rules["R5"][hk] = {"mean": c[k]["mean"], "ci95": c[k]["ci95"], "holm_p": holm[hk],
                                   "supported": bool(c[k]["mean"] > 0 and holm[hk] < 0.05)}
        for arm, v in s.items():
            rows.append({"track": t, "arm": arm, "coverage_cluster": round(v["coverage_cluster_weighted"], 4),
                         "coverage_ci95": v.get("coverage_ci95"), "mean_log2_size": round(v["mean_log2_size"], 3),
                         "size_ci95": v.get("log2_size_ci95"), "share_upper_bound": round(v["share_regions_size_upper_bound"], 4),
                         "chimera_conditional": (v.get("chimera_conditional") or {}).get("rate"),
                         "chimera_common": (v.get("chimera_common_denominator") or {}).get("rate"),
                         "tau": eb["taus"].get(arm)})
    rules["R5_any_primary_contrast_unsupported"] = any(not v["supported"] for v in rules["R5"].values())
    if rows:
        with open(rdir / "confirmatory_eps010_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    report = {"structural_errors": errs, "decision_rules": rules, "notes": notes, "plan_sha256": psha}
    (rdir / "ingestion_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"structural_errors": len(errs), "R1": rules["R1"], "R5_any_unsupported": rules["R5_any_primary_contrast_unsupported"]}, indent=1))
    for e in errs[:40]:
        print("ERROR:", e)
    return 0 if not errs else 1


if __name__ == "__main__":
    a = sys.argv[1:]
    exp = NLP_TRACKS
    if "--expect-tracks" in a:
        i = a.index("--expect-tracks")
        exp = tuple(a[i + 1].split(","))
        a = a[:i] + a[i + 2:]
    sys.exit(main(a[0], a[1], exp))
