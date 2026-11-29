"""Verify the frontier data, registered contrast and aggregate illustration inputs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import asset_functions as a

ROOT = Path(__file__).resolve().parents[1]


def verify():
    ref, data = ROOT / 'reference', ROOT / 'figure_data'
    raw = (ref / 'test_results.json').read_bytes()
    t = json.loads(raw)
    with (data / 'fig2_frontier_data.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    expected = {(tr, arm, eps) for tr in a.NLP for arm in ('RD_WR','2CNF_M0','RD_PERM','BOX_M0','CDIOC','LP_RESTRICTED') for eps in a.EPS}
    seen = set()
    for row in rows:
        k = tuple(row[x] for x in ('track', 'method', 'epsilon'))
        if k not in expected or k in seen:
            raise ValueError(f'Unexpected or repeated cell: {k}')
        seen.add(k)
        s = a.summ(t, *k)
        for col, value in {'achieved_coverage': s['coverage_cluster_weighted'], 'coverage_ci95_low': s['coverage_ci95'][0], 'coverage_ci95_high': s['coverage_ci95'][1], 'mean_log2_size': s['mean_log2_size'], 'size_ci95_low': s['log2_size_ci95'][0], 'size_ci95_high': s['log2_size_ci95'][1], 'n_test_clusters': s['n_clusters'], 'nominal_coverage': 1-float(k[2])}.items():
            if float(row[col]) != value:
                raise ValueError(f'Frontier mismatch: {k}/{col}')
    if seen != expected:
        raise ValueError('Missing frontier cells')
    reg = json.loads((data / 'fig2_registered_contrast.json').read_text())
    c = a.contrast(t, 'ReD_q28', '2CNF_M0')
    if reg['phase_b_results_sha256'] != hashlib.sha256(raw).hexdigest() or [reg[x] for x in ('mean_bits','paired_ci95_bits','paired_bootstrap_replicates','mean_size_ratio','coverage_difference')] != [c[x] for x in ('mean','ci95','B','geometric_mean_size_ratio','coverage_difference')]:
        raise ValueError('Registered contrast mismatch')
    x = json.loads((data / 'fig1_example.json').read_text())
    counts = json.loads((ref / 'example_rater_counts.json').read_text())
    if {'input','test_region_zero_based','candidate_zero_based'} & x.keys() or [x['vote_counts'][k] for k in ('00','10','01','11')] != [counts[k] for k in ('no_tracked_label','neutral_only','disapproval_only','both_labels')]:
        raise ValueError('Illustration data mismatch')
    if (x['interval_size'],x['quadratic_size'],x['annotations']) != (4,3,sum(counts.values())):
        raise ValueError('Illustration cardinality mismatch')
    return len(seen)


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(f'PASS: {verify()} frontier cells, registered contrast and label-only illustration')
