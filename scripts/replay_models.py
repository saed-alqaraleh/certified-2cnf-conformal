"""Evaluate a frozen model on locally prepared calibration and test feature bundles."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from verify_models import verify

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import evaluation as ev, quadratic as quad

REQUIRED = ('X', 'region_cluster', 'unit_vec', 'unit_region', 'cluster_group', 'cand_region', 'cand_a', 'cand_b')


def load_bundle(path, name):
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != set(REQUIRED):
            raise ValueError('Unexpected feature bundle fields')
        a = {k: z[k] for k in REQUIRED}
    X, rc, uv, ur, cg, cr, ca, cb = (a[k] for k in REQUIRED)
    if X.ndim != 2 or uv.ndim != 2 or len(X) == 0 or len(uv) == 0 or not np.isfinite(X).all():
        raise ValueError('Invalid features or labels')
    if any(v.dtype.kind not in 'iu' or v.ndim != 1 for v in (rc, ur, cg, cr)):
        raise ValueError('Invalid index arrays')
    if len(rc) != len(X) or len(ur) != len(uv) or not len(cg) or np.any(cg < 0):
        raise ValueError('Inconsistent index shapes')
    if any(np.any(v < 0) or np.any(v >= n) for v, n in ((rc, len(cg)), (ur, len(X)), (cr, len(X)))):
        raise ValueError('Out-of-range indices')
    if not np.array_equal(np.unique(rc[ur]), np.arange(len(cg))):
        raise ValueError('Empty cluster')
    if ca.shape != (len(cr), uv.shape[1]) or cb.shape != ca.shape or any(not np.isin(v, [0, 1]).all() for v in (uv, ca, cb)):
        raise ValueError('Invalid binary label arrays')
    return ev.Bundle(name, X, rc, uv.astype(np.int8), ur, cg, cr, ca.astype(np.int8), cb.astype(np.int8))


def replay(track, model_root, cal, test, workers=1, levels=(.05, .10, .15, .20)):
    verify(model_root, track)
    cfg = json.loads((ROOT/'configs/frozen_config.json').read_text())['tracks'][track]
    model_dir = model_root/track
    m0 = ev.load_model(quad, model_dir/'m0.npz', 'm0')
    wr = ev.load_model(quad, model_dir/'wr.npz', 'wr')
    pm = ev.load_model(quad, model_dir/'perm.npz', 'wr')
    cd = ev._load_cdioc(model_dir/'cdioc.npz')
    support = np.load(model_dir/'support.npy', allow_pickle=False)
    if cal.q != cfg['q'] or test.q != cfg['q'] or cal.X.shape[1] != m0.W_u.shape[0] or test.X.shape[1] != m0.W_u.shape[0]:
        raise ValueError('Feature dimensions differ from frozen model')
    cal_tables = ev.build_tables(quad, cal, m0, wr, pm, cd, support, workers)
    specs, taus = ev.all_specs(quad, cal, ev.unit_scores(cal, cal_tables), eps_list=levels)
    del cal_tables
    test_tables = ev.build_tables(quad, test, m0, wr, pm, cd, support, workers)
    nc = np.asarray(cfg['nc_pairs']) if cfg['nc_pairs'] is not None else None
    results = ev.evaluate_sets(quad, test, test_tables, specs, workers, nc)
    bad = ev.consistency_check(test, ev.unit_scores(test, test_tables), specs, results)
    if bad:
        raise ValueError(f'Membership-score consistency failures: {bad}')
    return taus, results


def compare(track, block, taus, results, levels=(.05, .10, .15, .20)):
    ref = json.loads((ROOT/'reference/test_results.json').read_text())['tracks'][track][block]
    expected_keys = {f'{arm}@{eps:.2f}' for eps in levels for arm in ref[f'eps_{eps:.2f}']['taus']}
    if not expected_keys or set(results) != expected_keys or set(taus) != expected_keys:
        raise ValueError('Missing or unexpected frozen evaluation cells')
    n = 0
    with np.load(ROOT/'data/confirmatory'/f'{track}__{block.replace("|", "__")}.npz', allow_pickle=False) as z:
        for key, result in results.items():
            arm, eps = key.split('@')
            expected = ref['eps_'+eps]['taus'][arm]
            if not np.isclose(taus[key], expected, rtol=1e-10, atol=1e-10):
                raise ValueError(f'Calibration threshold mismatch: {key}')
            n += 1
            for field in ('vol','exact','empty','gap','clauses','region','unit_idx','unit_cov','cand_idx','cand_a','cand_b','cand_u','nc_elig','nc_cert'):
                expected = z[key+'::'+field]
                actual = result.get(field, np.empty(0))
                if expected.shape != actual.shape or not np.allclose(expected, actual, atol=1e-10, rtol=1e-10, equal_nan=True):
                    raise ValueError(f'Frozen output mismatch: {key}/{field}')
                n += 1
    return n


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--track', required=True)
    p.add_argument('--models', type=Path, required=True)
    p.add_argument('--calibration', type=Path, required=True)
    p.add_argument('--test', type=Path, required=True)
    p.add_argument('--block', choices=('cal+assess|test','cal|test','cal+assess|test_all','cal|test_all'), default='cal+assess|test')
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--epsilon', type=float, choices=(.05,.10,.15,.20), action='append')
    args = p.parse_args()
    tau, out = replay(args.track, args.models, load_bundle(args.calibration, 'calibration'), load_bundle(args.test, 'test'), args.workers, tuple(args.epsilon or (.05,.10,.15,.20)))
    print(f'PASS: {compare(args.track, args.block, tau, out, tuple(args.epsilon or (.05,.10,.15,.20)))} frozen thresholds and output arrays')
