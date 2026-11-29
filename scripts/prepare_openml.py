"""Prepare local OpenML benchmark feature bundles using the frozen split and scaling rule."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {'emotions': (40589, 3, 593, 72, 6), 'scene': (40595, 4, 2407, 294, 6),
            'yeast': (40597, 4, 2417, 103, 14), 'enron': (40590, 2, 1702, 1001, 53)}


def prepare(name, path, output):
    _, _, n, d, q = DATASETS[name]
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as f:
        lines = f.readlines()
    start = next(i for i, line in enumerate(lines) if line.strip().lower() == '@data')
    frame = pd.read_csv(io.StringIO(''.join(lines[start+1:])), header=None)
    X = frame.iloc[:, :-q].apply(lambda c: c.astype(float)).to_numpy()
    Y = frame.iloc[:, -q:].apply(lambda c: c.astype(str).str.upper().isin(['TRUE', '1', '1.0', 'T'])).to_numpy().astype(np.int8)
    if X.shape != (n, d) or Y.shape != (n, q):
        raise ValueError('Unexpected OpenML dimensions')
    h = hashlib.sha256(np.ascontiguousarray(X).tobytes()+Y.tobytes()).hexdigest()
    if h != json.loads((ROOT/'configs/frozen_config.json').read_text())['e6_data'][name]:
        raise ValueError('Dataset does not match the frozen scientific array hash')
    perm = np.random.default_rng(20261125).permutation(n)
    cuts = np.cumsum([int(.45*n), int(.10*n), int(.15*n), int(.10*n)])
    parts = dict(zip(('fit', 'tune', 'cal', 'assess', 'test'), np.split(perm, cuts)))
    Xs = (X-X[parts['fit']].mean(0))/(X[parts['fit']].std(0)+1e-8)
    output.mkdir(parents=True, exist_ok=True)
    parts['cal+assess'] = np.concatenate((parts['cal'], parts['assess']))
    for part, idx in parts.items():
        z = np.arange(len(idx))
        np.savez_compressed(output/f'{part}.npz', X=Xs[idx], region_cluster=z, unit_vec=Y[idx],
                            unit_region=z, cluster_group=z, cand_region=np.empty(0, int),
                            cand_a=np.empty((0,q), np.int8), cand_b=np.empty((0,q), np.int8))
    print(f'PASS: {name} source arrays match frozen hash; {len(parts)} feature bundles created')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset', choices=DATASETS)
    p.add_argument('arff', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    prepare(a.dataset, a.arff, a.output)
