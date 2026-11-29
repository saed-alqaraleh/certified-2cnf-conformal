"""Verify frozen model parameters and file integrity without deserializing objects."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KINDS = ('m0', 'wr', 'perm', 'cdioc', 'support')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def scientific_hash(path, kind):
    if kind == 'support':
        arr = np.load(path, allow_pickle=False)
        if arr.dtype.kind not in 'biu' or arr.ndim != 2 or not np.isin(arr, [0, 1]).all():
            raise ValueError('Invalid support matrix')
        return digest(path)
    with np.load(path, allow_pickle=False) as z:
        if any(z[k].dtype.kind not in 'biuf' or not np.isfinite(z[k]).all() for k in z.files):
            raise ValueError('Invalid numerical parameters')
        if kind == 'cdioc':
            d = {e: [float(z[f'{e:.2f}_{side}_{k}'][0]) if k == 'b2' else z[f'{e:.2f}_{side}_{k}'].tolist()
                     for side in ('q_in', 'q_out') for k in ('W1', 'b1', 'w2', 'b2')]
                 for e in (.05, .10, .15, .20)}
            return hashlib.sha256(json.dumps(d, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
        h = hashlib.sha256()
        for k in ('W_u', 'b_u', 'W_p', 'b_p'):
            if k in z.files:
                h.update(np.ascontiguousarray(z[k], dtype=np.float64).tobytes())
        if 'pos_cap' in z.files:
            h.update(str(float(z['pos_cap'][0])).encode())
        return h.hexdigest()


def verify(model_root, track=None, check_manifest=True):
    config = json.loads((ROOT/'configs/frozen_config.json').read_text())['tracks']
    manifest = json.loads((ROOT/'reference/model_inventory.json').read_text()) if check_manifest else {}
    tracks = [track] if track else sorted(config)
    result = {}
    for name in tracks:
        for kind in KINDS:
            rel = f'{name}/{kind}' + ('.npy' if kind == 'support' else '.npz')
            path = model_root/rel
            h = scientific_hash(path, kind)
            if h != config[name][kind+'_sha256']:
                raise ValueError(f'Frozen parameter hash mismatch: {rel}')
            row = {'bytes': path.stat().st_size, 'file_sha256': digest(path), 'scientific_sha256': h}
            if check_manifest and row != manifest[rel]:
                raise ValueError(f'Archive inventory mismatch: {rel}')
            result[rel] = row
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model_root', type=Path)
    parser.add_argument('--track')
    args = parser.parse_args()
    records = verify(args.model_root, args.track)
    print(f'PASS: {len(records)} model/support artifacts match scientific and file hashes')
