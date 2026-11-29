"""Check the final publication register and table fingerprints; optionally verify the source archive."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def verify(archive=None):
    ref = ROOT / 'reference'
    manifest = json.loads((ref / 'figure_source_inventory.json').read_text())
    register = (ref / 'manuscript_numbers.json').read_bytes()
    if digest(register) != manifest['source_register_sha256']:
        raise ValueError('Publication register fingerprint mismatch')
    tables = manifest['generated_tables']
    if len(tables) != 24 or any(len(v) != 64 for v in tables.values()):
        raise ValueError('Publication table fingerprint inventory mismatch')
    if [f['figure'] for f in manifest['figures']] != list(range(1, 6)):
        raise ValueError('Publication figure numbering mismatch')
    print(f'PASS: {len(json.loads(register))} register entries, {len(tables)} table fingerprints, five figure source fingerprints')
    if archive is not None:
        with ZipFile(archive) as z:
            names = z.namelist()
            expected_files = {'register/numbers.json': manifest['source_register_sha256']}
            expected_files.update({f'tables/{k}': v for k, v in tables.items()})
            expected_files.update({f"figures/{f['source']}": f['sha256'] for f in manifest['figures']})
            for name, expected in expected_files.items():
                matches = [n for n in names if n == name or n.endswith('/' + name)]
                if len(matches) != 1 or digest(z.read(matches[0])) != expected:
                    raise ValueError(f'Source archive mismatch: {name}')
            print(f'PASS: {len(expected_files)} original archive files match their recorded SHA-256 fingerprints')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, help='Optional original publication source archive (not distributed)')
    verify(parser.parse_args().archive)
