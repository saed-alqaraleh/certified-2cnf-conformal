"""Verify the complete immutable replay inventory; never trust a partial manifest."""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import re
ROOT = Path(__file__).resolve().parents[1]
MANIFEST = 'SHA256SUMS.txt'
IGNORE = {'.git', '.venv', '__pycache__', 'outputs', 'models', 'local_data'}
def inventory(root):
    paths={}
    for p in root.rglob('*'):
        rel=p.relative_to(root)
        if any(x in IGNORE for x in rel.parts): continue
        if p.is_symlink(): raise ValueError('Unexpected symbolic link')
        if p.is_file() and rel.as_posix()!=MANIFEST:
            paths[rel.as_posix()] = p
    return paths

def verify(root=ROOT):
    expected={}
    for line in (root/MANIFEST).read_text().splitlines():
        digest, rel = line.split('  ',1)
        if not re.fullmatch(r'[0-9a-f]{64}',digest) or rel in expected:
            raise ValueError('Invalid manifest entry')
        expected[rel]=digest
    actual=inventory(root)
    if not expected or expected.keys()!=actual.keys(): raise ValueError('Manifest file inventory mismatch')
    for rel,p in actual.items():
        with p.open('rb') as handle:
            digest=hashlib.file_digest(handle,'sha256').hexdigest()
        if digest!=expected[rel]: raise ValueError(f'Checksum mismatch: {rel}')
    return len(expected)
if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(f'PASS: {verify()} release files match SHA-256 inventory')
