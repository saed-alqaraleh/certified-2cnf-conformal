"""Conservative offline content scan; no matched personal data is printed."""
from __future__ import annotations
import argparse
import io
import re
import struct
import zipfile
from pathlib import Path
import numpy as np
from verify_integrity import inventory, ROOT

PATTERNS = {
    'email': rb'(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![\w.-])',
    'access-token': rb'(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|AKIA[A-Z0-9]{16}|sk-[A-Za-z0-9_-]{24,})',
    'private-key': rb'-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----',
    'local-path': rb'(?:/(?:home|Users|content/drive|mnt/data)/[^\s"\']+|[A-Za-z]:\\Users\\[^\s"\']+)',
    'private-link': rb'https?://(?:drive\.google\.com/(?:file|drive/folders)|docs\.google\.com/document/d)/[^\s"\']+',
}


def audit_bytes(rel, data):
    path = Path(rel)
    if path.suffix == '.npz':
        n = 0
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for info in z.infolist():
                if not info.filename.endswith('.npy') or Path(info.filename).name != info.filename:
                    raise ValueError('Unexpected numerical archive member')
                a = np.load(io.BytesIO(z.read(info)), allow_pickle=False)
                if a.dtype.kind not in 'biuf':
                    raise ValueError('Non-numeric array')
                n += 1
        return n
    if path.suffix == '.png':
        if data[:8] != b'\x89PNG\r\n\x1a\n':
            raise ValueError('Invalid PNG signature')
        offset = 8
        while offset < len(data):
            length, kind = struct.unpack('>I4s', data[offset:offset+8])
            if kind not in (b'IHDR', b'IDAT', b'IEND', b'PLTE', b'tRNS'):
                raise ValueError('Unexpected PNG metadata chunk')
            offset += length + 12
        if offset != len(data):
            raise ValueError('Malformed PNG chunks')
        return 0
    if path.suffix not in {'.py','.json','.md','.txt','.yml','.yaml','.tex','.cff','.csv','.toml'} and path.name not in {'.gitignore','.gitattributes','LICENSE','Makefile'}:
        raise ValueError('Unreviewed file type')
    if rel != 'scripts/audit_privacy.py':
        for label, pattern in PATTERNS.items():
            if re.search(pattern, data):
                raise ValueError(label)
    return 0


def audit(root=ROOT):
    arrays = 0
    errors = []
    for rel, path in inventory(root).items():
        try:
            arrays += audit_bytes(rel, path.read_bytes())
        except ValueError as e:
            errors.append((rel, str(e)))
    if errors:
        raise ValueError(f'Privacy scan failures (values redacted): {errors}')
    return arrays


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(f'PASS: staged files and {audit()} numeric arrays checked; Git history audited separately')
