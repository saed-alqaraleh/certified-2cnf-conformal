"""Check the frozen model ZIP and every member before extracting it."""
import argparse
import hashlib
import json
import stat
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def verify_archive(archive, record, inventory):
    with archive.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if archive.stat().st_size != record['size_bytes'] or digest != record['sha256']:
        raise ValueError('Model ZIP size or SHA-256 mismatch')
    expected = {'models/' + name: row for name, row in inventory.items()}
    if len(expected) != record['artifacts']:
        raise ValueError('Model archive inventory count mismatch')
    with ZipFile(archive) as z:
        members = z.infolist()
        if len(members) != len(expected) or {m.filename for m in members} != set(expected):
            raise ValueError('Unexpected or duplicate ZIP member')
        for m in members:
            row = expected[m.filename]
            kind = stat.S_IFMT(m.external_attr >> 16)
            if m.is_dir() or kind not in (0, stat.S_IFREG) or m.file_size != row['bytes']:
                raise ValueError('Unexpected ZIP member type or size')
            with z.open(m) as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != row['file_sha256']:
                    raise ValueError('Model ZIP member SHA-256 mismatch')
    return len(expected)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    args = p.parse_args()
    meta = json.loads((ROOT/'reference/model_archive.json').read_text())
    inventory = json.loads((ROOT/'reference/model_inventory.json').read_text())
    print(f'PASS: model ZIP and {verify_archive(args.archive, meta, inventory)} members match recorded hashes')
