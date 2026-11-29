"""Audit all reachable commits and every historical tracked blob, including deleted files."""
import argparse
import hashlib
import subprocess
from pathlib import PurePosixPath
from verify_integrity import ROOT, inventory
from audit_privacy import audit_bytes


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)


def main(release_content=False):
    commits = git('rev-list', '--all', 'HEAD').decode().splitlines()
    identities = git('log', '--all', 'HEAD', '--format=%ae%n%ce').decode().splitlines()
    if not identities or not all(s.endswith('@users.noreply.github.com') for s in identities):
        raise ValueError('Non-noreply identity in history')
    cache = {}
    for commit in commits:
        tree = {}
        for item in git('ls-tree', '-r', '-z', commit).split(b'\0'):
            if not item:
                continue
            info, rel = item.split(b'\t', 1)
            mode, kind, sha = info.decode().split()
            rel = rel.decode()
            if release_content and (PurePosixPath(rel).suffix.lower() in {'.pdf', '.png', '.svg', '.tex', '.docx', '.ipynb', '.zip', '.bundle'} or rel.startswith(('outputs/', 'local_data/', 'models/'))):
                raise ValueError('Rendered or private artifact in release history')
            if mode not in ('100644','100755') or kind != 'blob' or '..' in PurePosixPath(rel).parts:
                raise ValueError('Unexpected historical entry')
            if (rel, sha) not in cache:
                raw = git('cat-file', 'blob', sha)
                audit_bytes(rel, raw)
                cache[rel, sha] = hashlib.sha256(raw).hexdigest()
            tree[rel] = cache[rel, sha]
        sums = git('show', f'{commit}:SHA256SUMS.txt').decode().splitlines()
        manifest = {line.split('  ',1)[1]:line.split('  ',1)[0] for line in sums}
        if len(manifest) != len(sums) or manifest != {p:h for p,h in tree.items() if p != 'SHA256SUMS.txt'}:
            raise ValueError('Historical checksum inventory mismatch')
    tracked = set(git('ls-tree', '-r', '--name-only', 'HEAD').decode().splitlines())
    if tracked != set(inventory(ROOT)) | {'SHA256SUMS.txt'}:
        raise ValueError('Working tree inventory mismatch')
    if git('status', '--porcelain', '--untracked-files=no').strip():
        raise ValueError('Tracked working tree differs from commit')
    print(f'PASS: {len(commits)} reachable commits, {len(cache)} historical path/blob pairs, noreply-only identities')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release-content', action='store_true', help='Reject rendered article assets and local artifacts in every reachable commit')
    main(parser.parse_args().release_content)
