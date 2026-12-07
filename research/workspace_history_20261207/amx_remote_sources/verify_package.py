"""Verify the extracted archive payload inside Docker, without excluded weights."""
from pathlib import Path
import argparse
import hashlib
import json

assert Path('/.dockerenv').exists(), 'Run inside Docker'
a = argparse.ArgumentParser(description=__doc__)
a.add_argument('--root', default='/workspace')
args = a.parse_args()
root = Path(args.root).resolve()
manifest = json.loads((root / 'PACKAGE_MANIFEST.json').read_text())
assert manifest['complete']
checked = 0
for row in manifest['files']:
    relative = Path(row['path'])
    assert not relative.is_absolute() and '..' not in relative.parts
    path = root / relative
    assert path.is_file() and not path.is_symlink(), row['path']
    assert path.stat().st_size == row['bytes'], row['path']
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    assert h.hexdigest() == row['sha256'], row['path']
    checked += 1
assert checked == manifest['file_count']
print('PACKAGE VERIFIED', checked, 'files;', manifest['scope'])
