"""Check the exact extracted release file set, sizes and byte hashes."""
from pathlib import Path
import csv
import hashlib
import sys

root = Path(__file__).resolve().parent
with (root / 'MANIFEST_SHA256.csv').open(encoding='utf-8-sig', newline='') as stream:
    rows = list(csv.DictReader(stream))
listed = {row['relative_path'] for row in rows}
actual = {path.relative_to(root).as_posix() for path in root.rglob('*')
          if path.is_file() and '.git' not in path.relative_to(root).parts
          and '__pycache__' not in path.relative_to(root).parts and path.suffix != '.pyc'
          and path.name != 'MANIFEST_SHA256.csv'}
failures = []
if len(listed) != len(rows) or listed != actual:
    failures.append(f'file set: unlisted={sorted(actual - listed)[:8]}, absent={sorted(listed - actual)[:8]}')
for row in rows:
    path = root / row['relative_path']
    if not path.is_file() or path.stat().st_size != int(row['bytes']) or \
            hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256'].lower():
        failures.append(row['relative_path'])
if failures:
    print('FAIL:', len(failures), 'manifest errors', *failures, sep='\n')
    sys.exit(1)
print(f'PASS: {len(rows)} files, exact set, SHA-256 and byte sizes')
