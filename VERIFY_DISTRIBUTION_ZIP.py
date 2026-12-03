#!/usr/bin/env python3
"""Verify a downloadable Paper 1 release ZIP against its internal byte manifest."""
import argparse
import csv
import hashlib
import io
import sys
import zipfile
from pathlib import PurePosixPath

parser = argparse.ArgumentParser()
parser.add_argument('archive', help='Candidate ZIP containing a Multimodal_HTE directory')
args = parser.parse_args()

with zipfile.ZipFile(args.archive) as archive:
    corrupt = archive.testzip()
    if corrupt:
        raise SystemExit(f'FAIL: ZIP CRC: {corrupt}')
    files = [name for name in archive.namelist() if not name.endswith('/')]
    manifest_names = [name for name in files if PurePosixPath(name).name == 'MANIFEST_SHA256.csv']
    if len(manifest_names) != 1:
        raise SystemExit(f'FAIL: expected one manifest, found {len(manifest_names)}')
    prefix = manifest_names[0][:-len('MANIFEST_SHA256.csv')]
    rel = {name[len(prefix):]: name for name in files if name.startswith(prefix)}
    if len(rel) != len(files):
        raise SystemExit('FAIL: files exist outside the release root')
    rows = list(csv.DictReader(io.StringIO(archive.read(manifest_names[0]).decode('utf-8-sig'))))
    listed = {row['relative_path'] for row in rows}
    actual = set(rel) - {'MANIFEST_SHA256.csv'}
    if len(listed) != len(rows) or listed != actual:
        raise SystemExit(f'FAIL: manifest set mismatch: missing={sorted(actual-listed)[:8]}, extra={sorted(listed-actual)[:8]}')
    failures = []
    for row in rows:
        content = archive.read(rel[row['relative_path']])
        if len(content) != int(row['bytes']) or hashlib.sha256(content).hexdigest() != row['sha256'].lower():
            failures.append(row['relative_path'])
    prohibited = [name for name in actual if name.lower().endswith(('.npz', '.npy', '.pkl', '.pickle')) or
                  'private_dgp/' in name.lower() or 'patient_dev_predictions' in name.lower()]
    if failures or prohibited:
        raise SystemExit(f'FAIL: hash/size={failures[:8]}, prohibited={prohibited[:8]}')
    print(f'PASS: ZIP CRC, {len(rows)} manifest entries, exact file set, SHA-256/size, no private arrays')
