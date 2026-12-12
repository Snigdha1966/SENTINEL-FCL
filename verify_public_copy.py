"""Check inventory and selected privacy patterns; no model computation."""
import hashlib
import json
from pathlib import Path
import re

root = Path(__file__).resolve().parent
manifest = json.loads((root / 'PUBLIC_MANIFEST.json').read_text(encoding='utf-8'))
actual = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and '.git' not in p.relative_to(root).parts and '__pycache__' not in p.relative_to(root).parts and p.name != 'PUBLIC_MANIFEST.json'}
expected = {row['path'] for row in manifest['files']}
assert actual == expected, (sorted(actual - expected), sorted(expected - actual))
patterns = [rb'/home/[a-z0-9_-]+', rb'(?:10|100|172|192)\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}', rb'[A-Z]:\\(?:Users|Documents and Settings)\\', rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----', rb'gh[pousr]_[A-Za-z0-9_]{20,}', rb'sk-[A-Za-z0-9_-]{20,}', rb'AKIA[0-9A-Z]{16}', rb'[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}']
for row in manifest['files']:
    data = (root / row['path']).read_bytes()
    assert len(data) == row['bytes'] and hashlib.sha256(data).hexdigest() == row['sha256'], row['path']
    assert not any(re.search(pattern, data, re.I) for pattern in patterns), row['path']
print('PASSED', len(expected), 'public-copy files, hashes and selected privacy patterns')
