"""Verify frozen hashes and write the original Top-10 control for compare_fill."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
manifest = json.loads((ROOT / 'work/fill_july/input_manifest.json').read_text())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(ROOT / 'work/fill_july/inputs.jsonl') == manifest['ordered_inputs_sha256']
for filename, expected in manifest['source_data_sha256'].items():
    assert sha(ROOT / 'work/FAR-Trans' / filename) == expected, filename
records = [json.loads(x) for x in (ROOT / 'work/fill_july/inputs.jsonl').read_text().splitlines()]
assert len(records) == 500
with (ROOT / 'work/control.csv').open('w', newline='') as stream:
    writer = csv.writer(stream)
    writer.writerow(['method', 'user_id', 'rank', 'ISIN'])
    writer.writerows(('initial_order', row['user_id'], k, i)
                     for row in records for k, i in enumerate(row['candidates'][:10], 1))
print('Input and four source hashes verified; wrote 5000-row control')
