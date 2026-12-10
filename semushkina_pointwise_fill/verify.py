"""Independent acceptance checks for durable recovery and final predictions."""
import argparse
import csv
import json
import math
from pathlib import Path
import sqlite3
import subprocess
import sys

import run


def recovery():
    root = run.ROOT
    original = sqlite3.connect(root / 'checkpoints/pointwise.sqlite')
    identity = json.loads(original.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()[0])
    rows = original.execute('SELECT user_id,ISIN,score FROM scores ORDER BY user_id,ISIN').fetchall()
    interrupted = json.loads((root / 'work/smoke_interruption.json').read_text())
    resumed = (root / 'work/logs/smoke_resumed.log').read_text()
    expected = f'RESUME saved={interrupted["saved_after_hard_kill"]}/22001 skipped_saved={interrupted["saved_after_hard_kill"]}'
    assert expected in resumed, 'No evidence that the same command skipped previously saved scores'
    smoke = json.loads((run.HERE / 'smoke.json').read_text())
    assert smoke['identity_hash'] == run.digest(identity) and smoke['scored_users'] == 3
    # Verify an interrupted transaction rolls back without damaging full prior batches.
    copy = root / 'work/recovery_copy.sqlite'
    backup = sqlite3.connect(copy)
    original.backup(backup)
    backup.close()
    child = '''import sqlite3,os,sys
db=sqlite3.connect(sys.argv[1]);db.execute('BEGIN IMMEDIATE')
db.execute('DELETE FROM scores')
db.execute("INSERT INTO fallbacks VALUES ('interrupted_write','must roll back')")
os._exit(99)
'''
    child_run = subprocess.run([sys.executable, '-c', child, str(copy)])
    assert child_run.returncode == 99
    restored = run.connect(copy, identity)
    assert restored.execute('SELECT user_id,ISIN,score FROM scores ORDER BY user_id,ISIN').fetchall() == rows
    assert not restored.execute("SELECT * FROM fallbacks WHERE user_id='interrupted_write'").fetchall()
    restored.close()
    mismatch = []
    for label in ('input_sha256', 'revision', 'batch_size'):
        altered = json.loads(json.dumps(identity))
        if label == 'input_sha256':
            altered[label] = 'wrong'
        else:
            altered['config'][label] = 'wrong'
        try:
            run.connect(copy, altered)
        except AssertionError:
            mismatch.append(label)
        else:
            raise AssertionError(f'Checkpoint accepted incompatible {label}')
    # Real smoke CSV: scored users plus skipped users; full format and fixed positions.
    records = [json.loads(x) for x in (root / 'work/fill_july/inputs.jsonl').read_text().splitlines()]
    by_id = {r['user_id']: r for r in records}
    grouped = {}
    with (run.HERE / 'smoke_predictions.csv').open() as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ['method', 'user_id', 'rank', 'ISIN']
        for r in reader:
            grouped.setdefault(r['user_id'], []).append((int(r['rank']), r['ISIN']))
    assert len(grouped) == 39  # 3 scored + 36 slots=0.
    for uid, values in grouped.items():
        values.sort()
        assert [k for k, i in values] == list(range(1, 11))
        ranking = [i for k, i in values]
        row = by_id[uid]
        assert ranking[:len(row['prefix'])] == row['prefix']
        assert len(set(ranking)) == 10 and set(ranking) <= set(row['candidates'])
        if not row['slots']:
            assert ranking == row['candidates'][:10]
    # The ranking function must preserve tail order for ties and return control on fallback.
    row = next(r for r in records if r['slots'])
    tied = {(row['user_id'], i): 0. for i in row['candidates'][len(row['prefix']):]}
    assert run.ranking(row, tied, {}) == row['candidates'][:10]
    assert run.ranking(row, {}, {row['user_id']: 'isolated error'}) == row['candidates'][:10]
    result = dict(identity_hash=run.digest(identity), resumed_saved_pairs=interrupted['saved_after_hard_kill'],
                  same_command=True, abrupt_process_stop=True, partial_transaction_rollback=True,
                  full_prior_records_unchanged=True, incompatible_checkpoint_rejected=mismatch,
                  csv_users=39, locked_positions=True, skipped_control=True, stable_ties=True, fallback_control=True)
    run.save(run.HERE / 'recovery_verified.json', result)
    print(json.dumps(result, indent=2))


def final():
    root = run.ROOT
    db = sqlite3.connect(root / 'checkpoints/pointwise.sqlite')
    assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
    scores = {(u, i): (s, n, y) for u, i, s, n, y in db.execute('SELECT user_id,ISIN,score,logit_no,logit_yes FROM scores')}
    failures = dict(db.execute('SELECT user_id,reason FROM fallbacks'))
    records = [json.loads(x) for x in (root / 'work/fill_july/inputs.jsonl').read_text().splitlines()]
    predictions = {}
    methods = set()
    with (root / 'outputs/predictions.csv').open() as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ['method', 'user_id', 'rank', 'ISIN']
        csv_rows = list(reader)
    assert len(csv_rows) == 5000
    for r in csv_rows:
        methods.add(r['method'])
        predictions.setdefault(r['user_id'], []).append((int(r['rank']), r['ISIN']))
    assert len(methods) == 1 and len(predictions) == 500
    requests = set()
    for row in records:
        uid = row['user_id']
        values = sorted(predictions[uid])
        assert [k for k, _ in values] == list(range(1, 11))
        actual = [i for _, i in values]
        assert actual[:len(row['prefix'])] == row['prefix']
        assert len(set(actual)) == 10 and set(actual) <= set(row['candidates'])
        if not row['slots'] or uid in failures:
            assert actual == row['candidates'][:10]
        else:
            tail = row['candidates'][len(row['prefix']):]
            requests.update((uid, i) for i in tail)
            for i in tail:
                s, n, y = scores[(uid, i)]
                assert math.isfinite(s) and s == y - n
            independent = row['prefix'] + sorted(tail, key=lambda i: (-scores[(uid, i)][0], row['candidates'].index(i)))[:row['slots']]
            assert actual == independent
    assert requests <= scores.keys()
    if not failures:
        assert len(scores) == len(requests) == 22001
    result = dict(csv_data_rows=5000, users=500, methods=sorted(methods), saved_scores=len(scores),
                  skipped=36, fallback=len(failures), fallback_reasons=failures,
                  locked_prefixes_verified=500, score_formula_verified=True,
                  stable_order_independently_verified=True, sqlite_integrity='ok',
                  predictions_sha256=run.sha(root / 'outputs/predictions.csv'))
    run.save(root / 'outputs/verification.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['recovery', 'final'])
    args = parser.parse_args()
    recovery() if args.mode == 'recovery' else final()
