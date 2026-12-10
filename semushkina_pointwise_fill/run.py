"""Behavior-only HW3 pointwise scoring of the frozen team fill pool.

No labels are read here. Every scored batch commits atomically to SQLite.
Run from the project root; see --help and README.txt for reproduction.
"""
import argparse
from collections import Counter
import csv
from datetime import date
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import signal
import sqlite3
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE
sys.path.insert(0, str(ROOT / 'work/repo/final_avito/src'))
from development import starter, sha, verify_package, CONFIG

# Verbatim scoring wrapper from semushkina_hw3/experiment.py.
PREFIX = '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
SUFFIX = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'


def compact(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=False, separators=(',', ':'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def prepare(args):
    start = time.perf_counter()
    cfg = json.loads((HERE / 'config.json').read_text())
    manifest = json.loads(args.inputs.with_name('input_manifest.json').read_text())
    assert manifest['sample'] == 'july_holdout' and manifest['cutoff'] == cfg['cutoff']
    assert sha(args.inputs) == manifest['ordered_inputs_sha256'], 'Input hash mismatch'
    for filename, expected in manifest['source_data_sha256'].items():
        assert sha(args.data_dir / filename) == expected, filename
    protocol, official = verify_package(args.data_dir)
    assert protocol['users_sha256'] == manifest['official_users_sha256']
    assert sha(CONFIG) == manifest['config_sha256']
    assert sha(ROOT / 'work/repo/final_avito/src/fill_pipeline.py') == manifest['source_sha256']
    records = [json.loads(line) for line in args.inputs.read_text().splitlines()]
    users = [r['user_id'] for r in records]
    assert len(users) == len(set(users)) == manifest['users'] == 500
    assert not set(users) & official
    # horizon=0: neither future truth nor investor profiles reach prompt building.
    assets, profiles, history, truth, end, excluded = starter.load_data(args.data_dir, cfg['cutoff'], 0)
    del profiles
    assert not truth and end == cfg['cutoff']
    events = starter.scan_recent_events(args.data_dir, cfg['cutoff'], assets)
    popularity = starter.popularity_scores(history, assets)
    requests = []
    for row in records:
        uid, candidates, prefix = row['user_id'], row['candidates'], row['prefix']
        assert len(candidates) == len(set(candidates)) == 50
        assert set(candidates) <= assets.keys() and candidates[:len(prefix)] == prefix
        assert row['slots'] == 10 - len(prefix) and 0 <= row['slots'] <= 10
        buys = sorted((t, i) for t, i, kind in events[uid] if kind == 'Buy')
        counts = Counter(i for t, i in buys)
        assert counts == history[uid] and all(t < cfg['cutoff'] for t, i in buys)
        latest = {i: t for t, i in buys}
        expected_prefix = sorted(latest, key=lambda i: (-int(latest[i].replace('-', '')), i))[:10]
        assert prefix == expected_prefix
        if not row['slots']:
            continue
        # A single alias namespace links purchases to candidates without real ISINs.
        alias_order = sorted(set(counts) | set(candidates), key=lambda i: (hashlib.sha256(i.encode()).digest(), i))
        aliases = {i: f'A{k:02d}' for k, i in enumerate(alias_order, 1)}
        age = lambda t: (date.fromisoformat(cfg['cutoff']) - date.fromisoformat(t)).days
        top = sorted(counts, key=lambda i: (-counts[i], age(latest[i]), aliases[i]))[:cfg['history_top_assets']]
        query = dict(cutoff_exclusive=cfg['cutoff'], repeat_purchases_allowed=True,
                     distinct_bought=len(counts), total_buys=sum(counts.values()),
                     history_columns=['alias', 'buy_count', 'age_days', 'attributes'],
                     history=[[aliases[i], counts[i], age(latest[i]), starter.tokens(assets[i])] for i in top],
                     recent_buys=[[aliases[i], age(t)] for t, i in buys[-cfg['recent_buys']:]],
                     locked_aliases=[aliases[i] for i in prefix], open_slots=row['slots'])
        # Verify the supplied team attributes/popularity, without passing its listwise instruction.
        payload = json.loads(row['prompt'].split('\n', 1)[1])
        supplied = {row['alias_to_isin'][a]: (rank, attrs, pop)
                    for a, rank, attrs, pop in payload['candidates']}
        assert set(supplied) == set(candidates[len(prefix):])
        for rank, isin in enumerate(candidates[len(prefix):], len(prefix) + 1):
            attrs = starter.tokens(assets[isin])
            assert supplied[isin] == (rank, attrs, popularity[isin])
            fields = dict(x.split('=', 1) for x in attrs)
            doc = dict(alias=aliases[isin], original_rank=rank,
                       buy_count=counts[isin], last_buy_age_days=age(latest[isin]) if isin in latest else None,
                       distinct_buyers=popularity[isin],
                       asset_type=fields.get('assetCategory', 'unknown'),
                       asset_subtype=fields.get('assetSubCategory', 'unknown'),
                       sector=fields.get('sector', 'unknown'),
                       industry=fields.get('industry', 'unknown'),
                       market=fields.get('marketID', 'unknown'))
            text = PREFIX + '<Instruct>: ' + cfg['instruction'] + '\n<Query>: ' + compact(query) + '\n<Document>: ' + compact(doc) + SUFFIX
            assert not any(i in text for i in aliases)
            requests.append(dict(user_id=uid, ISIN=isin, rank=rank, prompt=text,
                                 prompt_sha256=hashlib.sha256(text.encode()).hexdigest()))
    assert sum(r['slots'] > 0 for r in records) == 464
    assert len(requests) == 22001 and sum(r['slots'] == 0 for r in records) == 36
    model_files = {p.name: sha(p) for p in sorted(args.model_dir.iterdir()) if p.is_file()}
    versions = {k: importlib.metadata.version(k) for k in ('torch', 'transformers', 'tokenizers', 'numpy')}
    identity = dict(input_sha256=sha(args.inputs), input_manifest_sha256=sha(args.inputs.with_name('input_manifest.json')),
                    config=cfg, source_sha256=sha(Path(__file__)), model_files_sha256=model_files,
                    requests_sha256=digest(requests), versions=versions)
    return cfg, records, requests, identity, time.perf_counter() - start


def connect(path, identity):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA synchronous=FULL')
    assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
    db.executescript('''
      CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS batches (id INTEGER PRIMARY KEY, phase TEXT NOT NULL, seconds REAL NOT NULL, pairs INTEGER NOT NULL);
      CREATE TABLE IF NOT EXISTS scores (user_id TEXT NOT NULL, ISIN TEXT NOT NULL, original_rank INTEGER NOT NULL,
        score REAL NOT NULL, logit_no REAL NOT NULL, logit_yes REAL NOT NULL, prompt_sha256 TEXT NOT NULL,
        tokens INTEGER NOT NULL, batch_id INTEGER NOT NULL REFERENCES batches(id), PRIMARY KEY(user_id, ISIN));
      CREATE TABLE IF NOT EXISTS fallbacks (user_id TEXT PRIMARY KEY, reason TEXT NOT NULL);
    ''')
    prior = db.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()
    if prior:
        assert json.loads(prior[0]) == identity, 'Incompatible checkpoint: input/model/settings/code/runtime changed'
    else:
        with db:
            db.execute('INSERT INTO metadata VALUES (?,?)', ('identity', compact(identity)))
    return db


def ranking(row, scores, failures):
    uid = row['user_id']
    if not row['slots'] or uid in failures:
        return row['candidates'][:10]
    tail = row['candidates'][len(row['prefix']):]
    assert all((uid, i) in scores for i in tail), 'Incomplete user'
    # Python's stable sort retains frozen order for exact score ties.
    return row['prefix'] + sorted(tail, key=lambda i: -scores[(uid, i)])[:row['slots']]


def export(records, db, path, partial=False):
    scores = {(u, i): s for u, i, s in db.execute('SELECT user_id,ISIN,score FROM scores')}
    failures = dict(db.execute('SELECT user_id,reason FROM fallbacks'))
    count = 0
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['method', 'user_id', 'rank', 'ISIN'])
        for row in records:
            try:
                result = ranking(row, scores, failures)
            except AssertionError:
                if partial:
                    continue
                raise
            assert len(result) == len(set(result)) == 10
            assert result[:len(row['prefix'])] == row['prefix'] and set(result) <= set(row['candidates'])
            writer.writerows(('latest_buy_item_cf_pointwise_fill', row['user_id'], k, i) for k, i in enumerate(result, 1))
            count += 1
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    if not partial:
        assert count == 500
    return count


def run(args):
    start = time.perf_counter()
    cfg, records, requests, identity, prep_seconds = prepare(args)
    lock = args.checkpoint.with_suffix('.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    db = connect(args.checkpoint, identity)
    done = {(u, i): (s, h) for u, i, s, h in db.execute('SELECT user_id,ISIN,score,prompt_sha256 FROM scores')}
    failures = dict(db.execute('SELECT user_id,reason FROM fallbacks'))
    for r in requests:
        if (r['user_id'], r['ISIN']) in done:
            assert done[(r['user_id'], r['ISIN'])][1] == r['prompt_sha256']
    active = [r['user_id'] for r in records if r['slots']]
    selected = set(active[:3] if args.phase == 'smoke' else active)
    pending = [r for r in requests if r['user_id'] in selected and r['user_id'] not in failures and (r['user_id'], r['ISIN']) not in done]
    print(f'RESUME saved={len(done)}/22001 skipped_saved={sum((r["user_id"], r["ISIN"]) in done for r in requests if r["user_id"] in selected)} pending={len(pending)} phase={args.phase}', flush=True)
    if args.phase == 'full':
        smoke = json.loads((HERE / 'smoke.json').read_text())
        assert smoke['identity_hash'] == digest(identity) and smoke['scored_users'] == 3
        recovery = json.loads((HERE / 'recovery_verified.json').read_text())
        assert recovery['identity_hash'] == digest(identity) and recovery['resumed_saved_pairs'] > 0
    import torch
    import transformers
    backend = dict(torch=torch.__version__, transformers=transformers.__version__,
                   python=platform.python_version(), platform=platform.platform(), device=cfg['device'],
                   dtype=cfg['dtype'], attn_implementation=cfg['attn_implementation'])
    assert cfg['device'] in ('mps', 'cuda')
    if pending:
        if cfg['device'] == 'mps':
            assert torch.backends.mps.is_available(), 'MPS unavailable; do not silently substitute CPU'
        else:
            assert torch.cuda.is_available()
        torch.set_num_threads(cfg['threads'])
        torch.manual_seed(cfg['seed'])
        from transformers import AutoTokenizer, AutoModelForCausalLM
        tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, padding_side='left')
        encoded = tokenizer([r['prompt'] for r in requests], add_special_tokens=False, truncation=False)['input_ids']
        tokens = {(r['user_id'], r['ISIN']): ids for r, ids in zip(requests, encoded)}
        maximum = max(map(len, encoded))
        assert maximum <= cfg['max_length'], f'No truncation allowed: {maximum} > {cfg["max_length"]}'
        no, yes = [tokenizer.convert_tokens_to_ids(t) for t in ('no', 'yes')]
        assert tokenizer.encode('yes', add_special_tokens=False) == [yes]
        assert tokenizer.encode('no', add_special_tokens=False) == [no] and yes != no
        backend.update(yes_token_id=yes, no_token_id=no, min_tokens=min(map(len, encoded)), max_tokens=maximum)
        begin = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(args.model_dir, torch_dtype=torch.float16,
                  attn_implementation=cfg['attn_implementation'], local_files_only=True).to(cfg['device']).eval()
        sync = torch.mps.synchronize if cfg['device'] == 'mps' else torch.cuda.synchronize
        sync()
        backend['model_load_seconds'] = time.perf_counter() - begin
        print(f'BACKEND {compact(backend)}', flush=True)
        stop = [False]
        signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
        signal.signal(signal.SIGINT, lambda *_: stop.__setitem__(0, True))
        scored_batches = 0
        for offset in range(0, len(pending), cfg['batch_size']):
            batch = pending[offset:offset + cfg['batch_size']]
            batch = [r for r in batch if r['user_id'] not in failures]
            if not batch:
                continue
            inputs = tokenizer.pad({'input_ids': [tokens[(r['user_id'], r['ISIN'])] for r in batch]}, padding=True, return_tensors='pt')
            inputs = {k: v.to(cfg['device']) for k, v in inputs.items()}
            sync()
            begin = time.perf_counter()
            # Runtime/device/OOM errors are systemic: abort, retain earlier transactions.
            with torch.inference_mode():
                logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, :]
                values = logits[:, [no, yes]].float().cpu().tolist()
            sync()
            seconds = time.perf_counter() - begin
            saved = []
            invalid = {}
            for r, (negative, positive) in zip(batch, values):
                if not all(math.isfinite(x) for x in (negative, positive, positive - negative)):
                    invalid[r['user_id']] = f'Nonfinite logits at {r["ISIN"]}'
                else:
                    saved.append((r, negative, positive))
            # A whole invalid batch is a model/backend failure, not many user fallbacks.
            if invalid and len(invalid) == len({r['user_id'] for r in batch}):
                raise RuntimeError(f'Systemic nonfinite batch: {invalid}')
            with db:
                cursor = db.execute('INSERT INTO batches(phase,seconds,pairs) VALUES (?,?,?)', (args.phase, seconds, len(saved)))
                batch_id = cursor.lastrowid
                for uid, reason in invalid.items():
                    db.execute('INSERT OR REPLACE INTO fallbacks VALUES (?,?)', (uid, reason))
                for r, negative, positive in saved:
                    db.execute('INSERT INTO scores VALUES (?,?,?,?,?,?,?,?,?)',
                         (r['user_id'], r['ISIN'], r['rank'], positive - negative, negative, positive,
                          r['prompt_sha256'], len(tokens[(r['user_id'], r['ISIN'])]), batch_id))
            # Only committed rows count toward progress.
            for r, negative, positive in saved:
                done[(r['user_id'], r['ISIN'])] = (positive - negative, r['prompt_sha256'])
            failures.update(invalid)
            scored_batches += 1
            completed = sum(not r['slots'] or r['user_id'] in failures or all((r['user_id'], i) in done for i in r['candidates'][len(r['prefix']):]) for r in records)
            print(f'COMMIT batch={batch_id} users={completed}/500 saved={len(done)}/22001 seconds={seconds:.3f}', flush=True)
            if stop[0] or args.stop_after_batches and scored_batches >= args.stop_after_batches:
                print('STOP after durable batch; restart the identical command to reuse saved pairs.', flush=True)
                return
    scored_users = sum(all((u, r['ISIN']) in done for r in requests if r['user_id'] == u) for u in selected if u not in failures)
    rows_saved = db.execute('SELECT count(*) FROM scores').fetchone()[0]
    inference_seconds, batch_count = db.execute('SELECT coalesce(sum(seconds),0),count(*) FROM batches').fetchone()
    summary = dict(identity_hash=digest(identity), preparation_seconds=prep_seconds,
                   invocation_wall_seconds=time.perf_counter() - start, backend=backend,
                   saved_pairs=rows_saved, scored_users=scored_users, batches=batch_count,
                   inference_seconds=inference_seconds, fallback=len(failures), fallback_reasons=failures,
                   skipped=36, config=cfg)
    if args.phase == 'smoke':
        summary['projected_full_inference_seconds'] = inference_seconds / rows_saved * 22001
        assert scored_users == 3
        summary['csv_users'] = export(records, db, HERE / 'smoke_predictions.csv', partial=True)
        save(HERE / 'smoke.json', summary)
    else:
        summary['csv_users'] = export(records, db, ROOT / 'outputs/predictions.csv')
        summary['integrity_check'] = db.execute('PRAGMA integrity_check').fetchone()[0]
        assert summary['integrity_check'] == 'ok'
        save(ROOT / 'outputs/run_summary.json', summary)
    print('SUMMARY ' + compact(summary), flush=True)
    db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    db.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['smoke', 'full'], required=True)
    parser.add_argument('--inputs', type=Path, default=ROOT / 'work/fill_july/inputs.jsonl')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'work/FAR-Trans')
    parser.add_argument('--model-dir', type=Path, default=ROOT / 'work/model')
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'checkpoints/pointwise.sqlite')
    parser.add_argument('--stop-after-batches', type=int, default=0, help='Controlled durable stop, operational flag; does not change score identity')
    run(parser.parse_args())
