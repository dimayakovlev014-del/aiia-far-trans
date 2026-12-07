"""Prepare fixed recency/item-CF inputs, serve Top-10, and score dev-only runs."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
from time import perf_counter

from development import CONFIG, WORK, co_buys, fill, item_neighbors, read_json
from development import recommend, score, sha, starter, verify_package, write_json


ROOT = WORK.parent
MODEL = ROOT / 'session2/configs/model.json'
DECODING = ROOT / 'session2/configs/decoding.json'
POOL = 'latest_buy_item_cf'
INSTRUCTION = (
    'Predict the next asset purchases using the past purchases and candidate attributes. '
    'The locked items are already selected. Choose exactly {slots} different aliases '
    'from candidates, best first. Return only a JSON array of alias strings.'
)


def frozen_pool(path):
    grouped = defaultdict(list)
    with path.open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            if row['pool'] == POOL:
                grouped[row['user_id']].append((int(row['initial_rank']), row['ISIN'], int(row['locked'])))
    if not grouped:
        raise ValueError('Missing shared Latest Buy + item-CF candidate pool')
    return grouped


def prepare(args):
    official, official_users = verify_package(args.data_dir)
    config = read_json(CONFIG)
    if args.dev_sample:
        if not args.dev_candidate_pools:
            raise ValueError('Development requires the original candidate_pools.csv')
        original = frozen_pool(args.dev_candidate_pools)
        users = list(original)
        settings = config['datasets'][args.dev_sample]
        cutoff = settings['cutoff']
        if len(users) != settings['users'] or set(users) & official_users:
            raise ValueError('Incorrect development cohort')
    else:
        if args.dev_candidate_pools:
            raise ValueError('Development candidates require --dev-sample')
        original = None
        users = (WORK / 'package/FAR_Trans_AVITO_Final' / official['users_file']).read_text().splitlines()
        cutoff = official['cutoff']

    start = perf_counter()
    assets, profiles, history, truth, _, _ = starter.load_data(args.data_dir, cutoff, 0)
    if truth or any(uid not in profiles or not history.get(uid) for uid in users):
        raise ValueError('Unknown or non-warm user in inputs')
    events = starter.scan_recent_events(args.data_dir, cutoff, assets)
    frequency, pair_counts = co_buys(history)
    cosine, _ = item_neighbors(frequency, pair_counts, config['association_shrinkage'])
    pop = starter.popularity_scores(history, assets)
    features = {isin: starter.tokens(asset) for isin, asset in assets.items()}
    fit_seconds = perf_counter() - start
    args.output_dir.mkdir(parents=True, exist_ok=False)
    path = args.output_dir / 'inputs.jsonl'
    with path.open('w', encoding='utf-8') as stream:
        for uid in users:
            counts = history[uid]
            last_buy = {}
            for date, isin, kind in events.get(uid, ()):
                if kind == 'Buy':
                    last_buy[isin] = max(last_buy.get(isin, ''), date)
            if set(last_buy) != set(counts):
                raise ValueError('Recency records and Buy history disagree')
            recent = sorted(last_buy, key=lambda isin: (-int(last_buy[isin].replace('-', '')), isin))
            prefix = recent[:10]
            candidates = fill(prefix, recommend(counts, cosine, pop), config['candidate_count'])
            if original is not None:
                actual = [(rank, isin, int(rank <= len(prefix))) for rank, isin in enumerate(candidates, 1)]
                if original[uid] != actual:
                    raise ValueError('Rebuilt candidate pool differs from the frozen development order')
            tail = candidates[len(prefix):]
            alias_order = sorted(tail, key=lambda isin: (hashlib.sha256(isin.encode()).digest(), isin))
            aliases = {isin: f'A{index:02d}' for index, isin in enumerate(alias_order, 1)}
            slots = 10 - len(prefix)
            payload = {
                'recent_purchases': [[last_buy[i], counts[i], features[i]] for i in recent[:15]],
                'candidates': [[aliases[i], rank, features[i], pop[i]]
                               for rank, i in enumerate(tail, len(prefix) + 1)],
                'candidate_fields': ['alias', 'initial_rank', 'attributes', 'historical_distinct_buyers']
            }
            prompt = INSTRUCTION.format(slots=slots) + '\n' + json.dumps(payload, separators=(',', ':'))
            stream.write(json.dumps({
                'user_id': uid, 'prefix': prefix, 'candidates': candidates, 'slots': slots,
                'alias_to_isin': {alias: isin for isin, alias in aliases.items()},
                'prompt': prompt if slots else None,
            }) + '\n')
    write_json(args.output_dir / 'input_manifest.json', {
        'sample': args.dev_sample or 'official_avito', 'cutoff': cutoff, 'users': len(users),
        'fit_and_preparation_seconds': fit_seconds, 'total_preparation_seconds': perf_counter() - start,
        'source_data_sha256': official['source_sha256'], 'official_users_sha256': official['users_sha256'],
        'development_pool_sha256': sha(args.dev_candidate_pools) if args.dev_candidate_pools else None,
        'config_sha256': sha(CONFIG), 'source_sha256': sha(Path(__file__)),
        'ordered_inputs_sha256': sha(path),
    })
    print(f'Prepared {len(users)} fixed pools and matched controls at {cutoff}.')


def parse_response(text, aliases, slots):
    fenced = re.fullmatch(r'\s*```(?:json)?\s*(\[.*\])\s*```\s*', text, re.DOTALL | re.IGNORECASE)
    result = json.loads(fenced.group(1) if fenced else text)
    if (not isinstance(result, list) or len(result) != slots or any(
            not isinstance(alias, str) or alias not in aliases for alias in result
    ) or len(set(result)) != slots):
        raise ValueError('Expected exactly the requested number of distinct allowed aliases')
    return [aliases[alias] for alias in result], bool(fenced)


def serve(args):
    manifest = read_json(args.inputs.parent / 'input_manifest.json')
    if sha(args.inputs) != manifest['ordered_inputs_sha256']:
        raise ValueError('Input hash mismatch')
    inputs = [json.loads(line) for line in args.inputs.read_text().splitlines()]
    if len(inputs) != manifest['users']:
        raise ValueError('Input cohort size does not match its manifest')
    if args.limit and manifest['sample'] == 'official_avito':
        raise ValueError('Official serving requires all users')
    if args.limit:
        inputs = inputs[:args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    worker = None
    counts = dict(users=len(inputs), valid=0, fallback=0, skipped=0, repairs=0, calls=0, generated=0)
    start = perf_counter()
    methods = {name: {} for name in (
        'latest_buy_item_cf_fill', 'latest_buy_item_cf_qwen_fill'
    )}
    try:
        if args.mode == 'qwen':
            sys.path.insert(0, str(ROOT / 'session2/src'))
            from run_inference import Worker
            worker = Worker(args.output_dir, read_json(DECODING))
            write_json(args.output_dir / 'backend.json', worker.ready['backend'])
        with (args.output_dir / 'responses.jsonl').open('w', encoding='utf-8') as stream:
            for count, row in enumerate(inputs, 1):
                uid = row['user_id']
                control = row['candidates'][:10]
                methods['latest_buy_item_cf_fill'][uid] = control
                if not worker:
                    continue
                result, response, error, repaired = control, None, None, False
                if row['slots'] == 0:
                    counts['skipped'] += 1
                else:
                    response = worker.request({'prompt': row['prompt']})
                    counts['calls'] += 1
                    if response['status'] == 'generated':
                        counts['generated'] += 1
                    try:
                        if response['status'] != 'generated':
                            raise ValueError(response['status'])
                        if response['user_prompt_sha256'] != hashlib.sha256(row['prompt'].encode()).hexdigest():
                            raise RuntimeError('Worker output belongs to a different prompt')
                        tail, repaired = parse_response(response['text'], row['alias_to_isin'], row['slots'])
                        result = row['prefix'] + tail
                        counts['valid'] += 1
                        counts['repairs'] += int(repaired)
                    except ValueError as exc:
                        error = str(exc)
                        counts['fallback'] += 1
                starter.validate_ranking(result, row['candidates'])
                methods['latest_buy_item_cf_qwen_fill'][uid] = result
                stream.write(json.dumps({
                    'user_id': uid, 'ranking': result, 'response': response,
                    'failure': error, 'parser_repair': repaired,
                }) + '\n')
                stream.flush()
                if count % 10 == 0:
                    print(f'Served {count}/{len(inputs)}', flush=True)
    finally:
        if worker:
            worker.close()
    counts['elapsed_seconds'] = perf_counter() - start
    counts['input_sha256'] = manifest['ordered_inputs_sha256']
    counts['sample'] = manifest['sample']
    counts['mode'] = args.mode
    if worker:
        counts['model'] = read_json(MODEL)
        counts['decoding_sha256'] = sha(DECODING)
    if manifest['sample'] != 'official_avito':
        settings = read_json(CONFIG)['datasets'][manifest['sample']]
        _, _, _, truth, _, _ = starter.load_data(args.data_dir, settings['cutoff'], settings['horizon_days'])
        counts['development_metrics'] = {
            name: score(rankings, list(rankings), truth) for name, rankings in methods.items() if rankings
        }
        if worker:
            left, right = methods.values()
            delta = [starter.ndcg10(right[uid], truth.get(uid, set())) -
                     starter.ndcg10(left[uid], truth.get(uid, set())) for uid in left]
            counts['paired_development'] = dict(
                changed=sum(left[uid] != right[uid] for uid in left),
                wins=sum(value > 0 for value in delta), losses=sum(value < 0 for value in delta),
                mean_delta=sum(delta)/len(delta)
            )
    method = 'latest_buy_item_cf_qwen_fill' if worker else 'latest_buy_item_cf_fill'
    with (args.output_dir / 'predictions.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('method', 'user_id', 'rank', 'ISIN'))
        for uid, ranking in methods[method].items():
            writer.writerows((method, uid, i, isin) for i, isin in enumerate(ranking, 1))
    write_json(args.output_dir / 'summary.json', counts)
    print(json.dumps(counts, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep, run = commands.add_parser('prepare'), commands.add_parser('serve')
    for command in (prep, run):
        command.add_argument('--data-dir', required=True, type=Path)
        command.add_argument('--output-dir', required=True, type=Path)
    prep.add_argument('--dev-sample', choices=read_json(CONFIG)['datasets'])
    prep.add_argument('--dev-candidate-pools', type=Path)
    run.add_argument('--inputs', required=True, type=Path)
    run.add_argument('--mode', choices=('classical', 'qwen'), required=True)
    run.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args)
    else:
        if args.limit < 0:
            parser.error('--limit must be non-negative')
        serve(args)


if __name__ == '__main__':
    main()
