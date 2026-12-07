"""Run classical comparisons on fixed development samples strictly before AVITO final."""

import argparse
from collections import Counter
import csv
from datetime import date, timedelta
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import platform
import sys
from time import perf_counter


WORK = Path(__file__).resolve().parents[1]
PACKAGE = WORK / 'package' / 'FAR_Trans_AVITO_Final'
CONFIG = WORK / 'configs' / 'development.json'
sys.path.insert(0, str(PACKAGE))
from far_trans_starter import starter


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def verify_package(data_dir):
    protocol_path = PACKAGE / 'protocol.json'
    protocol = read_json(protocol_path)
    users_file = PACKAGE / protocol['users_file']
    if sha(users_file) != protocol['users_sha256']:
        raise ValueError('Official list hash mismatch')
    official_users = set(users_file.read_text(encoding='utf-8').splitlines())
    if len(official_users) != protocol['users']:
        raise ValueError('Unexpected number of official user IDs')
    for filename, expected in protocol['source_sha256'].items():
        if sha(data_dir / filename) != expected:
            raise ValueError(f'Source hash mismatch: {filename}')
    return protocol, official_users


def co_buys(history):
    """Count distinct historic buyers and unordered same-customer item pairs."""
    frequency, pair_counts = Counter(), Counter()
    for counts in history.values():
        ids = sorted(counts)
        frequency.update(ids)
        pair_counts.update(combinations(ids, 2))
    return frequency, pair_counts


def item_neighbors(frequency, pair_counts, shrinkage):
    cosine = {isin: {} for isin in frequency}
    association = {isin: {} for isin in frequency}
    for (left, right), shared in pair_counts.items():
        similarity = shared / math.sqrt(frequency[left] * frequency[right])
        cosine[left][right] = cosine[right][left] = similarity
        association[left][right] = shared / (frequency[left] + shrinkage)
        association[right][left] = shared / (frequency[right] + shrinkage)
    for isin in frequency:
        # Repeat purchases are eligible. The identity scores use the same formulas.
        cosine[isin][isin] = 1.0
        association[isin][isin] = frequency[isin] / (frequency[isin] + shrinkage)
    return cosine, association


def recommend(history, neighbors, popularity):
    scores = Counter()
    for bought in sorted(history):
        scores.update(neighbors.get(bought, {}))
    return sorted(popularity, key=lambda isin: (-scores[isin], -popularity[isin], isin))


def fill(prefix, candidates, k):
    seen = set(prefix)
    ranking = (list(prefix) + [isin for isin in candidates if isin not in seen])[:k]
    if len(ranking) != k or len(set(ranking)) != k:
        raise ValueError(f'Expected {k} distinct eligible recommendations')
    return ranking


def score(rankings, users, truth):
    return starter.aggregate([
        dict(relevant_count=len(truth.get(uid, ())), ndcg_at_10=starter.ndcg10(
            rankings[uid], truth.get(uid, set())))
        for uid in users
    ])


def coverage(rankings, users, truth):
    labelled = [uid for uid in users if truth.get(uid)]
    retrieved = {uid: len(set(rankings[uid]).intersection(truth[uid])) for uid in labelled}
    positive_count = sum(len(truth[uid]) for uid in labelled)
    return {
        'nonempty_users': len(labelled),
        'users_with_retrieved_positive': sum(count > 0 for count in retrieved.values()),
        'retrieved_positives': sum(retrieved.values()),
        'total_positives': positive_count,
        'micro_recall_at_50': sum(retrieved.values()) / positive_count if positive_count else None
    }


def run_development(name, settings, config, official_cutoff, excluded_users, data_dir, out):
    cutoff = settings['cutoff']
    horizon = settings['horizon_days']
    end = date.fromisoformat(cutoff) + timedelta(days=horizon)
    if end > date.fromisoformat(official_cutoff):
        raise ValueError('Development labels overlap the official label window')

    start = perf_counter()
    assets, profiles, history, truth, loaded_end, excluded_rows = starter.load_data(data_dir, cutoff, horizon)
    users = sorted(
        (uid for uid in profiles if uid not in excluded_users and history.get(uid)),
        key=lambda uid: (hashlib.sha256((settings['hash_prefix'] + uid).encode()).digest(), uid)
    )[:settings['users']]
    if len(users) != settings['users'] or set(users) & excluded_users or end.isoformat() != loaded_end:
        raise ValueError('Development cohort/window failed its frozen contract')
    k = config['candidate_count']
    features = {isin: starter.tokens(asset) for isin, asset in assets.items()}
    pop = starter.popularity_scores(history, assets)
    events = starter.scan_recent_events(data_dir, cutoff, assets)
    loader_seconds = perf_counter() - start

    start = perf_counter()
    contexts, classical = starter.contexts_for(users, assets, profiles, history, features, pop, cutoff, k, False)
    recent = starter.recency_rankings(contexts, pop, events)
    classical_seconds = perf_counter() - start
    start = perf_counter()
    frequency, pair_counts = co_buys(history)
    cosine, association = item_neighbors(frequency, pair_counts, config['association_shrinkage'])
    fit_seconds = perf_counter() - start

    start = perf_counter()
    methods = {}
    pools = {}
    locked = {}
    for uid in users:
        cbf = [asset['id'] for asset in contexts[uid]['candidate_assets']]
        if cbf[:10] != classical[uid]['cbf']:
            raise ValueError('CBF Top-50 and original CBF Top-10 disagree')
        cf = recommend(history[uid], cosine, pop)
        rules = recommend(history[uid], association, pop)
        # The first min(10, distinct buys) slots are exactly the teacher's Latest Buy.
        prefix = recent[uid]['latest_buy'][:min(10, len(history[uid]))]
        if set(prefix) - history[uid].keys():
            raise ValueError('Latest Buy prefix contains a non-historical asset')
        locked[uid] = len(prefix)
        methods[uid] = {
            **classical[uid],
            **recent[uid],
            'item_cf': cf[:10],
            'association': rules[:10],
            'latest_buy_cbf_fill': fill(prefix, cbf, 10),
            'latest_buy_item_cf_fill': fill(prefix, cf, 10),
            'latest_buy_association_fill': fill(prefix, rules, 10)
        }
        pools[uid] = {
            'cbf': cbf,
            'item_cf': cf[:k],
            'association': rules[:k],
            'latest_buy_cbf': fill(prefix, cbf, k),
            'latest_buy_item_cf': fill(prefix, cf, k),
            'latest_buy_association': fill(prefix, rules, k)
        }
        for ranking in methods[uid].values():
            starter.validate_ranking(ranking, assets)
        for pool in pools[uid].values():
            if len(pool) != k or len(set(pool)) != k or set(pool) - assets.keys():
                raise ValueError('Invalid candidate pool')
    additional_seconds = perf_counter() - start

    short = [uid for uid in users if len(history[uid]) <= config['short_history_distinct_assets_max']]
    fill_oracle = {}
    for uid in users:
        available = pools[uid]['latest_buy_item_cf']
        prefix = available[:locked[uid]]
        tail = available[locked[uid]:]
        relevant = truth.get(uid, set())
        # Use labels only for this post-ranking upper-bound diagnostic.
        fill_oracle[uid] = (prefix + sorted(tail, key=lambda isin: isin not in relevant))[:10]
    result = {
        'scope': 'development only; official outcomes not evaluated',
        'sample': name,
        'cutoff': cutoff,
        'end_exclusive': loaded_end,
        'eligible_assets': len(assets),
        'repeat_purchases_allowed': True,
        'user_order_sha256': hashlib.sha256(('\n'.join(users) + '\n').encode()).hexdigest(),
        'excluded_rows': excluded_rows,
        'metrics': {
            method: score({uid: methods[uid][method] for uid in users}, users, truth)
            for method in methods[users[0]]
        },
        'short_history_metrics': {
            method: score({uid: methods[uid][method] for uid in users}, short, truth)
            for method in methods[users[0]]
        },
        'recall_at_50': {
            model: coverage({uid: pools[uid][model] for uid in users}, users, truth)
            for model in pools[users[0]]
        },
        'latest_buy_item_cf_fill_diagnostic': {
            'users_with_open_slots': sum(locked[uid] < 10 for uid in users),
            'nonempty_users_with_open_slots': sum(locked[uid] < 10 and bool(truth.get(uid)) for uid in users),
            'oracle_with_locked_prefix': score(fill_oracle, users, truth)
        },
        'seconds': {
            'data_preparation': loader_seconds,
            'classical_generation': classical_seconds,
            'co_buy_fit': fit_seconds,
            'additional_generation_and_validation': additional_seconds,
        }
    }
    out.mkdir()
    write_json(out / 'metrics.json', result)
    with (out / 'rankings.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('method', 'user_id', 'rank', 'ISIN'))
        for uid in users:
            for method, ranking in methods[uid].items():
                writer.writerows((method, uid, rank, isin) for rank, isin in enumerate(ranking, 1))
    with (out / 'candidate_pools.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('pool', 'user_id', 'initial_rank', 'ISIN', 'locked'))
        for uid in users:
            for pool_name, candidates in pools[uid].items():
                writer.writerows(
                    (pool_name, uid, rank, isin, int(pool_name.startswith('latest_buy_') and rank <= locked[uid]))
                    for rank, isin in enumerate(candidates, 1)
                )
    print(json.dumps(result, indent=2), flush=True)
    return users


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    config = read_json(CONFIG)
    protocol, official_users = verify_package(args.data_dir)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.output_dir / 'run_manifest.json', {
        'scope': config['scope'],
        'config': config,
        'config_sha256': sha(CONFIG),
        'starter_sha256': sha(PACKAGE / 'far_trans_starter' / 'starter.py'),
        'script_sha256': sha(Path(__file__)),
        'source_data_sha256': protocol['source_sha256'],
        'official_protocol_sha256': sha(PACKAGE / 'protocol.json'),
        'official_users_sha256': protocol['users_sha256'],
        'python_version': platform.python_version(),
        'platform': platform.platform()
    })
    seen = set(official_users)
    for name, settings in config['datasets'].items():
        users = run_development(
            name, settings, config, protocol['cutoff'], seen, args.data_dir, args.output_dir / name
        )
        seen.update(users)


if __name__ == '__main__':
    main()
