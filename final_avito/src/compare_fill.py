"""Score a team member's development CSV against the frozen item-CF control."""

import argparse
import json
from pathlib import Path

from development import CONFIG, read_json, score, sha, starter, verify_package, write_json
from avito_final_evaluate import predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = read_json(args.inputs.parent / 'input_manifest.json')
    if sha(args.inputs) != manifest['ordered_inputs_sha256']:
        raise ValueError('Frozen inputs changed')
    config = read_json(CONFIG)
    if manifest['sample'] not in config['datasets']:
        raise ValueError('Use the instructor evaluator for final scoring')
    settings = config['datasets'][manifest['sample']]
    _, official_users = verify_package(args.data_dir)
    assets, _, history, truth, _, _ = starter.load_data(
        args.data_dir, settings['cutoff'], settings['horizon_days']
    )
    inputs = [json.loads(line) for line in args.inputs.read_text().splitlines()]
    users = [row['user_id'] for row in inputs]
    if len(users) != len(set(users)) or len(users) != settings['users'] or set(users) & official_users:
        raise ValueError('Development comparison requires the complete frozen cohort')

    method, submitted = predictions(args.predictions, set(users), assets, 10, None)
    control = {}
    evaluated = {}
    for row in inputs:
        uid = row['user_id']
        ranking = [submitted[uid][index] for index in range(1, 11)]
        if ranking[:len(row['prefix'])] != row['prefix']:
            raise ValueError('Ranking changed the locked prefix')
        if not set(ranking) <= set(row['candidates']):
            raise ValueError('Ranking added an asset outside the frozen candidate pool')
        control[uid], evaluated[uid] = row['candidates'][:10], ranking

    def metrics(ids):
        return {'initial_order': score(control, ids, truth), 'evaluated': score(evaluated, ids, truth)}

    deltas = [starter.ndcg10(evaluated[u], truth.get(u, set())) -
              starter.ndcg10(control[u], truth.get(u, set())) for u in users]
    short = [u for u in users if len(history[u]) <= config['short_history_distinct_assets_max']]
    result = {
        'scope': 'development only',
        'sample': manifest['sample'],
        'method': method,
        'input_sha256': manifest['ordered_inputs_sha256'],
        'predictions_sha256': sha(args.predictions),
        'all_users': metrics(users),
        'short_history': metrics(short),
        'paired': {
            'mean_delta': sum(deltas) / len(users),
            'changed_lists': sum(control[u] != evaluated[u] for u in users),
            'wins': sum(diff > 0 for diff in deltas),
            'losses': sum(diff < 0 for diff in deltas),
        },
    }
    if args.output.exists():
        raise FileExistsError(args.output)
    write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
