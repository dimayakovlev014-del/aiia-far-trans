"""Check the official submission format against the frozen data without scoring."""

import argparse
from pathlib import Path

from development import PACKAGE, starter, verify_package
from avito_final_evaluate import predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--predictions', type=Path)
    args = parser.parse_args()
    protocol, users = verify_package(args.data_dir)

    # Zero days only here: the starter constructs the same cutoff eligibility
    # and history, with an empty label window. Final scoring uses all 60 days.
    assets, profiles, history, truth, cutoff, _ = starter.load_data(
        args.data_dir, protocol['cutoff'], 0
    )
    if (truth or cutoff != protocol['cutoff'] or len(assets) != protocol['eligible_assets']
            or any(uid not in profiles or not history.get(uid) for uid in users)):
        raise ValueError('Warm-user or asset eligibility does not match the official package')
    print(f'Package verified: {len(users)} warm users and {len(assets)} eligible assets.')
    if args.predictions:
        method, rankings = predictions(args.predictions, users, assets, protocol['k'], None)
        print(f'CSV verified: {method}, {len(rankings)} users, {len(rankings) * protocol["k"]} rows.')


if __name__ == '__main__':
    main()
