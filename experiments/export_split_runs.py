"""Export one descriptive row per stored optimizer run and held-out score."""
import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads((args.batch / 'manifest.json').read_text(encoding='utf-8'))
    rows = []
    for problem in plan['problems']:
        for split in plan['splits']:
            for seed in plan['optimizer_seeds_by_split'][str(split)]:
                folder = args.batch / problem / str(split) / str(seed)
                for method in plan['methods']:
                    run = json.loads((folder / (method + '.json')).read_text(encoding='utf-8'))
                    test = json.loads((folder / (method + '_test.json')).read_text(encoding='utf-8'))
                    info = test.get('split_info') or {}
                    rows.append(dict(problem=problem, split=split, seed=seed, method=method,
                                     evaluations=len(run['y']), validation_loss=test['validation_loss'],
                                     test_loss=test['test_loss'], elapsed_seconds=run.get('wall'),
                                     n_trainval=info.get('n_trainval', ''), n_test=info.get('n_test', '')))
    with args.output.open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(f'Exported {len(rows)} runs to {args.output}')


if __name__ == '__main__':
    main()
