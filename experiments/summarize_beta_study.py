"""Descriptive paired held-out loss and runtime summary for a split study."""
import argparse
import json
from pathlib import Path
import statistics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('batch', type=Path)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    plan = json.loads((a.batch / 'manifest.json').read_text(encoding='utf-8'))
    rows = []
    for problem in plan['problems']:
        split_values = {method: [] for method in plan['methods']}
        times = {method: [] for method in plan['methods']}
        for split in plan['splits']:
            groups = {method: [] for method in plan['methods']}
            for seed in plan['optimizer_seeds_by_split'][str(split)]:
                folder = a.batch / problem / str(split) / str(seed)
                for method in plan['methods']:
                    record = json.loads((folder / (method + '.json')).read_text(encoding='utf-8'))
                    test = json.loads((folder / (method + '_test.json')).read_text(encoding='utf-8'))
                    groups[method].append(float(test['test_loss']))
                    times[method].append(sum(record['t']))
            for method in plan['methods']:
                split_values[method].append(statistics.mean(groups[method]))
        reference = split_values['tt_tr']
        for method in plan['methods']:
            vals = split_values[method]
            rows.append(dict(problem=problem, method=method,
                             mean_test_loss=statistics.mean(vals),
                             median_step_seconds=statistics.median(times[method]),
                             better_splits=sum(a < b for a, b in zip(vals, reference)),
                             worse_splits=sum(a > b for a, b in zip(vals, reference)),
                             equal_splits=sum(a == b for a, b in zip(vals, reference))))
    with a.output.open('x', encoding='utf-8') as f:
        json.dump(rows, f, indent=2, allow_nan=False)
        f.write('\n')
    print(f'Saved {len(rows)} descriptive summaries.')


if __name__ == '__main__':
    main()
