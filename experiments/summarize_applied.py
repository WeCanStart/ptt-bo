"""Summarize a completed applied batch by problem and method, without pooled p-values."""
import argparse
import csv
import json
import statistics
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('batch', type=Path)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    plan = json.loads((args.batch / 'manifest.json').read_text(encoding='utf-8'))
    rows, missing = [], []
    groups = [(p, m) for p in plan['problems'] for m in plan['methods']]
    groups += [('olympus_' + p, m) for p in plan['pools'] for m in plan['pool_methods']]
    for problem, method in groups:
        for seed in plan['seeds']:
            path = args.batch / problem / str(seed) / (method + '.json')
            if not path.exists():
                missing.append(str(path))
                continue
            r = json.loads(path.read_text(encoding='utf-8'))
            testpath = path.with_name(method + '_test.json')
            if problem in ('lasso_diabetes', 'lasso_breast', 'hgb_breast', 'hgb_digits', 'pendulum',
                           'lassobench_diabetes', 'lassobench_breast') and not testpath.exists():
                missing.append(str(testpath))
                continue
            test = json.loads(testpath.read_text(encoding='utf-8'))['test_loss'] if testpath.exists() else ''
            rows.append(dict(problem=problem, method=method, seed=seed, n_evals=len(r['y']),
                             best_validation=min(r['y']), heldout_loss=test,
                             seconds=r.get('wall', sum(r['t']))))
    if missing:
        raise SystemExit('Missing runs; no summary created:\n' + '\n'.join(missing))
    args.output.mkdir(parents=True, exist_ok=True)
    per_run = args.output / 'per_run.csv'
    summary = args.output / 'summary.csv'
    if per_run.exists() or summary.exists():
        raise FileExistsError('summary output already exists')
    with per_run.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    with summary.open('x', encoding='utf-8', newline='') as f:
        fields = ['problem', 'method', 'n_runs', 'median_best_validation', 'median_heldout_loss', 'median_seconds']
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for problem, method in groups:
            subset = [r for r in rows if r['problem'] == problem and r['method'] == method]
            heldout = [r['heldout_loss'] for r in subset if r['heldout_loss'] != '']
            writer.writerow(dict(problem=problem, method=method, n_runs=len(subset),
                                 median_best_validation=statistics.median(r['best_validation'] for r in subset),
                                 median_heldout_loss=statistics.median(heldout) if heldout else '',
                                 median_seconds=statistics.median(r['seconds'] for r in subset)))
    print(f'Wrote {len(rows)} runs to {per_run} and {summary}')


if __name__ == '__main__':
    main()
