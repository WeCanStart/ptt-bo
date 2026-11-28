"""Summarize exploratory prefix tests and held-out surrogate predictions."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
from scipy import stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads((args.batch / 'manifest.json').read_text(encoding='utf-8'))
    if plan['kind'] != 'exploratory_early_budget_and_surrogate' or plan['limit_units'] is not None:
        raise ValueError('complete non-smoke analysis required')
    original = plan['original']
    rows, scores, diagnostics, fit_failures = [], [], [], []
    for problem in original['problems']:
        per_comparison = {(n, m): [] for n in plan['budgets']
                          for m in original['methods'] if m != 'tt_tr'}
        split_ratios = []
        metrics_by_budget = {(n, m, metric): [] for n in plan['surrogate_train']
                             for m in ('ptt', 'gp')
                             for metric in ('rmse', 'coverage95', 'interval_width95')}
        for split in original['splits']:
            records = []
            for seed in original['optimizer_seeds_by_split'][str(split)]:
                path = args.batch / problem / str(split) / (str(seed) + '.json')
                r = json.loads(path.read_text(encoding='utf-8'))
                if (r['problem'], r['split'], r['seed']) != (problem, split, seed):
                    raise ValueError('invalid result identity: ' + str(path))
                records.append(r)
            if len({json.dumps(r['split_info'], sort_keys=True) for r in records}) != 1:
                raise ValueError('different partitions within split')
            info = records[0]['split_info']
            split_ratios.append(info['n_test'] / info['n_trainval'])
            for budget in plan['budgets']:
                values = {m: statistics.mean(r['scores'][m][str(budget)]['test_loss'] for r in records)
                          for m in original['methods']}
                if not all(math.isfinite(v) for v in values.values()):
                    raise ValueError('nonfinite score')
                rows.append(dict(problem=problem, split=split, budget=budget, **values))
                for m in original['methods']:
                    if m != 'tt_tr':
                        per_comparison[budget, m].append(values['tt_tr'] - values[m])
            for budget in plan['surrogate_train']:
                for method in ('ptt', 'gp'):
                    for metric in ('rmse', 'coverage95', 'interval_width95'):
                        value = statistics.mean(r['diagnostics'][f'{method}_{budget}'][metric] for r in records)
                        if not math.isfinite(value):
                            raise ValueError('nonfinite surrogate metric')
                        metrics_by_budget[budget, method, metric].append(value)
                    for r in records:
                        error = r['diagnostics'][f'{method}_{budget}']['fit_error']
                        if error:
                            fit_failures.append(dict(problem=problem, split=split, seed=r['seed'],
                                                     budget=budget, method=method, error=error))
        n = len(original['splits'])
        factor = 1 / n + statistics.mean(split_ratios)
        critical = stats.t.ppf(.975, n - 1)
        for (budget, method), diffs in per_comparison.items():
            mean, sd = statistics.mean(diffs), statistics.stdev(diffs)
            se = math.sqrt(factor) * sd
            p = float(2 * stats.t.sf(abs(mean / se), n - 1)) if se else None
            scores.append(dict(problem=problem, budget=budget, comparison='tt_tr minus ' + method,
                               mean_difference=mean, split_sd=sd, corrected_se=se,
                               ci95_uncorrected=[mean - critical * se, mean + critical * se] if se else [None, None],
                               p_uncorrected=p, p_holm=None))
        for (budget, method, metric), vals in metrics_by_budget.items():
            diagnostics.append(dict(problem=problem, budget=budget, surrogate=method, metric=metric,
                                    mean=statistics.mean(vals), median=statistics.median(vals),
                                    n_splits=len(vals), seeds_per_split=len(original['seeds'])))
    previous = 0.
    ranked = sorted((x for x in scores if x['p_uncorrected'] is not None), key=lambda x: x['p_uncorrected'])
    for i, item in enumerate(ranked):
        previous = max(previous, min(1., (len(scores) - i) * item['p_uncorrected']))
        item['p_holm'] = previous
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'per_split.csv').open('x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with (args.output / 'surrogate_metrics.csv').open('x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(diagnostics[0])); w.writeheader(); w.writerows(diagnostics)
    (args.output / 'comparisons.json').write_text(json.dumps(scores, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (args.output / 'fit_failures.json').write_text(json.dumps(fit_failures, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote {len(rows)} split-budget rows, {len(scores)} comparisons, '
          f'{len(diagnostics)} diagnostics; {len(fit_failures)} GP fit failures.')


if __name__ == '__main__':
    main()
