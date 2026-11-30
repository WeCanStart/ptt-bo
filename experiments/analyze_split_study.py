"""Paired analysis by split with an approximate Nadeau-Bengio variance correction."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics

from scipy import optimize, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference', default='tt_tr')
    args = parser.parse_args()
    plan = json.loads((args.batch / 'manifest.json').read_text(encoding='utf-8'))
    if args.reference not in plan['methods']:
        raise SystemExit('Reference method is absent from manifest.')
    if plan['kind'] != 'exploratory_paired_split_study' or len(plan['splits']) < 3:
        raise SystemExit('Need a split-study manifest and at least three splits.')
    rows, comparisons = [], []
    for problem in plan['problems']:
        differences = {method: [] for method in plan['methods'] if method != args.reference}
        grouped = plan.get('split_model', {}).get(problem) == 'grouped_resampled_data'
        split_ratios = []
        for split in plan['splits']:
            values = {}
            reference_split_info = None
            for method in plan['methods']:
                per_seed = []
                for seed in plan.get('optimizer_seeds_by_split', {}).get(str(split), plan['seeds']):
                    folder = args.batch / problem / str(split) / str(seed)
                    design = json.loads((folder / 'design.json').read_text(encoding='utf-8'))
                    result = json.loads((folder / (method + '.json')).read_text(encoding='utf-8'))
                    test = json.loads((folder / (method + '_test.json')).read_text(encoding='utf-8'))
                    if grouped:
                        info = design.get('split_info')
                        if (not info or info != result.get('split_info') or info != test.get('split_info')
                                or (reference_split_info is not None and info != reference_split_info)):
                            raise ValueError(f'inconsistent partition metadata: {folder}/{method}')
                        reference_split_info = info
                    identity = (problem, split, seed, method)
                    if ((result['problem'], result['split_seed'], result['seed'], result['method']) != identity
                            or (test['problem'], test['split_seed'], test['seed'], test['method']) != identity
                            or (design['problem'], design['split_seed'], design['seed']) != (problem, split, seed)
                            or result['X'][:plan['n_init']] != design['X']
                            or any(not math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-8)
                                   for a, b in zip(result['y'][:plan['n_init']], design['initial_y']))
                            or len(result['y']) != plan['budget']
                            or result['y'][test['selected_index']] != min(result['y'])
                            or test['validation_loss'] != min(result['y'])
                            or not all(math.isfinite(float(x)) for x in result['y'])
                            or not math.isfinite(float(test['test_loss']))):
                        raise ValueError(f'invalid data for {identity}')
                    per_seed.append(float(test['test_loss']))
                values[method] = statistics.mean(per_seed)
            if grouped:
                split_ratios.append(reference_split_info['n_test'] / reference_split_info['n_trainval'])
            rows.append(dict(problem=problem, split=split, **values,
                             n_trainval=reference_split_info['n_trainval'] if grouped else '',
                             n_test=reference_split_info['n_test'] if grouped else ''))
            for method in differences:
                differences[method].append(values[args.reference] - values[method])
        n = len(plan['splits'])
        ratio = (statistics.mean(split_ratios) if grouped else
                 plan['test_fraction'] / (1 - plan['test_fraction']))
        independent = plan.get('split_model', {}).get(problem) == 'independent_synthetic_episodes'
        factor = 1 / n if independent else 1 / n + ratio
        crit = stats.t.ppf(.975, n - 1)
        # For this approximate model, compute detectable standardized effect at 80% power.
        def power(effect):
            nc = effect / math.sqrt(factor)
            return stats.nct.sf(crit, n - 1, nc) + stats.nct.cdf(-crit, n - 1, nc)
        upper = .5
        while upper <= 20 and (not math.isfinite(power(upper)) or power(upper) < .8):
            upper += .5
        detectable = optimize.brentq(lambda x: power(x) - .8, 0, upper) if upper <= 20 else None
        for method, values in differences.items():
            mean, sd = statistics.mean(values), statistics.stdev(values)
            se = math.sqrt(factor) * sd
            if se == 0:
                statistic, p, low, high = None, None, None, None
            else:
                statistic = mean / se
                p = float(2 * stats.t.sf(abs(statistic), n - 1))
                low, high = mean - crit * se, mean + crit * se
            comparisons.append(dict(problem=problem, comparison=args.reference + ' minus ' + method,
                n_splits=n, seeds_per_split=len(plan['seeds']), mean_difference=mean,
                split_model=('independent_synthetic_episodes' if independent else
                             'grouped_resampled_data' if grouped else 'resampled_data'),
                test_to_trainval_ratio=ratio if not independent else None,
                split_sd=sd, corrected_se=se, t=statistic, p_uncorrected=p,
                ci95_uncorrected=[low, high], effective_n_heuristic=1 / factor,
                detectable_effect_in_split_sd_80pct=detectable))
    valid = sorted((r for r in comparisons if r['p_uncorrected'] is not None),
                   key=lambda r: r['p_uncorrected'])
    running, total = 0., len(comparisons)
    for index, result in enumerate(valid):
        running = max(running, min(1., (total - index) * result['p_uncorrected']))
        result['p_holm'] = running
    for result in comparisons:
        result.setdefault('p_holm', None)
    args.output.mkdir(parents=True, exist_ok=True)
    csv_path, json_path = args.output / 'per_split.csv', args.output / 'comparisons.json'
    if csv_path.exists() or json_path.exists():
        raise FileExistsError('Output already exists')
    with csv_path.open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps(comparisons, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(comparisons, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
