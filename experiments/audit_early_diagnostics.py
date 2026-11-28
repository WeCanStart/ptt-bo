"""Verify exploratory prefix scores, model metrics and frozen input provenance."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import zipfile


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--driver-source', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--allow-smoke', action='store_true')
    parser.add_argument('--recompute', action='store_true', help='Recompute one split per dataset')
    args = parser.parse_args()
    plan = json.loads((args.batch / 'manifest.json').read_text(encoding='utf-8'))
    if plan['kind'] != 'exploratory_early_budget_and_surrogate':
        raise ValueError('unexpected study kind')
    if plan['limit_units'] is not None and not args.allow_smoke:
        raise ValueError('smoke run requires --allow-smoke')
    if digest(args.archive) != plan['archive_sha256']:
        raise ValueError('archive hash mismatch')
    if digest(args.driver_source / 'experiments/run_early_diagnostics.py') != plan['script_sha256']:
        raise ValueError('driver hash mismatch')
    if digest(args.driver_source / 'experiments/analyze_early_diagnostics.py') != plan['analysis_sha256']:
        raise ValueError('analysis hash mismatch')
    original = plan['original']
    for name, expected in original['code_sha256'].items():
        if digest(args.source / name) != expected:
            raise ValueError('source hash mismatch: ' + name)
    files = {'uci_airfoil': 'airfoil.dat', 'uci_wine_red': 'winequality-red.csv',
             'uci_abalone': 'abalone.data', 'uci_concrete': 'concrete.csv'}
    for name, expected in original['data_sha256'].items():
        if digest(args.source / 'data/uci_independent' / files[name]) != expected:
            raise ValueError('data hash mismatch: ' + name)
    sys.path.insert(0, str(args.source.resolve()))
    from pttbo.applied import get_applied_problem
    jobs = [(p, s, seed) for p in original['problems'] for s in original['splits']
            for seed in original['optimizer_seeds_by_split'][str(s)]]
    if plan['limit_units'] is not None:
        jobs = jobs[:plan['limit_units']]
    recalculated, gp_failures = 0, []
    with zipfile.ZipFile(args.archive) as z:
        if z.testzip():
            raise ValueError('invalid original archive')
        for problem, split, seed in jobs:
            folder = args.batch / problem / str(split)
            data = json.loads((folder / (str(seed) + '.json')).read_text(encoding='utf-8'))
            if (data['problem'], data['split'], data['seed']) != (problem, split, seed):
                raise ValueError('result identity mismatch')
            prefix = f'{problem}/{split}/{seed}/'
            original_runs = {m: json.loads(z.read(prefix + m + '.json')) for m in original['methods']}
            random_y = original_runs['random']['y'][20:40]
            for method in original['methods']:
                run = original_runs[method]
                old_test = json.loads(z.read(prefix + method + '_test.json'))
                for budget in plan['budgets']:
                    entry = data['scores'][method][str(budget)]
                    best = min(range(budget), key=lambda k: run['y'][k])
                    if (entry['index'] != best or entry['validation_loss'] != run['y'][best]
                            or not math.isfinite(entry['test_loss'])):
                        raise ValueError('prefix selection mismatch')
                    if budget == 40 and (best != old_test['selected_index'] or
                                         entry['test_loss'] != old_test['test_loss']):
                        raise ValueError('budget 40 differs from original test')
            for budget in plan['surrogate_train']:
                for method in ('ptt', 'gp'):
                    d = data['diagnostics'][f'{method}_{budget}']
                    if (d['truth'] != random_y or len(d['truth']) != 20
                            or len(d['mean']) != 20 or len(d['std']) != 20
                            or not all(math.isfinite(x) for x in d['mean'] + d['std'])
                            or any(x < 0 for x in d['std'])):
                        raise ValueError('invalid surrogate predictions')
                    errors = [a - b for a, b in zip(d['mean'], d['truth'])]
                    rmse = math.sqrt(statistics.mean(e * e for e in errors))
                    cover = statistics.mean(abs(e) <= 1.95996398454 * sd for e, sd in zip(errors, d['std']))
                    width = statistics.mean(2 * 1.95996398454 * sd for sd in d['std'])
                    if not all(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
                               for a, b in [(rmse, d['rmse']), (cover, d['coverage95']),
                                            (width, d['interval_width95'])]):
                        raise ValueError('invalid surrogate metric')
                    if d['fit_error']:
                        gp_failures.append((problem, split, seed, budget, d['fit_error']))
            if args.recompute and split == original['splits'][0] and seed == original['optimizer_seeds_by_split'][str(split)][0]:
                p = get_applied_problem(problem, split_seed=split)
                if p.split_info != data['split_info']:
                    raise ValueError('reconstructed partition mismatch')
                cache = {}
                for method in original['methods']:
                    run = original_runs[method]
                    for budget in (12, 20):
                        entry = data['scores'][method][str(budget)]
                        point = tuple(run['X'][entry['index']])
                        if point not in cache:
                            cache[point] = p.score_test(point)
                        if not math.isclose(cache[point], entry['test_loss'], rel_tol=1e-9, abs_tol=1e-10):
                            raise ValueError('recomputed test score mismatch')
                        recalculated += 1
    print(f'Validated {len(jobs)} units, {len(jobs)*len(original["methods"])*3} budget scores, '
          f'{len(jobs)*4} surrogate fits; recomputed {recalculated} test scores; '
          f'GP fit fallbacks: {len(gp_failures)}.')


if __name__ == '__main__':
    main()
