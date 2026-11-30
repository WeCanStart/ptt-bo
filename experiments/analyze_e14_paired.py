"""Audit paired E14 trajectories and aggregate comparisons by function family."""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path
import statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.batch / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['kind'] != 'exploratory_paired_e14':
        raise ValueError('unexpected manifest')
    pairs = [m for m in ('bt_turbo', 'bt_logei') if m in manifest['methods']]
    if 'tt_tr' not in manifest['methods'] or not pairs:
        raise ValueError('Need tt_tr and at least one comparator')
    rows, grouped, below_opt = [], {}, []
    for problem in manifest['problems']:
        family = problem.split('10')[0].split('20')[0]
        for seed in manifest['seeds']:
            folder = args.batch / problem / str(seed)
            design = json.loads((folder / 'design.json').read_text(encoding='utf-8'))
            results = {}
            for method in manifest['methods']:
                r = json.loads((folder / (method + '.json')).read_text(encoding='utf-8'))
                if ((r['problem'], r['seed'], r['method'], r['budget']) !=
                    (problem, seed, method, manifest['budgets'][problem]) or
                    len(r['y']) != manifest['budgets'][problem] or r['X'][:manifest['n_init']] != design['X'] or
                    len(design['initial_y']) != manifest['n_init']):
                    raise ValueError(f'invalid identity/budget/design for {folder}/{method}')
                if not all(math.isfinite(float(y)) for y in r['y']):
                    raise ValueError(f'nonfinite objective for {folder}/{method}')
                if not all(math.isfinite(float(x)) and 0 <= x <= 1 for p in r['X'] for x in p):
                    raise ValueError(f'invalid coordinate for {folder}/{method}')
                if any(not math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-8)
                       for a, b in zip(r['y'][:manifest['n_init']], design['initial_y'])):
                    raise ValueError(f'initial objective differs for {folder}/{method}')
                if r['fopt'] is None or not math.isfinite(float(r['fopt'])):
                    raise ValueError(f'missing optimum for {folder}/{method}')
                raw = min(r['y']) - r['fopt']
                if raw < 0:
                    below_opt.append([problem, seed, method, raw])
                results[method] = max(raw, 1e-12)
            for other in pairs:
                difference = math.log10(results['tt_tr'] / results[other])
                rows.append(dict(problem=problem, family=family, seed=seed, comparison=other,
                                 tt_regret=results['tt_tr'], other_regret=results[other],
                                 log10_ratio=difference))
                grouped.setdefault((other, family, problem), []).append(difference)
    configs = [dict(comparison=m, family=f, problem=p, median_log10_ratio=statistics.median(v))
               for (m, f, p), v in sorted(grouped.items())]
    comparisons = []
    for other in pairs:
        families = sorted({row['family'] for row in configs if row['comparison'] == other})
        values = {f: statistics.mean(row['median_log10_ratio'] for row in configs
                                     if row['comparison'] == other and row['family'] == f) for f in families}
        observed = abs(statistics.mean(values.values()))
        null = [abs(statistics.mean(s * x for s, x in zip(signs, values.values())))
                for signs in itertools.product((-1, 1), repeat=len(values))]
        p = sum(v >= observed - 1e-12 for v in null) / len(null)
        comparisons.append(dict(comparison='tt_tr minus ' + other, families=values,
            n_families=len(values), mean_family_log10_ratio=statistics.mean(values.values()),
            median_family_log10_ratio=statistics.median(values.values()), p_sign_flip=p))
    running = 0.
    for i, result in enumerate(sorted(comparisons, key=lambda r: r['p_sign_flip'])):
        running = max(running, min(1., (len(comparisons) - i) * result['p_sign_flip']))
        result['p_holm'] = running
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in [('per_run.csv', rows), ('per_configuration.csv', configs)]:
        with (args.output / name).open('x', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader(); writer.writerows(data)
    (args.output / 'comparisons.json').write_text(json.dumps(dict(comparisons=comparisons,
        below_approximate_optimum=below_opt), indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(dict(comparisons=comparisons, below_approximate_optimum=below_opt), indent=2))


if __name__ == '__main__':
    main()
