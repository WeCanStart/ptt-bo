"""Audit BBOB trajectories and perform the prespecified grouped analysis."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pttbo.bbob import BBOBProblem


def sign_test(values):
    obs = abs(float(np.mean(values)))
    means = [abs(float(np.mean(values * np.array(signs))))
             for signs in itertools.product((-1., 1.), repeat=len(values))]
    return sum(v >= obs - 1e-14 for v in means) / len(means)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads((args.batch / 'manifest.json').read_text(encoding='utf-8'))
    if plan['kind'] != 'bbob_generalization_exploratory' or plan['budget'] != 60:
        raise ValueError('Expected full study')
    for name, digest in plan['source_sha256'].items():
        if hashlib.sha256((Path(__file__).resolve().parents[1]/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Source hash mismatch: {name}')
    rows, audits, fit_events = [], 0, []
    for fid in plan['ids']:
        for dim in plan['dimensions']:
            for instance in plan['instances']:
                prob = BBOBProblem(fid, instance, dim)
                for seed in plan['optimizer_seeds']:
                    folder = args.batch / f'f{fid:02d}_d{dim}_i{instance}_s{seed}'
                    design = json.loads((folder/'design.json').read_text(encoding='utf-8'))
                    np.testing.assert_allclose(prob(design['X']), design['initial_y'], rtol=1e-11, atol=1e-8)
                    for method in plan['methods']:
                        path = folder / (method + '.json')
                        r = json.loads(path.read_text(encoding='utf-8'))
                        if (r['fid'], r['dimension'], r['instance'], r['seed'], r['method']) != (fid, dim, instance, seed, method):
                            raise ValueError(f'Incorrect identity {path}')
                        x, y = np.asarray(r['X']), np.asarray(r['y'])
                        if x.shape != (60, dim) or y.shape != (60,) or np.any(x < 0) or np.any(x > 1):
                            raise ValueError(f'Invalid shape or domain {path}')
                        np.testing.assert_allclose(x[:20], design['X'], rtol=0, atol=0)
                        np.testing.assert_allclose(prob(x), y, rtol=1e-11, atol=1e-8)
                        if not np.isclose(r['fopt'], prob.fopt, rtol=0, atol=1e-10) or min(y) < prob.fopt - 1e-8:
                            raise ValueError(f'Invalid optimum {path}')
                        if 'gp_fit_events' not in r:
                            raise ValueError(f'Missing GP fit diagnostics {path}')
                        fit_events.extend(dict(fid=fid, dimension=dim, instance=instance, seed=seed,
                                               method=method, **event) for event in r['gp_fit_events'])
                        rows.append(dict(fid=fid, dimension=dim, instance=instance, seed=seed, method=method,
                                         fopt=prob.fopt, regret40=max(float(min(y[:40])-prob.fopt),1e-12),
                                         regret60=max(float(min(y[:60])-prob.fopt),1e-12)))
                        audits += len(y)
    index = {(r['fid'], r['dimension'], r['instance'], r['seed'], r['method']): r for r in rows}
    all_groups = []
    for budget in (40, 60):
        for other in ('bt_turbo', 'bt_logei', 'random', 'tt_tr_beta3'):
            per_function = {}
            for fid in plan['ids']:
                diffs = []
                for dim, instance, seed in itertools.product(plan['dimensions'], plan['instances'], plan['optimizer_seeds']):
                    base = index[fid, dim, instance, seed, 'tt_tr'][f'regret{budget}']
                    ref = index[fid, dim, instance, seed, other][f'regret{budget}']
                    diffs.append(float(np.log10(base / ref)))
                per_function[fid] = float(np.median(diffs))
            groups = [float(np.mean([per_function[f] for f in group])) for group in plan['groups']]
            all_groups.append(dict(budget=budget, comparison='tt_tr versus '+other,
                                   function_medians=per_function, group_means=groups,
                                   mean_group_difference=float(np.mean(groups)),
                                   groups_favoring_tt=sum(v < 0 for v in groups),
                                   p_unadjusted=sign_test(np.asarray(groups))))
    primary = [r for r in all_groups if r['budget'] == 60 and r['comparison'] in
               ('tt_tr versus bt_turbo', 'tt_tr versus bt_logei')]
    ordered = sorted(primary, key=lambda x: x['p_unadjusted'])
    running = 0.
    for rank, r in enumerate(ordered):
        running = max(running, min(1., (len(ordered)-rank) * r['p_unadjusted']))
        r['p_holm_primary'] = running
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output/'per_run.csv').open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (args.output/'comparisons.json').write_text(json.dumps(all_groups, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    (args.output/'audit.json').write_text(json.dumps(dict(trajectories=len(rows), recomputed_values=audits,
        fit_exception_count=sum(e['kind']=='exception' for e in fit_events), fit_events=fit_events), indent=2)+'\n', encoding='utf-8')
    print(f'Validated {len(rows)} trajectories and {audits} independently recomputed values.')
    print(json.dumps(primary, indent=2))


if __name__ == '__main__':
    main()
