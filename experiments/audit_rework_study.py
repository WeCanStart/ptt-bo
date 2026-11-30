"""Cross-check frozen code/settings and recompute one held-out score per method/task."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('batch', type=Path)
    ap.add_argument('--source', type=Path, required=True)
    args = ap.parse_args()
    plan = json.loads((args.batch / 'manifest.json').read_text(encoding='utf-8'))
    for name, digest in plan['code_sha256'].items():
        if hashlib.sha256((args.source / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Frozen source mismatch: {name}')
    sys.path.insert(0, str(args.source.resolve()))
    from pttbo.applied import get_applied_problem

    count = checked = 0
    episode_seeds = set()
    for name in plan['problems']:
        for split in plan['splits']:
            problem = get_applied_problem(name, split_seed=split)
            if name == 'pendulum':
                train, test = set(problem.train_seeds), set(problem.test_seeds)
                if len(train) != 5 or len(test) != 20 or train & test or episode_seeds & (train | test):
                    raise ValueError('Episode seed overlap or unexpected episode count')
                episode_seeds.update(train | test)
            else:
                if problem.data_sha256 != plan['data_sha256'][name]:
                    raise ValueError('Source data hash mismatch')
                if (set(problem.groups[problem.train]) & set(problem.groups[problem.val]) or
                        set(problem.groups[problem.trainval]) & set(problem.groups[problem.test])):
                    raise ValueError('Grouped partition overlap')
            for seed in plan['optimizer_seeds_by_split'][str(split)]:
                folder = args.batch / name / str(split) / str(seed)
                for method in plan['methods']:
                    r = json.loads((folder / (method + '.json')).read_text(encoding='utf-8'))
                    t = json.loads((folder / (method + '_test.json')).read_text(encoding='utf-8'))
                    if any(plan['code_sha256'][k] != digest for k, digest in r['code_sha256'].items()):
                        raise ValueError('Run used a different code snapshot')
                    if method == 'tt_tr_mixed' and r['settings'].get('integer_bounds') != [None, None, [40,150], [5,40], [5,50], [64,255]]:
                        raise ValueError('Incorrect mixed-variable setting')
                    if method == 'tt_tr_multiscale' and r['settings'] != {'ell': [.15, .5], 'weights': [.5, .5]}:
                        raise ValueError('Incorrect multiscale setting')
                    if method == 'tt_tr_transport':
                        records = r['transport_diagnostics']
                        if len(records) != plan['budget'] - plan['n_init'] - 1:
                            raise ValueError('Incorrect number of transport diagnostics')
                        if any(not math.isfinite(z['before']) or not math.isfinite(z['after']) for z in records):
                            raise ValueError('Invalid transport diagnostics')
                    if split == plan['splits'][0] and seed == plan['optimizer_seeds_by_split'][str(split)][0]:
                        i = t['selected_index']
                        actual = problem.score_test(r['X'][i])
                        if not math.isclose(actual, t['test_loss'], rel_tol=1e-9, abs_tol=1e-10):
                            raise ValueError(f'Independently recalculated score differs: {name}, {method}')
                        checked += 1
                    count += 1
    print(f'Checked {count} run hashes/settings; recomputed {checked} held-out scores; '
          f'{len(episode_seeds)} disjoint simulator seeds.')


if __name__ == '__main__':
    main()
