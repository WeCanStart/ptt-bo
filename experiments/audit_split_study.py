"""Independently audit split-study records, source hashes and held-out selections."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    parser.add_argument('--source', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads((args.batch / 'manifest.json').read_text(encoding='utf-8'))
    for name, digest in plan['code_sha256'].items():
        if hashlib.sha256((args.source / name).read_bytes()).hexdigest() != digest:
            raise ValueError('Source hash mismatch: ' + name)
    seen_seeds = set()
    for split in plan['splits']:
        for seed in plan['optimizer_seeds_by_split'][str(split)]:
            if seed in seen_seeds:
                raise ValueError('Optimizer seed reused across splits')
            seen_seeds.add(seed)
    count = 0
    sys.path.insert(0, str(args.source.resolve()))
    from pttbo.applied import get_applied_problem
    for problem in plan['problems']:
        for split in plan['splits']:
            grouped = plan.get('split_model', {}).get(problem) == 'grouped_resampled_data'
            if grouped:
                reconstructed = get_applied_problem(problem, split_seed=split)
                if reconstructed.data_sha256 != plan['data_sha256'][problem]:
                    raise ValueError('Data hash mismatch: ' + problem)
                if (set(reconstructed.groups[reconstructed.train]) & set(reconstructed.groups[reconstructed.val])
                        or set(reconstructed.groups[reconstructed.trainval]) & set(reconstructed.groups[reconstructed.test])):
                    raise ValueError('Group leakage: ' + problem)
            for seed in plan['optimizer_seeds_by_split'][str(split)]:
                folder = args.batch / problem / str(split) / str(seed)
                design = json.loads((folder / 'design.json').read_text(encoding='utf-8'))
                if (design['problem'], design['split_seed'], design['seed'], design['n_init']) != (
                        problem, split, seed, plan['n_init']):
                    raise ValueError('Incorrect design identity: ' + str(folder))
                if len(design['X']) != plan['n_init'] or len(design['initial_y']) != plan['n_init']:
                    raise ValueError('Incorrect design size: ' + str(folder))
                if grouped and design.get('split_info') != reconstructed.split_info:
                    raise ValueError('Partition does not match reconstructed data: ' + str(folder))
                for method in plan['methods']:
                    result = json.loads((folder / (method + '.json')).read_text(encoding='utf-8'))
                    test = json.loads((folder / (method + '_test.json')).read_text(encoding='utf-8'))
                    if (result['problem'], result['split_seed'], result['seed'], result['method']) != (
                            problem, split, seed, method):
                        raise ValueError('Incorrect result identity: ' + str(folder))
                    if (test['problem'], test['split_seed'], test['seed'], test['method']) != (
                            problem, split, seed, method):
                        raise ValueError('Incorrect test identity: ' + str(folder))
                    if grouped and (result.get('split_info') != reconstructed.split_info
                                    or test.get('split_info') != reconstructed.split_info):
                        raise ValueError('Partition metadata mismatch: ' + str(folder))
                    x, y = result['X'], result['y']
                    if len(x) != plan['budget'] or len(y) != plan['budget'] or x[:plan['n_init']] != design['X']:
                        raise ValueError('Incorrect budget or initial design: ' + str(folder))
                    if not all(math.isfinite(float(v)) and 0 <= float(v) <= 1 for point in x for v in point):
                        raise ValueError('Invalid input: ' + str(folder))
                    if not all(math.isfinite(float(v)) for v in y):
                        raise ValueError('Invalid optimization objective: ' + str(folder))
                    if any(not math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-8)
                           for a, b in zip(y[:plan['n_init']], design['initial_y'])):
                        raise ValueError('Initial objective mismatch: ' + str(folder))
                    index = test['selected_index']
                    if (not 0 <= index < len(y) or y[index] != min(y) or test['validation_loss'] != min(y)
                            or not math.isfinite(float(test['test_loss']))):
                        raise ValueError('Invalid held-out selection: ' + str(folder))
                    count += 1
    print(f'Validated {count} trajectories and held-out selections, {len(seen_seeds)} unique optimizer seeds, '
          f'{len(plan["code_sha256"])} source hashes.')


if __name__ == '__main__':
    main()
