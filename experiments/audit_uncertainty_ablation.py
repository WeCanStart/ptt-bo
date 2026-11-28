"""Audit recorded uncertainty ablation and independently recompute held-out samples."""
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
    expected_problems = ['uci_auto_mpg', 'uci_real_estate', 'uci_yacht']
    expected_methods = ['random', 'tt_tr', 'tt_tr_sd05', 'bt_turbo', 'bt_logei']
    if (plan['problems'] != expected_problems or plan['methods'] != expected_methods
            or plan['splits'] != list(range(700, 720)) or plan['seeds'] != [1000, 1001]
            or plan['budget'] != 20 or plan['n_init'] != 8):
        raise ValueError('Unexpected protocol')
    for name, digest in plan['code_sha256'].items():
        if hashlib.sha256((args.source / name).read_bytes()).hexdigest() != digest:
            raise ValueError('Source hash mismatch: ' + name)
    sys.path.insert(0, str(args.source.resolve()))
    from pttbo.applied import get_applied_problem

    records = checks = 0
    for problem in plan['problems']:
        for split in plan['splits']:
            p = get_applied_problem(problem, split_seed=split)
            if p.data_sha256 != plan['data_sha256'][problem]:
                raise ValueError('Data hash mismatch: ' + problem)
            if set(p.groups[p.train]) & set(p.groups[p.val]) or set(p.groups[p.trainval]) & set(p.groups[p.test]):
                raise ValueError('Group overlap')
            for seed in plan['optimizer_seeds_by_split'][str(split)]:
                folder = args.batch / problem / str(split) / str(seed)
                design = json.loads((folder / 'design.json').read_text(encoding='utf-8'))
                for method in plan['methods']:
                    r = json.loads((folder / (method + '.json')).read_text(encoding='utf-8'))
                    t = json.loads((folder / (method + '_test.json')).read_text(encoding='utf-8'))
                    if (r['problem'], r['split_seed'], r['seed'], r['method']) != (problem, split, seed, method):
                        raise ValueError('Run identity mismatch')
                    if any(plan['code_sha256'][k] != v for k, v in r['code_sha256'].items()):
                        raise ValueError('Run code differs from frozen source')
                    if r['split_info'] != p.split_info or t['split_info'] != p.split_info:
                        raise ValueError('Partition mismatch')
                    if len(r['y']) != 20 or r['X'][:8] != design['X']:
                        raise ValueError('Budget or common design mismatch')
                    if any(not math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-8)
                           for a, b in zip(r['y'][:8], design['initial_y'])):
                        raise ValueError('Initial objective mismatch')
                    if method == 'tt_tr_sd05' and r['settings'].get('tr_sd_scale') != .5:
                        raise ValueError('Wrong uncertainty scale')
                    i = t['selected_index']
                    if r['y'][i] != min(r['y']) or t['validation_loss'] != min(r['y']):
                        raise ValueError('Incorrect held-out selection')
                    if split == plan['splits'][0] and seed == plan['optimizer_seeds_by_split'][str(split)][0]:
                        actual = p.score_test(r['X'][i])
                        if not math.isclose(actual, t['test_loss'], rel_tol=1e-9, abs_tol=1e-10):
                            raise ValueError('Recomputed test loss mismatch')
                        checks += 1
                    records += 1
    print(f'Validated {records} runs; independently recalculated {checks} held-out losses.')


if __name__ == '__main__':
    main()
