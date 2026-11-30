"""Check frozen source hashes and every completed paired E14 trajectory."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    parser.add_argument('--source', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads((args.batch / 'manifest.json').read_text(encoding='utf-8'))
    for name, expected in plan['code_sha256'].items():
        actual = hashlib.sha256((args.source / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError('source hash mismatch: ' + name)
    count = 0
    for problem in plan['problems']:
        for seed in plan['seeds']:
            folder = args.batch / problem / str(seed)
            design = json.loads((folder / 'design.json').read_text(encoding='utf-8'))
            if ((design['problem'], design['seed'], design['n_init']) != (problem, seed, plan['n_init'])
                    or len(design['X']) != plan['n_init'] or len(design['initial_y']) != plan['n_init']):
                raise ValueError('invalid design: ' + str(folder))
            fopt = None
            for method in plan['methods']:
                r = json.loads((folder / (method + '.json')).read_text(encoding='utf-8'))
                if ((r['problem'], r['seed'], r['method'], r['budget'], r['n_init']) !=
                        (problem, seed, method, plan['budgets'][problem], plan['n_init'])
                        or len(r['X']) != r['budget'] or len(r['y']) != r['budget']
                        or r['X'][:plan['n_init']] != design['X']):
                    raise ValueError('invalid trajectory: ' + str(folder / method))
                if not all(math.isfinite(float(v)) and 0 <= float(v) <= 1 for point in r['X'] for v in point):
                    raise ValueError('invalid inputs: ' + str(folder / method))
                if not all(math.isfinite(float(v)) for v in r['y']):
                    raise ValueError('invalid outcomes: ' + str(folder / method))
                if any(not math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-8)
                       for a, b in zip(r['y'][:plan['n_init']], design['initial_y'])):
                    raise ValueError('different initial outcomes: ' + str(folder / method))
                if r['fopt'] is None or not math.isfinite(float(r['fopt'])):
                    raise ValueError('missing optimum: ' + str(folder / method))
                if fopt is None:
                    fopt = r['fopt']
                elif r['fopt'] != fopt:
                    raise ValueError('different optimum values: ' + str(folder / method))
                count += 1
    print(f'Validated {count} trajectories, {len(plan["code_sha256"])} source hashes.')


if __name__ == '__main__':
    main()
