"""Verify paired primal/dual Levy BO trajectories and measured objectives."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pttbo.functions import get_problem


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('batch', type=Path)
    p.add_argument('--design-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    rows = []
    prob = get_problem('levy', 10)
    for seed in (80, 81, 82):
        design = json.loads((a.design_dir / str(seed) / 'design.json').read_text(encoding='utf-8'))
        pair = []
        for method in ('tt_tr', 'tt_tr_dual'):
            record = json.loads((a.batch / f'{seed}_{method}.json').read_text(encoding='utf-8'))
            if (record['seed'], record['method'], record['budget'], record['X'][:8]) != (seed, method, 40, design['X']):
                raise ValueError('Incorrect run or starting design')
            x, y = np.asarray(record['X']), np.asarray(record['y'])
            np.testing.assert_allclose(prob(x), y, rtol=1e-12, atol=1e-12)
            pair.append(record)
        primal, dual = pair
        rows.append(dict(seed=seed, primal_seconds=sum(primal['t']), dual_seconds=sum(dual['t']),
                         primal_best=min(primal['y']), dual_best=min(dual['y']),
                         max_abs_x_difference=float(np.max(np.abs(np.asarray(primal['X']) - dual['X']))),
                         max_abs_y_difference=float(np.max(np.abs(np.asarray(primal['y']) - dual['y'])))))
    with a.output.open('x', encoding='utf-8') as f:
        json.dump(rows, f, indent=2, allow_nan=False); f.write('\n')
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
