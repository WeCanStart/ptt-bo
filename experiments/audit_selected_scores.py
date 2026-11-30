"""Recompute one preselected held-out score per problem and split."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.run_baseline import problem_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads((args.batch / 'manifest.json').read_text(encoding='utf-8'))
    rows = []
    for problem in plan['problems']:
        for split in plan['splits']:
            seeds = plan['optimizer_seeds_by_split'][str(split)]
            seed = seeds[split % len(seeds)]
            method = plan['methods'][split % len(plan['methods'])]
            folder = args.batch / problem / str(split) / str(seed)
            result = json.loads((folder / (method + '.json')).read_text(encoding='utf-8'))
            saved = json.loads((folder / (method + '_test.json')).read_text(encoding='utf-8'))
            index = int(np.argmin(result['y']))
            if index != saved['selected_index']:
                raise ValueError(f'Incorrect selection: {problem}/{split}/{seed}/{method}')
            recalculated = float(problem_for(problem, split).score_test(result['X'][index]))
            if not math.isclose(recalculated, float(saved['test_loss']), rel_tol=1e-8, abs_tol=1e-8):
                raise ValueError(f'Held-out score mismatch: {problem}/{split}/{seed}/{method}')
            rows.append(dict(problem=problem, split=split, seed=seed, method=method,
                             saved=float(saved['test_loss']), recalculated=recalculated))
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(rows, f, indent=2, allow_nan=False)
        f.write('\n')
    print(f'Recomputed {len(rows)} held-out scores.')


if __name__ == '__main__':
    main()
