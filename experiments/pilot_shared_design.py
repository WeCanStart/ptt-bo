"""Small smoke experiment with a common initial design; not a confirmatory benchmark.

Run from repository root: python experiments/pilot_shared_design.py --output results/pilot_shared
Existing files are never overwritten; choose a new output directory for a fresh run.
"""
import argparse
import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.stats import qmc

from pttbo.bo import run_bo
from pttbo.bo_botorch import run_botorch
from pttbo.functions import get_problem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    problem, seed, design_seed, n_init, budget = get_problem('ackley', 10), 0, 20261128, 20, 40
    # Generate a full Sobol block and take the first 20 points; all methods receive this array.
    initial_X = qmc.Sobol(problem.d, scramble=True, seed=design_seed).random_base2(5)[:n_init]
    for method in ('tt_tr', 'bt_turbo', 'bt_logei'):
        path = args.output / f'ackley10__{method}__{seed}.json'
        if path.exists():
            raise FileExistsError(f'{path} exists; choose a new output directory')
        started = time.time()
        if method == 'tt_tr':
            result = run_bo(problem, 'tt_eilf', budget, n_init, seed, tr=True, initial_X=initial_X)
        else:
            result = run_botorch(problem, method, budget, n_init, seed, initial_X=initial_X)
        record = dict(problem='ackley10', method=method, seed=seed, design_seed=design_seed,
                      budget=budget, n_init=n_init, X=np.asarray(result['X']).tolist(),
                      y=np.asarray(result['y']).tolist(), t=list(map(float, result['t'])),
                      fopt=problem.fopt, wall=time.time() - started,
                      versions={name: version(name) for name in ('numpy', 'scipy', 'torch', 'botorch', 'gpytorch')},
                      python=platform.python_version(), platform=platform.platform())
        with path.open('x', encoding='utf-8') as f:
            json.dump(record, f, indent=2, allow_nan=False)
        print(f'{method}: best={min(record["y"]):.6g}; {record["wall"]:.1f}s; {path}', flush=True)


if __name__ == '__main__':
    main()
