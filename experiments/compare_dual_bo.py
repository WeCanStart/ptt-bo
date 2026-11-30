"""Paired sequential full BO trajectories for primal and dual Laplace."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--design-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               MKL_THREADING_LAYER='SEQUENTIAL', PYTHONIOENCODING='utf-8')
    for seed in (80, 81, 82):
        order = ('tt_tr', 'tt_tr_dual') if seed % 2 == 0 else ('tt_tr_dual', 'tt_tr')
        design = (a.design_dir / str(seed) / 'design.json').resolve()
        for method in order:
            output = a.output / f'{seed}_{method}.json'
            print(seed, method, flush=True)
            with (a.output / f'{seed}_{method}.log').open('w', encoding='utf-8') as log:
                subprocess.run([sys.executable, str(ROOT / 'experiments/run_baseline.py'), 'run',
                                '--design', str(design), '--method', method, '--budget', '40',
                                '--output', str(output)], cwd=ROOT, env=env, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            record = json.loads(output.read_text(encoding='utf-8'))
            if len(record['y']) != 40:
                raise ValueError(f'Incomplete trajectory: {output}')


if __name__ == '__main__':
    main()
