"""Run paired, sequential full BO timings using two source trees and saved designs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--old-root', type=Path, required=True)
    p.add_argument('--design-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    new_root = Path(__file__).resolve().parents[1]
    roots = {'old': a.old_root.resolve(), 'new': new_root}
    a.output.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               MKL_THREADING_LAYER='SEQUENTIAL', PYTHONIOENCODING='utf-8')
    entries = []
    for seed in (80, 81, 82):
        design = (a.design_dir / str(seed) / 'design.json').resolve()
        order = ('old', 'new') if seed % 2 == 0 else ('new', 'old')
        for label in order:
            target = a.output / f'{seed}_{label}.json'
            log = a.output / f'{seed}_{label}.log'
            cmd = [sys.executable, str(roots[label] / 'experiments/run_baseline.py'),
                   'run', '--design', str(design), '--method', 'tt_tr', '--budget', '40',
                   '--output', str(target)]
            print(f'{seed} {label}', flush=True)
            with log.open('w', encoding='utf-8') as f:
                subprocess.run(cmd, cwd=roots[label], env=env, stdout=f,
                               stderr=subprocess.STDOUT, check=True)
            record = json.loads(target.read_text(encoding='utf-8'))
            entries.append(dict(seed=seed, version=label, step_seconds=sum(record['t']),
                                wall=record['wall'], best=min(record['y']),
                                design_sha256=hashlib.sha256(design.read_bytes()).hexdigest(),
                                code_sha256=record['code_sha256']))
        old, new = (json.loads((a.output / f'{seed}_{v}.json').read_text(encoding='utf-8'))
                    for v in ('old', 'new'))
        entries[-1]['max_abs_x_difference'] = float(np.max(np.abs(np.array(old['X']) - np.array(new['X']))))
        entries[-1]['max_abs_y_difference'] = float(np.max(np.abs(np.array(old['y']) - np.array(new['y']))))
    (a.output / 'summary.json').write_text(json.dumps(entries, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
