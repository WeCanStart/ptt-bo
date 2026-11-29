"""Sequential full-BO beta cost comparison on three saved common designs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--design-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    a.output.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               MKL_THREADING_LAYER='SEQUENTIAL', PYTHONIOENCODING='utf-8')
    methods = ('tt_tr', 'tt_tr_beta30', 'tt_tr_beta3')
    rows = []
    for i, seed in enumerate((80, 81, 82)):
        design = (a.design_dir / str(seed) / 'design.json').resolve()
        for method in methods[i:] + methods[:i]:
            target = a.output / f'{seed}_{method}.json'
            print(seed, method, flush=True)
            cmd = [sys.executable, str(root / 'experiments/run_baseline.py'), 'run',
                   '--design', str(design), '--method', method, '--budget', '40',
                   '--output', str(target)]
            with (a.output / f'{seed}_{method}.log').open('w', encoding='utf-8') as log:
                subprocess.run(cmd, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            record = json.loads(target.read_text(encoding='utf-8'))
            rows.append(dict(seed=seed, method=method, step_seconds=sum(record['t']),
                             best=min(record['y']), wall=record['wall'],
                             design_sha256=hashlib.sha256(design.read_bytes()).hexdigest(),
                             code_sha256=record['code_sha256']))
    (a.output / 'summary.json').write_text(json.dumps(rows, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
