"""Resumable exploratory fixed-chain NAS-Bench-101 finite-pool experiment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seeds', default='0,1,2,3,4')
    p.add_argument('--n-init', type=int, default=8)
    p.add_argument('--budget', type=int, default=40)
    args = p.parse_args()
    seeds = [int(s) for s in args.seeds.split(',')]
    if len(set(seeds)) != len(seeds) or not seeds or min(seeds) < 0 or not 2 <= args.n_init <= args.budget <= 243:
        p.error('invalid seeds or budget')
    methods = ['random', 'ptt_ei', 'gp_ei']
    files = ('experiments/run_nas_batch.py', 'experiments/extract_nasbench101.py', 'experiments/run_measured_pool.py',
             'pttbo/bo.py', 'pttbo/infer.py', 'pttbo/gp.py', 'pttbo/tt.py')
    plan = dict(kind='exploratory', problem='nasbench101_chain', methods=methods, seeds=seeds,
                n_init=args.n_init, budget=args.budget, data_sha256=sha(args.data),
                code_sha256={f: sha(ROOT / f) for f in files},
                data_source_sha256='4c39c3936e36a85269881d659e44e61a245babcb72cb374eacacf75d0e5f4fd1',
                heldout_rule='record test loss only for the best validation architecture')
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8')) != plan:
            raise SystemExit('Manifest differs; use a new output directory')
    else:
        with manifest.open('x', encoding='utf-8') as f:
            json.dump(plan, f, indent=2)
    env = os.environ.copy()
    for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[k] = '1'
    env['MKL_THREADING_LAYER'] = 'SEQUENTIAL'
    for seed in seeds:
        for method in methods:
            out = args.output / str(seed) / (method + '.json')
            out.parent.mkdir(parents=True, exist_ok=True)
            if out.exists():
                result = json.loads(out.read_text(encoding='utf-8'))
                if (result['problem'], result['method'], result['seed'], result['budget'], result['data_sha256']) != (
                        'nasbench101_chain', method, seed, args.budget, plan['data_sha256']):
                    raise ValueError(f'invalid existing result {out}')
                print(f'{seed} {method}: SKIPPED', flush=True)
                continue
            cmd = [sys.executable, str(ROOT / 'experiments/run_measured_pool.py'), '--dataset', 'nasbench101_chain',
                   '--data', str(args.data.resolve()), '--method', method, '--seed', str(seed),
                   '--n-init', str(args.n_init), '--budget', str(args.budget), '--output', str(out.resolve())]
            with out.with_suffix('.log').open('a', encoding='utf-8') as log:
                proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            print(f'{seed} {method}: ' + ('OK' if proc.returncode == 0 else f'FAILED {proc.returncode}'), flush=True)
            if proc.returncode:
                raise SystemExit(f'See {out.with_suffix(".log")}')
    print('All NAS runs completed.', flush=True)


if __name__ == '__main__':
    main()
