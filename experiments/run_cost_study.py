"""Sequential isolated-process CPU timing and Windows peak working-set study."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
FILES = ('experiments/run_cost_study.py', 'pttbo/tt.py', 'pttbo/infer.py', 'pttbo/functions.py')
METHODS = ('ptt_fixed', 'ptt_cv', 'gp_fixed', 'gp_fit')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def memory():
    """Windows process lifetime peak and current resident working set, in bytes."""
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
                    ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                    ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                    ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]
    c = Counters(); c.cb = ctypes.sizeof(c)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    psapi = ctypes.WinDLL('psapi', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(c), c.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return dict(working_set=int(c.WorkingSetSize), peak_working_set=int(c.PeakWorkingSetSize),
                commit=int(c.PagefileUsage), peak_commit=int(c.PeakPagefileUsage))


def worker(args):
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      MKL_THREADING_LAYER='SEQUENTIAL', NUMEXPR_NUM_THREADS='1')
    sys.path.insert(0, str(ROOT))
    import gc
    import warnings
    import numpy as np
    import torch
    import gpytorch
    from botorch.models import SingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from botorch.fit import fit_gpytorch_mll
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from pttbo.tt import FourierBasis
    from pttbo.infer import PTTRegressor
    from pttbo.functions import get_problem
    torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
    p = get_problem('rosenbrock', args.d)
    x = np.random.default_rng(args.seed).random((args.n, args.d))
    y = np.asarray(p(x), dtype=np.float64)
    xt = np.random.default_rng(args.seed + 100000).random((64, args.d))
    yt = np.asarray(p(xt), dtype=np.float64)

    def fit(n, limit, warnlist):
        if args.method.startswith('ptt'):
            model = PTTRegressor([FourierBasis(5, .25) for _ in range(args.d)], rank=4, method='lafull',
                                 prior='anova', seed=args.seed, maxiter=limit,
                                 beta=None if args.method == 'ptt_cv' else 100.)
            model.fit(x[:n], y[:n]); return model
        tx = torch.as_tensor(x[:n], dtype=torch.float64)
        ty = torch.as_tensor(y[:n], dtype=torch.float64).reshape(-1, 1)
        model = SingleTaskGP(tx, ty, outcome_transform=Standardize(m=1))
        if args.method == 'gp_fit':
            mll = ExactMarginalLogLikelihood(model.likelihood, model)
            with warnings.catch_warnings(record=True) as ws:
                warnings.simplefilter('always')
                fit_gpytorch_mll(mll, optimizer_kwargs={'options': {'maxiter': limit}})
            warnlist.extend(str(w.message) for w in ws)
        model.eval(); model.likelihood.eval(); return model

    def predict(model):
        if args.method.startswith('ptt'):
            return model.predict(xt)
        with torch.no_grad(), gpytorch.settings.max_cholesky_size(2000), gpytorch.settings.fast_pred_var(False):
            posterior = model.posterior(torch.as_tensor(xt, dtype=torch.float64))
            return (posterior.mean.reshape(-1).cpu().numpy(),
                    posterior.variance.clamp_min(0).sqrt().reshape(-1).cpu().numpy())

    result = dict(method=args.method, d=args.d, n=args.n, seed=args.seed, status='failed')
    try:
        warnings_seen = []
        with gpytorch.settings.max_cholesky_size(2000):
            warm = fit(min(8, args.n), 5 if args.method == 'gp_fit' else 20, [])
            predict(warm); del warm; gc.collect()
            before = memory()
            t0 = time.perf_counter(); model = fit(args.n, 100 if args.method == 'gp_fit' else 250, warnings_seen)
            t1 = time.perf_counter(); mu, sd = predict(model); t2 = time.perf_counter()
            mu2, sd2 = predict(model); t3 = time.perf_counter()
            after = memory()
        if not all(np.isfinite(a).all() for a in (mu, sd, mu2, sd2)):
            raise ValueError('nonfinite prediction')
        if not np.allclose(mu, mu2, rtol=1e-8, atol=1e-9) or not np.allclose(sd, sd2, rtol=1e-8, atol=1e-9):
            raise ValueError('repeat prediction differs')
        result.update(status='ok', fit_seconds=t1-t0, first_predict_seconds=t2-t1,
                      repeat_predict_seconds=t3-t2,
                      nrmse=float(np.sqrt(np.mean((mu-yt)**2)) / np.std(yt)),
                      mean_sd=float(np.mean(sd)), beta=float(model.beta_cv) if args.method.startswith('ptt') else None,
                      memory_before=before, memory_after=after,
                      peak_increment_above_baseline=max(0, after['peak_working_set']-before['working_set']),
                      fit_warnings=sorted(set(warnings_seen)))
    except Exception:
        result['error'] = traceback.format_exc()
        result['memory_after'] = memory()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(f"{args.method} d={args.d} n={args.n} seed={args.seed}: {result['status']}", flush=True)
    if result['status'] != 'ok':
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--worker', action='store_true')
    ap.add_argument('--method', choices=METHODS)
    ap.add_argument('--d', type=int)
    ap.add_argument('--n', type=int)
    ap.add_argument('--seed', type=int)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    if args.worker:
        if args.method is None or args.d is None or args.n is None or args.seed is None:
            ap.error('worker needs method, d, n and seed')
        worker(args); return
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    sizes = [20] if args.smoke else [20, 40, 150, 500, 1000]
    dims = [6] if args.smoke else [6, 10]
    seeds = [30] if args.smoke else [30, 31, 32]
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               MKL_THREADING_LAYER='SEQUENTIAL', NUMEXPR_NUM_THREADS='1', PYTHONIOENCODING='utf-8')
    version_cmd = ("import json,platform,importlib.metadata as m; "
                   "print(json.dumps(dict(python=platform.python_version(),**{p:m.version(p) for p in "
                   "('numpy','scipy','torch','gpytorch','botorch')})))")
    versions = json.loads(subprocess.run([sys.executable, '-c', version_cmd], env=env, check=True,
                                         capture_output=True, text=True).stdout)
    jobs = [(d,n,seed,m) for d in dims for n in sizes for seed in seeds for m in METHODS
            if m != 'ptt_cv' or n in (20,150)]
    random.Random(7391).shuffle(jobs)
    plan = dict(kind='isolated_cost_study', sizes=sizes, dimensions=dims, seeds=seeds,
                methods=list(METHODS), ptt_cv_sizes=[20,150], smoke=args.smoke,
                queries=64, ptt_rank=4, fourier_nf=5, ptt_maxiter=250, gp_maxiter=100,
                versions=versions, python=sys.executable,
                processor=os.environ.get('PROCESSOR_IDENTIFIER'), execution_order=[list(j) for j in jobs],
                code_sha256={f:digest(ROOT/f) for f in FILES})
    path = out / 'manifest.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != plan:
        raise ValueError('manifest mismatch')
    if not path.exists():
        path.write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')
    failures = []
    for i, (d,n,seed,method) in enumerate(jobs,1):
        dest = out / method / f'd{d}_n{n}_s{seed}.json'
        if dest.exists():
            r = json.loads(dest.read_text(encoding='utf-8'))
            if (r['d'],r['n'],r['seed'],r['method']) != (d,n,seed,method):
                raise ValueError('existing result identity mismatch')
            print(f'[{i}/{len(jobs)}] existing {method} d={d} n={n}: {r["status"]}', flush=True)
            if r['status'] != 'ok': failures.append(str(dest))
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(Path(__file__).resolve()), '--worker', '--output', str(dest),
               '--method',method,'--d',str(d),'--n',str(n),'--seed',str(seed)]
        try:
            proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
            print(f'[{i}/{len(jobs)}] {proc.stdout.strip()}', flush=True)
            if proc.returncode:
                failures.append(str(dest)); dest.with_suffix('.log').write_text(proc.stderr, encoding='utf-8')
        except subprocess.TimeoutExpired:
            failures.append(str(dest)); print(f'TIMEOUT {dest}', flush=True)
    if failures:
        raise SystemExit('Failed/timeout runs: ' + ', '.join(failures))
    print('Cost study completed.', flush=True)


if __name__ == '__main__':
    main()
