"""Run one reproducible synthetic benchmark with a shared initial design.

Use `prepare` in ttgp once, then `run` for each method in its designated environment.
Outputs are created exclusively: existing files are never overwritten.
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.stats import qmc
from pttbo.functions import get_problem

PROBLEMS = {
    'ackley10': ('ackley', 10, {}), 'griewank10': ('griewank', 10, {}),
    'levy10': ('levy', 10, {}), 'levy10_rot': ('levy', 10, {'rotate': True}),
    'michalewicz10': ('michalewicz', 10, {}), 'rastrigin10': ('rastrigin', 10, {}),
    'rosenbrock20': ('rosenbrock', 20, {}), 'dixonprice20': ('dixonprice', 20, {}),
    'levy20': ('levy', 20, {}), 'branin': ('branin', None, {}),
}


def problem_for(name):
    base, d, options = PROBLEMS[name]
    return get_problem(base, d, **options)


def save_new(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as handle:
        json.dump(obj, handle, indent=2, allow_nan=False)


def run_hebo(problem, design, budget, seed):
    import pandas as pd
    import torch
    from hebo.design_space.design_space import DesignSpace
    from hebo.optimizers.hebo import HEBO
    np.random.seed(seed)
    torch.manual_seed(seed)
    cols = [f'x{i}' for i in range(problem.d)]
    space = DesignSpace().parse([dict(name=c, type='num', lb=0., ub=1.) for c in cols])
    opt = HEBO(space, rand_sample=len(design), scramble_seed=seed)
    y = problem(design)
    opt.observe(pd.DataFrame(design, columns=cols), y.reshape(-1, 1))
    X, values, times = list(design.copy()), list(y), [0.] * len(design)
    while len(values) < budget:
        t0 = time.time()
        proposal = opt.suggest(n_suggestions=1)
        candidate = proposal[cols].to_numpy(dtype=float)
        obs = problem(candidate)
        opt.observe(proposal, obs.reshape(-1, 1))
        X.append(candidate[0]); values.append(obs[0]); times.append(time.time() - t0)
    return dict(X=np.asarray(X), y=np.asarray(values), t=times)


def run_saas(problem, design, budget, seed, warmup, samples, thinning, max_tree_depth):
    import torch
    from botorch.acquisition.logei import qLogExpectedImprovement
    from botorch.fit import fit_fully_bayesian_model_nuts
    from botorch.models.fully_bayesian import SaasFullyBayesianSingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from botorch.optim import optimize_acqf
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    X = torch.tensor(design, dtype=torch.double)
    y = problem(design)
    times = [0.] * len(design)
    while len(y) < budget:
        t0 = time.time()
        Y = torch.tensor(-y, dtype=torch.double).reshape(-1, 1)
        model = SaasFullyBayesianSingleTaskGP(X, Y, outcome_transform=Standardize(m=1))
        fit_fully_bayesian_model_nuts(model, warmup_steps=warmup, num_samples=samples,
                                     thinning=thinning, max_tree_depth=max_tree_depth,
                                     seed=seed + len(y), disable_progbar=True)
        acq = qLogExpectedImprovement(model=model, best_f=Y.max())
        bounds = torch.stack([torch.zeros(problem.d, dtype=torch.double),
                              torch.ones(problem.d, dtype=torch.double)])
        cand, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=10, raw_samples=512)
        X = torch.cat((X, cand.detach()))
        y = np.append(y, problem(cand.detach().numpy()))
        times.append(time.time() - t0)
        print(f'saasbo {len(y)}/{budget}: best={min(y):.6g}', flush=True)
    return dict(X=X.numpy(), y=y, t=times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--problem', choices=PROBLEMS, required=True)
    prep.add_argument('--seed', type=int, required=True)
    prep.add_argument('--n-init', type=int, default=20)
    prep.add_argument('--output', type=Path, required=True)
    run = sub.add_parser('run')
    run.add_argument('--design', type=Path, required=True)
    run.add_argument('--method', choices=['tt_tr', 'bt_turbo', 'bt_logei', 'saasbo', 'hebo'], required=True)
    run.add_argument('--budget', type=int, required=True)
    run.add_argument('--output', type=Path, required=True)
    run.add_argument('--saas-warmup', type=int, default=512)
    run.add_argument('--saas-samples', type=int, default=256)
    run.add_argument('--saas-thinning', type=int, default=16)
    run.add_argument('--saas-max-tree-depth', type=int, default=6)
    args = parser.parse_args()
    if args.command == 'prepare':
        if args.n_init < 2 or args.seed < 0:
            parser.error('n-init must be >= 2 and seed non-negative')
        p = problem_for(args.problem)
        m = int(np.ceil(np.log2(args.n_init)))
        X = qmc.Sobol(p.d, scramble=True, seed=args.seed).random_base2(m)[:args.n_init]
        save_new(args.output, dict(problem=args.problem, seed=args.seed, n_init=args.n_init, X=X.tolist()))
        print(f'Created {args.output}', flush=True)
        return

    if args.output.exists():
        raise FileExistsError(f'{args.output} already exists')
    data = json.loads(args.design.read_text(encoding='utf-8'))
    p, seed = problem_for(data['problem']), int(data['seed'])
    from pttbo.bo import validate_initial_design
    X = validate_initial_design(data['X'], int(data['n_init']), p.d, args.budget)
    if (args.saas_warmup < 1 or args.saas_samples < 1 or args.saas_max_tree_depth < 1
            or not 1 <= args.saas_thinning <= args.saas_samples):
        parser.error('invalid SAAS warmup/samples/thinning/tree depth')
    started = time.time()
    if args.method == 'hebo':
        result = run_hebo(p, X, args.budget, seed)
    elif args.method == 'saasbo':
        result = run_saas(p, X, args.budget, seed, args.saas_warmup, args.saas_samples,
                          args.saas_thinning, args.saas_max_tree_depth)
    elif args.method == 'tt_tr':
        from pttbo.bo import run_bo
        result = run_bo(p, 'tt_eilf', args.budget, len(X), seed, tr=True,
                        rank=2 if p.d > 12 else 4, initial_X=X)
    else:
        from pttbo.bo_botorch import run_botorch
        result = run_botorch(p, args.method, args.budget, len(X), seed, initial_X=X)
    versions = {}
    for name in ('numpy', 'scipy', 'torch', 'botorch', 'gpytorch', 'jax', 'jaxlib', 'numpyro', 'HEBO', 'pymoo'):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            pass
    settings = {'saas_warmup': args.saas_warmup, 'saas_samples': args.saas_samples,
                'saas_thinning': args.saas_thinning, 'saas_max_tree_depth': args.saas_max_tree_depth}
    root = Path(__file__).resolve().parents[1]
    code_hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in
                   ('experiments/run_baseline.py', 'pttbo/functions.py', 'pttbo/bo.py',
                    'pttbo/bo_botorch.py', 'pttbo/infer.py', 'pttbo/tt.py')}
    record = dict(problem=data['problem'], method=args.method, seed=seed, n_init=len(X), budget=args.budget,
                  X=np.asarray(result['X']).tolist(), y=np.asarray(result['y']).tolist(),
                  t=list(map(float, result['t'])), fopt=p.fopt, wall=time.time()-started,
                  settings=settings if args.method == 'saasbo' else {}, versions=versions,
                  python=platform.python_version(), platform=platform.platform(), code_sha256=code_hashes)
    save_new(args.output, record)
    print(f'{args.method}: best={min(record["y"]):.6g}; saved {args.output}', flush=True)


if __name__ == '__main__':
    main()
