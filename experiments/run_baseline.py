"""Run one reproducible benchmark with a shared initial design.

Use `prepare` in ttgp once, then `run` for each method in its designated environment.
Outputs are created exclusively: existing files are never overwritten.
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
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
APPLIED = ('lasso_diabetes', 'lasso_breast', 'hgb_breast', 'hgb_digits', 'lj6_soft', 'pendulum',
           'cu6_emt', 'lassobench_diabetes', 'lassobench_breast',
           'uci_airfoil', 'uci_wine_red', 'uci_abalone', 'uci_concrete',
           'uci_auto_mpg', 'uci_real_estate', 'uci_yacht', 'uci_forest_fires', 'uci_energy', 'uci_power_plant')


def safe_platform():
    """Avoid WMI timeouts while recording metadata under high Windows concurrency."""
    if sys.platform == 'win32':
        v = sys.getwindowsversion()
        return f'Windows-{v.major}.{v.minor}.{v.build}-{os.environ.get("PROCESSOR_ARCHITECTURE", "unknown")}'
    return platform.platform()


def problem_for(name, split_seed=None):
    if name in APPLIED:
        from pttbo.applied import get_applied_problem
        return get_applied_problem(name, split_seed=split_seed)
    if split_seed is not None:
        raise ValueError('split_seed is supported only for selected applied problems')
    base, d, options = PROBLEMS[name]
    return get_problem(base, d, **options)


def save_new(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as handle:
        json.dump(obj, handle, indent=2, allow_nan=False)


class ExternalObjective:
    """Evaluate every point in a common Python environment via a line protocol."""
    def __init__(self, problem, python, split_seed=None):
        self.name, self.d, self.fopt = problem.name, problem.d, problem.fopt
        cmd = [python, '-u', str(Path(__file__).resolve()), 'eval-server', '--problem', problem.name]
        if split_seed is not None:
            cmd.extend(['--split-seed', str(split_seed)])
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True, encoding='utf-8', bufsize=1)
        self.proc.stdin.write('{"metadata":true}\n')
        self.proc.stdin.flush()
        reply = self.proc.stdout.readline()
        if not reply:
            raise RuntimeError('objective evaluator failed to start')
        self.metadata = json.loads(reply)['metadata']

    def __call__(self, U):
        self.proc.stdin.write(json.dumps(np.atleast_2d(U).tolist(), allow_nan=False) + '\n')
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError('objective evaluator stopped unexpectedly')
        response = json.loads(line)
        if 'error' in response:
            raise RuntimeError(f'objective evaluator: {response["error"]}')
        return np.asarray(response['y'], dtype=float)

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=30)
        self.proc.stdout.close()


class CheckedObjective:
    """Check the actual initial evaluations before any optimization step."""
    def __init__(self, problem, design, expected):
        self.problem, self.design, self.expected = problem, design, expected
        self.name, self.d, self.fopt = problem.name, problem.d, problem.fopt
        self.checked = False

    def __call__(self, U):
        points = np.atleast_2d(U)
        values = self.problem(points)
        if not self.checked:
            n = len(self.design)
            if len(points) < n or not np.array_equal(points[:n], self.design):
                raise RuntimeError('method did not evaluate the shared initial design first')
            if not np.allclose(values[:n], self.expected, rtol=1e-6, atol=1e-8):
                raise RuntimeError('Initial objective values differ from design file; check evaluator environment')
            self.checked = True
        return values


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
    prep.add_argument('--problem', choices=[*PROBLEMS, *APPLIED], required=True)
    prep.add_argument('--seed', type=int, required=True)
    prep.add_argument('--split-seed', type=int)
    prep.add_argument('--n-init', type=int, default=20)
    prep.add_argument('--output', type=Path, required=True)
    run = sub.add_parser('run')
    run.add_argument('--design', type=Path, required=True)
    run.add_argument('--method', choices=['tt_tr', 'tt_tr_dual', 'tt_tr_sd05', 'tt_tr_cold', 'tt_tr_beta12', 'tt_tr_cold_beta12', 'tt_tr_mixed', 'tt_tr_multiscale', 'tt_tr_transport', 'tt_tr_fixedbeta', 'tt_tr_beta30', 'tt_tr_beta3', 'bt_turbo', 'bt_logei', 'saasbo', 'hebo', 'random'], required=True)
    run.add_argument('--budget', type=int, required=True)
    run.add_argument('--output', type=Path, required=True)
    run.add_argument('--saas-warmup', type=int, default=512)
    run.add_argument('--saas-samples', type=int, default=256)
    run.add_argument('--saas-thinning', type=int, default=16)
    run.add_argument('--saas-max-tree-depth', type=int, default=6)
    score = sub.add_parser('score-test', help='Evaluate one final selected configuration on held-out data')
    score.add_argument('--result', type=Path, required=True)
    score.add_argument('--output', type=Path, required=True)
    server = sub.add_parser('eval-server', help=argparse.SUPPRESS)
    server.add_argument('--problem', choices=[*PROBLEMS, *APPLIED], required=True)
    server.add_argument('--split-seed', type=int)
    run.add_argument('--evaluator-python', help='Evaluate objective in this Python environment')
    args = parser.parse_args()
    if args.command == 'eval-server':
        problem = problem_for(args.problem, args.split_seed)
        for line in sys.stdin:
            try:
                request = json.loads(line)
                if isinstance(request, dict) and request.get('metadata'):
                    info = {'python': platform.python_version()}
                    for package in ('numpy', 'scipy', 'scikit-learn', 'gymnasium', 'ase', 'celer', 'sparse_ho', 'libsvmdata'):
                        try:
                            info[package] = version(package)
                        except PackageNotFoundError:
                            pass
                    response = {'metadata': info}
                else:
                    response = {'y': problem(request).tolist()}
            except Exception as exc:
                response = {'error': f'{type(exc).__name__}: {exc}'}
            print(json.dumps(response, allow_nan=False), flush=True)
        return
    if args.command == 'score-test':
        data = json.loads(args.result.read_text(encoding='utf-8'))
        p = problem_for(data['problem'], data.get('split_seed'))
        if not hasattr(p, 'score_test'):
            parser.error('this problem has no held-out test score')
        index = int(np.argmin(data['y']))
        value = p.score_test(data['X'][index])
        save_new(args.output, dict(problem=data['problem'], method=data['method'], seed=data['seed'],
                                   split_seed=data.get('split_seed'), selected_index=index,
                                   validation_loss=data['y'][index], test_loss=value,
                                   split_info=getattr(p, 'split_info', None)))
        print(f'Held-out loss: {value:.6g}; saved {args.output}', flush=True)
        return
    if args.command == 'prepare':
        if args.n_init < 2 or args.seed < 0:
            parser.error('n-init must be >= 2 and seed non-negative')
        p = problem_for(args.problem, args.split_seed)
        m = int(np.ceil(np.log2(args.n_init)))
        X = qmc.Sobol(p.d, scramble=True, seed=args.seed).random_base2(m)[:args.n_init]
        initial_y = p(X)
        save_new(args.output, dict(problem=args.problem, seed=args.seed, split_seed=args.split_seed, n_init=args.n_init,
                                   split_info=getattr(p, 'split_info', None),
                                   X=X.tolist(), initial_y=np.asarray(initial_y).tolist()))
        print(f'Created {args.output}', flush=True)
        return

    if args.output.exists():
        raise FileExistsError(f'{args.output} already exists')
    data = json.loads(args.design.read_text(encoding='utf-8'))
    split_seed = data.get('split_seed')
    p, seed = problem_for(data['problem'], split_seed), int(data['seed'])
    from pttbo.bo import validate_initial_design
    X = validate_initial_design(data['X'], int(data['n_init']), p.d, args.budget)
    if (args.saas_warmup < 1 or args.saas_samples < 1 or args.saas_max_tree_depth < 1
            or not 1 <= args.saas_thinning <= args.saas_samples):
        parser.error('invalid SAAS warmup/samples/thinning/tree depth')
    started = time.time()
    external = ExternalObjective(p, args.evaluator_python, split_seed) if args.evaluator_python else None
    objective = external or p
    if 'initial_y' in data:
        objective = CheckedObjective(objective, X, data['initial_y'])
    try:
        if args.method == 'random':
            rest = np.random.default_rng(seed + 123456).random((args.budget - len(X), p.d))
            all_x = np.vstack((X, rest))
            initial_y = objective(X)
            more_y, times = [], [0.] * len(X)
            for point in rest:
                t0 = time.time()
                more_y.append(float(objective(point[None, :])[0]))
                times.append(time.time() - t0)
            result = dict(X=all_x, y=np.r_[initial_y, more_y], t=times)
        elif args.method == 'hebo':
            result = run_hebo(objective, X, args.budget, seed)
        elif args.method == 'saasbo':
            result = run_saas(objective, X, args.budget, seed, args.saas_warmup, args.saas_samples,
                              args.saas_thinning, args.saas_max_tree_depth)
        elif args.method in ('tt_tr', 'tt_tr_dual', 'tt_tr_sd05', 'tt_tr_cold', 'tt_tr_beta12', 'tt_tr_cold_beta12', 'tt_tr_mixed', 'tt_tr_multiscale', 'tt_tr_transport', 'tt_tr_fixedbeta', 'tt_tr_beta30', 'tt_tr_beta3'):
            from pttbo.bo import run_bo
            if args.method == 'tt_tr_mixed' and not data['problem'].startswith('uci_'):
                raise ValueError('mixed integer bounds currently defined only for UCI HGB tasks')
            result = run_bo(objective, 'tt_eilf', args.budget, len(X), seed, tr=True,
                            rank=2 if p.d > 12 else 4, initial_X=X,
                            beta_every=30 if args.method == 'tt_tr_beta30' else 15,
                            tt_kw=({'lafull_solver': 'dual'} if args.method == 'tt_tr_dual' else
                                   {'beta': 100.0} if args.method == 'tt_tr_fixedbeta' else
                                   {'beta_grid': (3., 30., 300.)} if args.method == 'tt_tr_beta3' else None),
                            tr_sd_scale=0.5 if args.method == 'tt_tr_sd05' else 1.0,
                            tr_cold=args.method in ('tt_tr_cold', 'tt_tr_cold_beta12'),
                            tr_beta_early=args.method in ('tt_tr_beta12', 'tt_tr_cold_beta12'),
                            tr_integer_bounds=[None, None, (40, 150), (5, 40), (5, 50), (64, 255)]
                            if args.method == 'tt_tr_mixed' else None,
                            tr_multiscale=args.method == 'tt_tr_multiscale', tr_transport=args.method == 'tt_tr_transport')
        else:
            from pttbo.bo_botorch import run_botorch
            result = run_botorch(objective, args.method, args.budget, len(X), seed, initial_X=X)
    finally:
        if external:
            external.close()
    if isinstance(objective, CheckedObjective) and not objective.checked:
        raise RuntimeError('method did not evaluate its initial design')
    versions = {}
    for name in ('numpy', 'scipy', 'scikit-learn', 'gymnasium', 'ase', 'celer', 'sparse_ho', 'libsvmdata', 'torch', 'botorch', 'gpytorch', 'jax', 'jaxlib', 'numpyro', 'HEBO', 'pymoo'):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            pass
    settings = {'saas_warmup': args.saas_warmup, 'saas_samples': args.saas_samples,
                'saas_thinning': args.saas_thinning, 'saas_max_tree_depth': args.saas_max_tree_depth}
    root = Path(__file__).resolve().parents[1]
    code_hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in
                   ('experiments/run_baseline.py', 'pttbo/functions.py', 'pttbo/applied.py', 'pttbo/bo.py',
                    'pttbo/bo_botorch.py', 'pttbo/infer.py', 'pttbo/tt.py')}
    record = dict(problem=data['problem'], method=args.method, seed=seed, split_seed=split_seed,
                  split_info=getattr(p, 'split_info', None), n_init=len(X), budget=args.budget,
                  X=np.asarray(result['X']).tolist(), y=np.asarray(result['y']).tolist(),
                  t=list(map(float, result['t'])), fopt=p.fopt, wall=time.time()-started,
                  settings=settings if args.method == 'saasbo' else ({'tr_sd_scale': 0.5} if args.method == 'tt_tr_sd05' else
                    {'integer_bounds': [None, None, [40, 150], [5, 40], [5, 50], [64, 255]]} if args.method == 'tt_tr_mixed' else
                    {'ell': [0.15, 0.50], 'weights': [0.5, 0.5]} if args.method == 'tt_tr_multiscale' else
                    {'transport_probes': 64, 'transport_check': 32, 'transport_maxiter': 100} if args.method == 'tt_tr_transport' else
                    {'beta': 100.0} if args.method == 'tt_tr_fixedbeta' else
                    {'lafull_solver': 'dual'} if args.method == 'tt_tr_dual' else
                    {'beta_every': 30} if args.method == 'tt_tr_beta30' else
                    {'beta_grid': [3., 30., 300.]} if args.method == 'tt_tr_beta3' else
                    {'tr_cold': args.method in ('tt_tr_cold', 'tt_tr_cold_beta12'), 'tr_beta_early': args.method in ('tt_tr_beta12', 'tt_tr_cold_beta12')}
                    if args.method in ('tt_tr_cold', 'tt_tr_beta12', 'tt_tr_cold_beta12') else {}), versions=versions,
                  python=platform.python_version(), platform=safe_platform(), code_sha256=code_hashes,
                  evaluator_python=args.evaluator_python,
                  evaluator_metadata=external.metadata if external else None,
                  transport_diagnostics=result.get('transport'))
    save_new(args.output, record)
    print(f'{args.method}: best={min(record["y"]):.6g}; saved {args.output}', flush=True)


if __name__ == '__main__':
    main()
