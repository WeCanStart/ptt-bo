"""Fit independent TT entry moments directly and measure out-of-sample spread."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pttbo.torch_discrete import IndependentDiscreteTT, expected_squared_error

SHAPE = (6, 6, 6, 6)
SEEDS = (9100, 9101, 9102, 9103, 9104)
METHODS = ('mean_only', 'moments')
CASES = {'unseen_combinations': (False, 160, 800), 'unseen_slice': (True, 160, 800),
         'dense_unseen_combinations': (False, 600, 1000)}


def build_task(seed, missing_slice, n_train):
    grid = np.indices(SHAPE).reshape(4, -1).T
    z = 2. * grid / (np.asarray(SHAPE) - 1) - 1.
    rng = np.random.default_rng(seed)
    slopes = rng.uniform(.25, .65, size=(2, 4))
    y = np.prod(1. + slopes[0] * z, axis=1) + .4 * np.prod(.8 - slopes[1] * z + .2 * z ** 2, axis=1)
    available = np.flatnonzero(grid[:, 0] != SHAPE[0] - 1) if missing_slice else np.arange(len(grid))
    train = rng.choice(available, n_train, replace=False)
    for axis, cardinality in enumerate(SHAPE):
        assert len(np.unique(grid[train, axis])) == cardinality - (missing_slice and axis == 0)
    test = np.flatnonzero(grid[:, 0] == SHAPE[0] - 1) if missing_slice else np.setdiff1d(available, train)
    y = (y - y[train].mean()) / y[train].std()
    return grid, y, train, test


def metrics(mean, var, y):
    sd = np.sqrt(np.maximum(var, 0.))
    error = np.abs(mean - y)
    return dict(rmse=float(np.sqrt(np.mean(error ** 2))), mean_sd=float(sd.mean()),
                max_sd=float(sd.max()), within_twice_sd=float(np.mean(error <= 2 * sd)))


def fit(grid, y, train, test, seed, method, epochs):
    x, t = torch.as_tensor(grid, dtype=torch.long), torch.from_numpy(y)
    model = IndependentDiscreteTT(SHAPE, rank=3, seed=seed)
    scripted = torch.jit.script(model)
    optimizer = torch.optim.Adam(scripted.parameters(), lr=.025)
    steps = {}
    for i in range(epochs + 1):
        if i in (0, 100, 400, epochs):
            with torch.no_grad():
                pred, sigma2 = (z.numpy() for z in scripted(x))
            steps[str(i)] = dict(train=metrics(pred[train], sigma2[train], y[train]),
                                 test=metrics(pred[test], sigma2[test], y[test]))
        if i == epochs:
            break
        optimizer.zero_grad(set_to_none=True)
        mu, var = scripted(x[train])
        objective = expected_squared_error(mu, var, t[train]) if method == 'moments' else (mu-t[train]).square().mean()
        objective.backward()
        optimizer.step()

    return dict(checkpoints=steps, test_mean=pred[test].tolist(), test_variance=sigma2[test].tolist(),
                core_means=[p.detach().tolist() for p in model.means],
                entry_variances=[p.detach().square().tolist() for p in model.scales])


def summary(rows):
    reported = {}
    for case, (_, _, epochs) in CASES.items():
        reported[case] = {}
        subset = [r for r in rows if r['case'] == case]
        for m in METHODS:
            s = [r['models'][m]['checkpoints'][str(epochs)] for r in subset]
            reported[case][m] = {}
            for block in ('train', 'test'):
                reported[case][m][block] = {k: float(np.median([r[block][k] for r in s])) for k in s[0][block]}
    return reported


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for case, (missing, n_train, epochs) in CASES.items():
        for seed in SEEDS:
            grid, y, train, test = build_task(seed, missing, n_train)
            models = {m: fit(grid, y, train, test, seed, m, epochs) for m in METHODS}
            rows.append(dict(case=case, seed=seed, models=models, train=train.tolist(),
                             test=test.tolist(), target=y.tolist()))
    report = summary(rows)
    paths = ('pttbo/torch_discrete.py', 'experiments/run_discrete_tt_moments.py')
    manifest = dict(torch=torch.__version__, numpy=np.__version__, shape=SHAPE, cases=CASES,
                    seeds=SEEDS, methods=METHODS,
                    hashes={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths})
    for name, data in (('summary.json', report), ('manifest.json', manifest)):
        (args.output / name).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    path = args.output / 'runs.zip'
    with ZipFile(path, 'w', compression=ZIP_DEFLATED) as out:
        for row in rows:
            out.writestr(f"{row['case']}_{row['seed']}.json", json.dumps(row, allow_nan=False))
    with ZipFile(path) as ar:
        assert ar.testzip() is None
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
