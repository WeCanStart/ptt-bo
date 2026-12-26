"""Frozen comparison of TT parametrizations, reconstruction and finite-menu search."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

from hashlib import sha256
from pathlib import Path
import json
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent/'tmp/tt_structure'
SEEDS = range(4100, 4116)
SYNTH = ('mid', 'shift', 'oblique', 'stationary', 'chain', 'permuted', 'gate12', 'additive')
REAL = ('diabetes', 'breast')
TRANSFER = ('swnir-spectra', 'indian-pines', 'amino', 'flow', 'carphone')
TTS = ('tt', 'qtt', 'qtt-level', 'spline', 'tucker', 'hybrid')
ARMS = (*TTS, 'gp', 'trees')
BO = (*ARMS, 'gp-ei', 'tt-greedy', 'tucker-greedy', 'hybrid-greedy', 'random', 'local')
BUDGETS = (32, 64, 128, 256, 512, 1024)


def load_modules():
    global np, torch, MultiTT, SHAPES, Ridge, points, surface, update, kernel
    global write_json, read_json, sc
    import numpy as np
    import torch
    torch.set_num_threads(1)
    import run_completion_scaling as sc
    from pttbo.multiscale_tt import MultiTT
    from structure_tasks import SHAPES, Ridge, points, surface
    from scaling_gp import update, kernel
    from run_completion_transfer import write_json, read_json
    assert set(SHAPES) == set(SYNTH + REAL)


class GP:
    def __init__(self, shape):
        self.size = np.array(shape)-1
        self.p = np.r_[np.full(len(shape), np.sqrt(2)+np.log(len(shape))/2-1), 0., np.log(.001)]
        self.count = len(self.p)

    def fit(self, x, y, steps):
        from scipy.linalg import cholesky, cho_solve
        xx = x/self.size
        self.y0, self.ys = y.mean(), y.std()+1e-12
        if len(y) <= 32 or len(y) % 16 == 0:
            self.p, _ = update(xx, y, self.p, maxiter=20)
        self.lengths = np.exp(self.p[:-2])
        self.signal, noise = np.exp(self.p[-2:])
        self.u = xx/self.lengths
        k = kernel(self.u, self.u, self.signal)
        k.flat[::len(k)+1] += noise+1e-8
        self.l = cholesky(k, lower=True)
        self.alpha = cho_solve((self.l, True), (y-self.y0)/self.ys)

    def predict(self, x):
        from scipy.linalg import solve_triangular
        k = kernel(self.u, x/self.size/self.lengths, self.signal)
        v = solve_triangular(self.l, k, lower=True)
        return self.y0+self.ys*(self.alpha@k), self.ys**2*np.maximum(self.signal-(v*v).sum(0), 0.)


class Trees:
    def __init__(self, seed):
        from sklearn.ensemble import ExtraTreesRegressor
        self.forest = ExtraTreesRegressor(n_estimators=64, random_state=seed, n_jobs=1)
        self.count = None

    def fit(self, x, y, steps):
        self.forest.fit(x, y)

    def predict(self, x):
        v = np.stack([t.predict(x) for t in self.forest.estimators_])
        return v.mean(0), v.var(0)


def model_for(method, shape, axes, seed):
    if method.startswith('gp'):
        return GP(shape)
    if method == 'trees':
        return Trees(seed)
    if method in ('random', 'local'):
        return None
    if method == 'matched':
        target = MultiTT(shape, axes, seed, 'tucker').count
        models = [MultiTT(shape, axes, seed, 'tt', rank=r) for r in range(2, 8)]
        return min(models, key=lambda a: abs(a.count-target))
    return MultiTT(shape, axes, seed, method.split('-greedy')[0])


def checked(model, x):
    m, v = model.predict(x)
    if not np.all(np.isfinite(m+v)) or np.any(v < -1e-10):
        raise ValueError('Invalid moments')
    return m, np.sqrt(np.maximum(v, 0.))


def task_data(stage, name, seed):
    if stage == 'transfer':
        a = sc.old(name, seed, 'tt')
        x, y, test, target = sc.data(name, seed, a)
        return (a['shape'], a['ordered'], x, y, test, target, a['location'], a['scale'],
                sc.signature(sc.extend(a), a['test']))
    shape = SHAPES[name]
    x = points(shape, seed, 2048 if stage == 'fit' else 4096, 201 if stage == 'fit' else 202)
    key = sha256(x.astype('<i8').tobytes()).hexdigest()
    task = Ridge(name, seed) if name in REAL else None
    y = task.score(x) if task else surface(name, seed, x)
    if stage == 'bo':
        return shape, x, y, task, key
    loc, scale = y[:32].mean(), max(y[:32].std(), 1e-10)
    return (shape, tuple(range(len(shape))), x[:1024], (y[:1024]-loc)/scale,
            x[1024:], y[1024:], loc, scale, key)


def completion(data, method, seed, transfer):
    shape, axes, x, y, test, target, loc, scale, key = data
    model = model_for(method, shape, axes, seed)
    ck = {}
    start = time.process_time()
    for n in (sc.BUDGETS if transfer else BUDGETS):
        model.fit(x[:n], y[:n], 100 if n == 32 else 35)
        mean, sd = checked(model, test)
        residual = loc + scale*mean - target
        denom = target if transfer else target-target.mean()
        err = np.linalg.norm(residual)/np.linalg.norm(denom)
        train_mean = model.predict(x[:n])[0]
        train = np.linalg.norm(loc+scale*train_mean-(loc+scale*y[:n]))/np.sqrt(n)
        ck[str(n)] = dict(error=float(err), cpu=time.process_time()-start,
                          train_rmse=float(train), test_rmse=float(np.sqrt(np.mean(residual**2))),
                          coverage90=float(np.mean(abs(residual)<=1.644854*sd*scale)))
    return dict(checkpoints=ck, parameters=model.count, mask=key)


def search(data, method, seed):
    from scipy.special import ndtr
    shape, x, values, task, key = data
    model = model_for(method, shape, tuple(range(len(shape))), seed)
    history = list(range(32))
    y0, ys = values[:32].mean(), max(values[:32].std(), 1e-10)
    rng = np.random.default_rng([seed, 81])
    start = time.process_time()
    for n in range(32, 128, 4):
        ids = np.array(history)
        candidates = np.setdiff1d(np.arange(len(x)), ids)
        y = (values[ids]-y0)/ys
        if method == 'random':
            chosen = rng.choice(candidates, 4, replace=False)
        elif method == 'local':
            center = x[ids[y.argmax()]]
            dist = (((x[candidates]-center)/(np.asarray(shape)-1))**2).sum(1)
            near = candidates[np.argsort(dist)[:3]]
            chosen = np.r_[near, rng.choice(np.setdiff1d(candidates, near))]
        else:
            model.fit(x[ids], y, 100 if n == 32 else 8)
            m, s = checked(model, x[candidates])
            if method == 'gp-ei':
                diff = m-y.max()
                z = diff/np.maximum(s, 1e-15)
                score = diff*ndtr(z) + s*np.exp(-.5*z*z)/np.sqrt(2*np.pi)
            else:
                score = m if method.endswith('greedy') else m+s
            chosen = candidates[np.argsort(-score, kind='stable')[:4]]
        history.extend(map(int, chosen))
    assert len(set(history)) == 128
    # Values at unqueried candidates first affect the evaluation here.
    seen = values[history]
    gap = (values.max()-np.maximum.accumulate(seen))/np.ptp(values)
    result = dict(mask=key, history=history, regret=gap.tolist(), best=float(seen.max()),
                  cpu=time.process_time()-start)
    if task:
        result['test_mse'] = float(-task.score(x[[history[seen.argmax()]]], test=True)[0])
    return result


def path_for(stage, name, seed, method):
    return OUT/stage/f'{name}_{seed}_{method}.json'


def methods(stage, name):
    choices = (TTS[1:] if stage == 'transfer' else BO if stage == 'bo' else ARMS)
    if stage != 'bo':
        choices = (*choices, 'matched')
    # With four levels per axis the hybrid has no split and equals Tucker.
    return [m for m in choices if not (name in ('chain', 'permuted', 'additive', 'breast')
                                       and m.startswith('hybrid'))]


def entry(stage, name, seed, method, data, timed=False):
    path = path_for(stage, name, seed, method)
    if path.exists():
        if read_json(path)['mask'] != data[-1]:
            raise ValueError(f'Incompatible cached observations in {path}')
        return
    if method == 'matched':
        size = model_for(method, data[0], data[1], seed).count
        if size == MultiTT(data[0], data[1], seed, 'tt').count:
            if stage == 'transfer':
                ref = read_json(sc.path_for(name, seed, 'tt'))
                assert ref['mask'] == data[-1]
                result = dict(mask=ref['mask'], parameters=size, checkpoints={
                    k: dict(error=v['relative']) for k,v in ref['checkpoints'].items()})
            else:
                result = read_json(path_for(stage, name, seed, 'tt'))
            result.update(stage=stage, name=name, seed=seed, method=method, reused='tt')
            write_json(path, result)
            return
    start = time.perf_counter()
    if stage == 'bo':
        result = search(data, method, seed)
    else:
        result = completion(data, method, seed, stage == 'transfer')
    write_json(path, dict(stage=stage, name=name, seed=seed, method=method,
                          wall=time.perf_counter()-start, **result))
    if timed:
        print(stage, name, seed, method, round(time.perf_counter()-start, 3), flush=True)


def jobs():
    # Complete matched panels for all families before allocating the next replicate.
    for i, seed in enumerate(SEEDS):
        for name in (*SYNTH, *REAL):
            for stage in ('fit', 'bo'):
                yield stage, name, seed
        for name in TRANSFER:
            yield 'transfer', name, 640+i


def worker():
    load_modules()
    for line in sys.stdin:
        stage, name, seed = json.loads(line)
        try:
            data = task_data(stage, name, seed)
            for method in methods(stage, name):
                try:
                    entry(stage, name, seed, method, data)
                except Exception:
                    traceback.print_exc()
            print('DONE', flush=True)
        except Exception:
            traceback.print_exc()
            print('FAILED', flush=True)


def pilot():
    load_modules()
    sc.validate()
    for stage, name, seed, choices in [
            ('fit', 'mid', 4100, ARMS), ('fit', 'breast', 4100, ['tt', 'qtt', 'gp']),
            ('bo', 'gate12', 4100, ['gp', 'hybrid', 'local']),
            ('bo', 'diabetes', 4100, ['trees', 'tt', 'random']),
            ('transfer', 'flow', 640, ['spline'])]:
        data = task_data(stage, name, seed)
        for method in choices:
            entry(stage, name, seed, method, data, timed=True)


if __name__ == '__main__':
    if '--worker' in sys.argv:
        worker()
    elif '--pilot' in sys.argv:
        pilot()
