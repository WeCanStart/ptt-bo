"""Paired, sequential active completion on discrete tensors."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pttbo.completion_baselines import (AlternatingFactorization, GradientFactorization,
                                        StreamingBayesianCP, StreamingSparseTucker)
from pttbo.tensor_completion import (BasisMeanTT, CoordinateTT, FitConfig, GradientTT, StructuredStreamingTT,
                                     acquisition_score, additive_design, main_effects)
from pttbo.completion_calibration import calibration_metrics, gaussian_intervals, nearest_scale


@lru_cache(maxsize=8)
def load_tensor(name, source, seed):
    rng = np.random.default_rng(seed)
    if name == 'paper-synthetic':
        shape = (20, 20, 20, 20)
        ranks = (1, 3, 3, 3, 1)
        cores = [rng.uniform(size=(n, a, b)) for n, a, b in zip(shape, ranks, ranks[1:])]
        values = np.einsum('ia,jab,kbc,lc->ijkl', cores[0][:, 0], cores[1], cores[2], cores[3][:, :, 0])
        noisy = values + rng.normal(0, 0.1 * values.std(), values.shape)
        return noisy, values, ()
    if name.startswith('synthetic'):
        shape = (9, 12, 14)
        z = np.indices(shape) / (np.asarray(shape)[:, None, None, None] - 1)
        offsets = rng.uniform(-0.2, 0.2, size=(3, 3))
        values = np.prod(np.cos(np.pi * (z + offsets[0, :, None, None, None])), axis=0)
        values += 0.75 * np.prod(np.sin(np.pi * (z + offsets[1, :, None, None, None])), axis=0)
        values += 0.5 * np.prod(z + offsets[2, :, None, None, None], axis=0)
        ordered = tuple(range(3))
        if name == 'synthetic-shuffled':
            for axis, n in enumerate(shape):
                values = np.take(values, rng.permutation(n), axis=axis)
            ordered = ()
        noisy = values + rng.normal(0, 0.05 * values.std(), shape)
        return noisy, values, ordered
    if not source:
        raise ValueError(f'{name} requires --source')
    path = Path(source)
    if name.startswith('carphone') and path.suffix == '.y4m':
        values = read_carphone(path, short=name == 'carphone-small')
    elif path.suffix == '.mat':
        from scipy.io import loadmat
        shapes = {'flow': ((12, 100, 89), (12, 89, 100)),
                  'amino': ((5, 201, 61), (5, 61, 201)),
                  'swnir': ((301, 241, 8),),
                  'swnir-spectra': ((301, 241, 8),)}[name]
        values, = (v for v in loadmat(path).values() if isinstance(v, np.ndarray)
                   and v.shape in shapes)
        if values.shape != shapes[0]:
            values = values.transpose(0, 2, 1)
    else:
        values = np.load(path, allow_pickle=False)
    if name == 'swnir-spectra':
        expected = np.arange(800, 1101)[:, None]
        if values.shape != (301, 241, 8) or not np.all(values[:, 0, :] == expected):
            raise ValueError('SW-NIR source has an unexpected wavelength grid or shape')
        values = values[:, 1:, :].copy()
    axes = {'flow': (1, 2), 'amino': (1, 2), 'swnir': (0, 1),
            'swnir-spectra': (0, 1), 'alog': ()}.get(name, tuple(range(values.ndim)))
    return values, values, axes


def read_carphone(path, *, short):
    width, height = 176, 144
    frames = []
    with path.open('rb') as file:
        header = file.readline().split()
        if not {b'YUV4MPEG2', b'W176', b'H144'} <= set(header):
            raise ValueError(f'unexpected Y4M header {header}')
        for _ in range(24 if short else 180):
            if not file.readline().startswith(b'FRAME'):
                raise ValueError('missing Y4M frame header')
            frame = file.read(width * height * 3 // 2)
            if len(frame) != width * height * 3 // 2:
                raise ValueError('partial Y4M frame')
            frames.append(np.frombuffer(frame, dtype=np.uint8, count=width * height).reshape(height, width))
    values = np.stack(frames, axis=-1)
    return values[::4, ::4] if short else values


def split_indices(values, seed, n_init, n_test, limit, split, axis=-1, anchors=0):
    if min(n_init, n_test, limit) < 1:
        raise ValueError('initial, test, and pool sizes must be positive')
    rng = np.random.default_rng(seed)
    valid = np.flatnonzero(np.isfinite(values.ravel()))
    rng.shuffle(valid)
    if split == 'random':
        test, available = valid[:n_test], valid[n_test:n_test + limit]
    else:
        if not -values.ndim <= axis < values.ndim:
            raise ValueError('split axis is outside the tensor')
        if anchors < 0 or anchors >= n_init or (anchors and split != 'series'):
            raise ValueError('invalid number of anchors for the split')
        axis %= values.ndim
        size = values.shape[axis]
        coordinate = (valid // np.prod(values.shape[axis + 1:], dtype=np.int64)) % size
        width = max(1, size // 5) if split == 'block' else 1
        start = rng.integers(size - width + 1)
        mask = (coordinate >= start) & (coordinate < start + width)
        held = valid[mask]
        test = held[anchors:anchors + n_test]
        available = np.concatenate((held[:anchors], valid[~mask][:limit - anchors]))
    if len(available) < n_init or not len(test):
        raise ValueError('not enough eligible entries in the split')
    return available[:n_init], available[n_init:], test


class EnsembleTT:
    noise_variance = 0.25 ** 2

    def __init__(self, shape, ordered, seed, config, *, bootstrap=False):
        self.members = [GradientTT(shape, ordered, seed + i * 8191, config, 'mean') for i in range(5)]
        self.weights = np.empty((0, len(self.members)), dtype=int)
        self.rng = np.random.default_rng(seed + 962381)
        self.bootstrap = bootstrap

    def fit(self, x, y):
        if self.bootstrap and len(x) > len(self.weights):
            arrival = self.rng.poisson(1, size=(len(x) - len(self.weights), len(self.members)))
            self.weights = np.concatenate((self.weights, arrival))
        for i, member in enumerate(self.members):
            selected = np.repeat(np.arange(len(x)), self.weights[:, i]) if self.bootstrap else np.arange(len(x))
            if not len(selected):
                selected = np.arange(len(x))
            member.fit(x[selected], y[selected])

    def predict(self, x):
        means = np.stack([m.predict(x)[0] for m in self.members])
        return means.mean(0), means.var(0)


class GPCompletion:
    def __init__(self, shape, ordered, seed, method):
        from pttbo.gp import AdditiveGP, ARDGP, GPRegressor, HammingGP
        self.shape = np.maximum(1, np.asarray(shape) - 1)
        self.ordinal = method != 'gp-hamming'
        self.can_reuse = method in ('gp-matern', 'gp-ard', 'gp-mixed')
        self.category_blocks = ({i: np.eye(size) for i, size in enumerate(shape) if i not in ordered}
                                if method == 'gp-mixed' else {})
        self.last_optimized = None
        cls = {'gp-matern': GPRegressor, 'gp-ard': ARDGP, 'gp-additive': AdditiveGP,
               'gp-hamming': HammingGP, 'gp-mixed': ARDGP}[method]
        self.model = cls(seed=seed)

    def encode(self, x):
        if not self.ordinal:
            return x
        if not self.category_blocks:
            return x / self.shape
        return np.column_stack([self.category_blocks[i][x[:, i]] if i in self.category_blocks
                                else x[:, i] / self.shape[i] for i in range(x.shape[1])])

    def fit(self, x, y, *, refit_kernel=True):
        encoded = self.encode(x)
        if self.can_reuse:
            optimize = self.last_optimized is None or (refit_kernel and len(x) - self.last_optimized >= 8)
            self.model.fit(encoded, y, optimize=optimize)
            if optimize:
                self.last_optimized = len(x)
        else:
            self.model.fit(encoded, y)

    def predict(self, x):
        mean, sd = self.model.predict(self.encode(x))
        return mean, sd ** 2

    @property
    def noise_variance(self):
        if self.ordinal:
            return self.model.noise_std ** 2
        return self.model.noise * self.model.ys ** 2

    def cross_covariance(self, x, z):
        from scipy.linalg import cho_solve
        from pttbo.gp import AdditiveGP, ARDGP, GPRegressor
        x, z = self.encode(x), self.encode(z)
        m = self.model
        if isinstance(m, GPRegressor):
            joint = m.gp.predict(np.vstack((x, z)), return_cov=True)[1]
            return joint[:len(x), len(x):] * m.ys ** 2
        if isinstance(m, ARDGP):
            kernel = m._Kx
        elif isinstance(m, AdditiveGP):
            kernel = m._K
        else:
            def kernel(a, b):
                return m.ls2 * np.exp(-m._diff(a, b) @ m.th)
        return (kernel(x, z) - kernel(x, m.X) @ cho_solve(m.c, kernel(m.X, z))) * m.ys ** 2


class SAASCompletion:
    """Low-dimensional checkpoint control with a short, declared SAAS chain."""

    def __init__(self, shape, seed):
        self.shape = np.maximum(1, np.asarray(shape) - 1)
        self.seed = seed

    def fit(self, x, y):
        from botorch.fit import fit_fully_bayesian_model_nuts
        from botorch.models.fully_bayesian import SaasFullyBayesianSingleTaskGP
        from botorch.models.transforms.outcome import Standardize
        x = torch.as_tensor(x / self.shape, dtype=torch.float64)
        y = torch.as_tensor(y, dtype=torch.float64).unsqueeze(-1)
        self.model = SaasFullyBayesianSingleTaskGP(x, y, outcome_transform=Standardize(m=1))
        fit_fully_bayesian_model_nuts(self.model, warmup_steps=96, num_samples=64,
                                     thinning=4, max_tree_depth=6,
                                     seed=self.seed + len(x), disable_progbar=True)

    @torch.no_grad()
    def predict(self, x):
        points = torch.as_tensor(x / self.shape, dtype=torch.float64)
        posterior = self.model.posterior(points)
        return posterior.mixture_mean.reshape(-1).numpy(), posterior.mixture_variance.reshape(-1).numpy()


class EffectCompletion:
    """Mean, main effects, or ordered-axis nearest-neighbor controls."""

    def __init__(self, shape, ordered, method):
        self.shape = shape
        self.ordered = ordered
        self.method = method

    def fit(self, x, y):
        self.x, self.y = x, y
        self.mean = y.mean()
        if self.method == 'effects':
            self.weights = np.concatenate(main_effects(x, y, self.shape, self.ordered, smooth=0., ridge=1.))
        elif self.method == 'effects-smooth':
            self.weights = np.concatenate(main_effects(x, y, self.shape, self.ordered, smooth=2., ridge=0.25))
        elif self.method == 'nearest':
            from scipy.spatial import cKDTree
            self.tree = cKDTree(x / np.maximum(1, np.asarray(self.shape) - 1))

    def predict(self, x):
        if self.method.startswith('effects'):
            mean = self.mean + additive_design(x, self.shape) @ self.weights
        elif self.method == 'nearest':
            distance, index = self.tree.query(x / np.maximum(1, np.asarray(self.shape) - 1), k=min(5, len(self.y)))
            if index.ndim == 1:
                mean = self.y[index]
            else:
                weight = 1 / np.maximum(distance, 1e-5)
                mean = (weight * self.y[index]).sum(1) / weight.sum(1)
        else:
            mean = np.full(len(x), self.mean)
        return mean, np.zeros(len(x))


def build_model(name, shape, ordered, seed, base):
    if name in ('constant', 'effects', 'effects-smooth', 'nearest'):
        return EffectCompletion(shape, ordered, name)
    if name.startswith('gp-'):
        return GPCompletion(shape, ordered, seed, name)
    if name == 'saas':
        return SAASCompletion(shape, seed)
    if name == 'ensemble':
        return EnsembleTT(shape, ordered, seed, base)
    if name == 'ensemble-smooth':
        config = replace(base, initialization='additive', smoothness=1.)
        return EnsembleTT(shape, ordered, seed, config, bootstrap=True)
    if name in ('cp-als', 'tucker-als'):
        return AlternatingFactorization(shape, seed, base, name[:-4])
    if name in ('cp-weighted', 'tucker-weighted'):
        return GradientFactorization(shape, seed, base, name.split('-')[0])
    if name in ('cp-smooth', 'tucker-smooth'):
        config = replace(base, initialization='additive', smoothness=1.)
        return GradientFactorization(shape, seed, config, name.split('-')[0], ordered)
    if name == 'post':
        return StreamingBayesianCP(shape, seed, base)
    if name == 'bass':
        return StreamingSparseTucker(shape, seed, base)
    if name.startswith('sptt+fiber'):
        strength = float(name.removeprefix('sptt+fiber'))
        return StructuredStreamingTT(shape, ordered, seed, base, strength)
    if name in ('sptt', 'coordinate'):
        gamma = name == 'sptt'
        return CoordinateTT(shape, ordered, seed, base, stream=name != 'coordinate', gamma=gamma,
                            paper_prior=gamma)
    if name.startswith('basis-'):
        _, kind, count, rank, *options = name.split('-')
        if options not in ([], ['sm0'], ['sm1']):
            raise ValueError(f'unknown basis options {options}')
        config = replace(base, initialization='additive', smoothness=float(options != ['sm0']), rank=int(rank))
        return BasisMeanTT(shape, ordered, seed, config, kind, int(count))
    config = base
    for token in name.split('+')[1:]:
        if token.startswith('r'):
            config = replace(config, rank=int(token[1:]))
        elif token.startswith('kl'):
            config = replace(config, kl_weight=float(token[2:]))
        elif token.startswith('sm') and token != 'smooth':
            config = replace(config, smoothness=float(token[2:]))
        elif token.startswith('noise'):
            config = replace(config, noise_std=float(token[5:]))
        elif token.startswith('post'):
            config = replace(config, posterior_std=float(token[4:]))
        elif token.startswith('prior'):
            config = replace(config, prior_std=float(token[5:]))
        elif token.startswith('curv'):
            config = replace(config, curvature=float(token[4:]))
        elif token.startswith('multi'):
            config = replace(config, multiscale=float(token[5:]))
        elif token == 'decouple':
            config = replace(config, decoupled=True)
        elif token == 'gamma':
            config = replace(config, learned_noise=True)
        elif token in ('smooth', 'constant', 'additive', 'interpolated'):
            config = replace(config, initialization=token)
        else:
            raise ValueError(f'unknown model option {token}')
    kind = name.split('+')[0]
    objective = {'mean': 'mean', 'moments': 'moments', 'vi': 'variational'}[kind]
    return GradientTT(shape, ordered, seed, config, objective=objective)


def metrics(mean, var, truth, norm_target, location, scale, noise_variance=np.nan):
    prediction = location + scale * mean
    if not np.isfinite(prediction).all() or not np.isfinite(var).all():
        raise FloatingPointError('nonfinite model predictions')
    error = prediction - truth
    sd = scale * np.sqrt(np.maximum(var, 0.))
    spread = np.maximum(var + noise_variance, 1e-12)
    nll = None if not np.isfinite(spread).all() else float((0.5 * (
        np.log(2 * np.pi * spread) + (mean - norm_target) ** 2 / spread)).mean() + np.log(scale))
    return dict(relative=float(np.linalg.norm(error) / max(np.linalg.norm(truth), 1e-12)),
                rmse=float(np.sqrt(np.mean(error ** 2))), mean_sd=float(sd.mean()),
                covered=float(np.mean(np.abs(error) <= 1.96 * sd)), observation_gaussian_nll=nll)


@torch.no_grad()
def objective_metrics(fitted, x, y):
    if isinstance(fitted, GradientTT) and fitted.objective == 'variational' and not (
            fitted.config.decoupled or fitted.config.learned_noise or fitted.config.smoothness
            or fitted.config.curvature or fitted.config.multiscale):
        prior_vars = [z.numpy() ** 2 for z in fitted.prior_scales]
    elif isinstance(fitted, CoordinateTT) and not fitted.gamma and not fitted.stream:
        prior_vars = fitted.prior_vars
    else:
        return None
    posterior = fitted.model
    kl = 0.
    for mean, scale, prior in zip(posterior.means, posterior.scales, prior_vars):
        ratio = np.maximum(scale.numpy() ** 2 / prior, 1e-14)
        kl += 0.5 * (mean.numpy() ** 2 / prior + ratio - 1 - np.log(ratio)).sum()
    mean, variance = fitted.predict(x)
    expected_error = float(np.sum((mean - y) ** 2 + variance))
    return dict(kl=float(kl), expected_squared_error=expected_error,
                negative_elbo_up_to_constant=float(expected_error / (2 * fitted.noise_variance)
                                                  + fitted.config.kl_weight * kl))


def working_set_bytes():
    if sys.platform != 'win32':
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return None, peak * (1 if sys.platform == 'darwin' else 1024)

    import ctypes as ct
    from ctypes import wintypes

    class ProcessMemory(ct.Structure):
        _fields_ = [('size', wintypes.DWORD), ('faults', wintypes.DWORD), *(
            (name, ct.c_size_t) for name in ('peak', 'current', 'peak_paged_pool', 'paged_pool',
                                            'peak_nonpaged_pool', 'nonpaged_pool', 'pagefile',
                                            'peak_pagefile'))]

    counters = ProcessMemory()
    counters.size = ct.sizeof(counters)
    api = ct.windll.psapi.GetProcessMemoryInfo
    api.argtypes = [wintypes.HANDLE, ct.POINTER(ProcessMemory), wintypes.DWORD]
    if not api(wintypes.HANDLE(-1), ct.byref(counters), counters.size):
        raise OSError('could not read process working set')
    return counters.current, counters.peak


def run_one(args, seed, method, policy):
    torch.set_num_threads(1)
    observed, truth, ordered = load_tensor(args.dataset, args.source, args.truth_seed)
    shape = observed.shape
    reserve = getattr(args, 'calibration_reserve', 0)
    use_calibration = getattr(args, 'calibrate', False)
    requested_count = getattr(args, 'calibration_count', 0)
    calibration_count = (requested_count or reserve) if use_calibration else 0
    if reserve < 0 or (use_calibration and reserve < 1):
        raise ValueError('calibration requires a positive reserve size')
    if not 0 <= calibration_count <= reserve or (requested_count and not use_calibration):
        raise ValueError('calibration count must be between zero and the reserve, and requires --calibrate')
    active, pool, holdout = split_indices(observed, seed, args.start, args.test_size + reserve,
                                         args.pool_size, args.split, getattr(args, 'split_axis', -1),
                                         getattr(args, 'series_anchors', 0))
    test, calibration = holdout[:args.test_size], holdout[args.test_size:]
    if len(calibration) != reserve:
        raise ValueError('not enough entries for the calibration reserve')
    n_init = len(active)
    if args.budget < n_init or args.budget > n_init + len(pool):
        raise ValueError('invalid budget for the available pool')
    history_limit = getattr(args, 'history_limit', 0)
    track_memory = getattr(args, 'fresh_process_memory', False)
    if history_limit < 0 or ((history_limit or track_memory) and (
            policy != 'random' or reserve or getattr(args, 'fit_from_scratch', False))):
        raise ValueError('history and memory controls require fixed arrivals and no restart or calibration')
    y = observed.ravel()
    location = 0. if args.raw_target else float(y[active].mean())
    scale = 1. if args.raw_target else max(1e-8, float(y[active].std()))
    config = FitConfig(rank=args.rank, steps=args.steps, update_steps=args.update_steps)
    # Keep pool IDs stable so axis-order ablations share the same data.
    factors = getattr(args, 'quantize', None)
    if factors is not None:
        if len(factors) != len(shape) or any(k < 2 or n % k for n, k in zip(shape, factors)):
            raise ValueError('quantization factors must divide their corresponding mode sizes')
        feature_shape = (*[n // k for n, k in zip(shape, factors)], *factors)
        ordered = (*ordered, *[i + len(shape) for i in ordered])
        factors = np.asarray(factors)
    else:
        feature_shape = shape
    order = args.axis_order if args.axis_order is not None else list(range(len(feature_shape)))
    if sorted(order) != list(range(len(feature_shape))):
        raise ValueError('axis order must be a permutation of the input axes')
    model_shape = tuple(feature_shape[i] for i in order)
    ordered = tuple(i for i, orig in enumerate(order) if orig in ordered)

    def decode(ids):
        labels = np.asarray(np.unravel_index(ids, shape)).T
        if factors is not None:
            labels = np.hstack((labels // factors, labels % factors))
        return labels[:, order].copy()
    model = build_model(method, model_shape, ordered, seed, config)
    incremental_fit = ((history_limit or track_memory) and
                       (getattr(model, 'stream', False) or method in ('post', 'bass')))
    fit = model.fit_batch if incremental_fit else model.fit
    if track_memory:
        memory_at_start, _ = working_set_bytes()
    replay = None
    replay_request = getattr(args, 'replay', None)
    if replay_request:
        directory, prefix = replay_request.rsplit('/', 1)
        file = Path(directory) / f'{seed}_{prefix}.json'
        replay = json.loads(file.read_text())
        if replay['history'][:n_init] != active.tolist() or replay['test'] != test.tolist():
            raise ValueError(f'{file} uses a different evaluation panel')
        if len(replay['history']) < args.budget:
            raise ValueError(f'{file} has fewer observations than requested')
        selected = replay['history'][:args.budget]
        if len(set(selected)) != len(selected) or not np.isin(selected[n_init:], pool).all():
            raise ValueError(f'{file} contains repeated or unavailable replay indices')
    rng = np.random.default_rng(seed + 50601)
    shuffle_rng = np.random.default_rng(seed + 351107)
    checkpoints = sorted(set([n_init, args.budget, *[n for n in args.checkpoints if n_init <= n <= args.budget]]))
    times = dict(fit=0., predict=0., select=0.)
    history = np.empty(args.budget, dtype=np.int64)
    history[:n_init] = active
    if replay:
        history[:] = replay['history'][:args.budget]
    n = n_init
    test_x = decode(test)
    test_truth = truth.ravel()[test].astype(float)
    test_observed = (y[test].astype(float) - location) / scale
    if use_calibration:
        used = calibration[:calibration_count]
        calibration_x = decode(used)
        calibration_y = (y[used].astype(float) - location) / scale
    scores = {}
    pool = pool.copy()
    batch = args.batch_size
    last_n = max_fit_entries = 0
    while True:
        first = last_n if incremental_fit else max(0, n - history_limit) if history_limit else 0
        supplied = history[first:n]
        x = decode(supplied)
        y_train = (y[supplied].astype(float) - location) / scale
        if getattr(args, 'fit_from_scratch', False) and n != n_init:
            model = build_model(method, model_shape, ordered, seed, config)
            fit = model.fit
        max_fit_entries = max(max_fit_entries, len(supplied))
        start = perf_counter()
        fit(x, y_train)
        times['fit'] += perf_counter() - start
        last_n = n
        if n in checkpoints:
            start = perf_counter()
            mu, var = model.predict(test_x)
            times['predict'] += perf_counter() - start
            scores[str(n)] = dict(**metrics(mu, var, test_truth, test_observed, location, scale,
                                           getattr(model, 'noise_variance', np.nan)), times=dict(times))
            if getattr(args, 'report_prediction_hash', False):
                scores[str(n)]['mean_sha256'] = hashlib.sha256(np.ascontiguousarray(mu).tobytes()).hexdigest()
            if track_memory:
                rss, peak = working_set_bytes()
                scores[str(n)]['resources'] = dict(
                    initial_rss_bytes=memory_at_start, rss_bytes=rss,
                    peak_rss_bytes=peak, max_fit_entries=max_fit_entries)
            if getattr(args, 'report_objective', False):
                scores[str(n)]['training_objective'] = objective_metrics(model, x, y_train)
            if reserve and not use_calibration:
                sd = np.sqrt(np.maximum(var + getattr(model, 'noise_variance', 0.), 0.))
                scores[str(n)]['gaussian_intervals'] = gaussian_intervals(np.abs(test_observed - mu), sd)
                scores[str(n)]['observation_budget'] = n
            if use_calibration:
                start = perf_counter()
                cal_mean, cal_var = model.predict(calibration_x)
                observation_var = getattr(model, 'noise_variance', 0.)
                cal_sd = np.sqrt(np.maximum(cal_var + observation_var, 0.))
                test_sd = np.sqrt(np.maximum(var + observation_var, 0.))
                ref_sd = np.sqrt(np.maximum(model.predict(x)[1] + observation_var, 0.)).mean()
                dimensions = x.shape[1]
                all_distance = nearest_scale(np.vstack((calibration_x, test_x)), x, model_shape, ordered)
                scores[str(n)]['calibration'] = calibration_metrics(
                    np.abs(calibration_y - cal_mean), cal_sd, all_distance[:calibration_count],
                    np.abs(test_observed - mu), test_sd, all_distance[calibration_count:],
                    ref_sd, n ** (-1 / dimensions))
                scores[str(n)]['calibration_seconds'] = perf_counter() - start
                scores[str(n)]['observation_budget'] = n + calibration_count
        if n == args.budget:
            break
        start = perf_counter()
        if replay:
            n = min(n + batch, args.budget, min(k for k in checkpoints if k > n))
        elif policy == 'random':
            next_n = min(n + batch, args.budget, min(k for k in checkpoints if k > n))
            count = next_n - n
            history[n:next_n], pool = pool[:count], pool[count:]
            n = next_n
        else:
            indices = rng.choice(len(pool), min(args.candidates, len(pool)), replace=False)
            candidates = decode(pool[indices])
            references = None
            if policy == 'integrated':
                sample = rng.choice(pool, min(args.references, len(pool)), replace=False)
                references = decode(sample)
            scores_acq = acquisition_score(policy, model, candidates, x, model_shape, references, ordered,
                                           rng=shuffle_rng)
            selected = indices[int(np.argmax(scores_acq))]
            history[n] = pool[selected]
            pool[selected] = pool[-1]
            pool = pool[:-1]
            n += 1
        times['select'] += perf_counter() - start
    return dict(dataset=args.dataset, seed=seed, method=method, policy=policy, shape=shape,
                split=args.split, axis_order=order, location=location, scale=scale,
                config=asdict(getattr(model, 'config', config)),
                history=history.tolist(), test=test.tolist(), calibration=calibration.tolist(),
                calibration_count=calibration_count, checkpoints=scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='synthetic')
    parser.add_argument('--source')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--methods', default='mean,moments,vi,coordinate,sptt')
    parser.add_argument('--policies', default='random,variance')
    parser.add_argument('--pairs', help='comma-separated MODEL:POLICY pairs, overriding the grid')
    parser.add_argument('--replay', help='PATH/MODEL_POLICY identifying a completed trajectory for each seed')
    parser.add_argument('--seeds', type=lambda x: list(map(int, x.split(','))), default=[0, 1, 2])
    parser.add_argument('--checkpoints', type=lambda x: list(map(int, x.split(','))), default=[32, 64, 128, 256])
    parser.add_argument('--axis-order', type=lambda x: list(map(int, x.split(','))))
    parser.add_argument('--quantize', type=lambda x: list(map(int, x.split(','))))
    for name, value in dict(start=24, budget=100, test_size=300, pool_size=6000, candidates=128,
                            references=48, workers=4, steps=80, update_steps=6, rank=3,
                            batch_size=1, truth_seed=3271, calibration_reserve=0, calibration_count=0).items():
        parser.add_argument('--' + name.replace('_', '-'), type=int, default=value)
    parser.add_argument('--split', choices=['random', 'block', 'series'], default='random')
    parser.add_argument('--split-axis', type=int, default=-1)
    parser.add_argument('--series-anchors', type=int, default=0)
    parser.add_argument('--report-prediction-hash', action='store_true')
    parser.add_argument('--history-limit', type=int, default=0)
    parser.add_argument('--fresh-process-memory', action='store_true')
    parser.add_argument('--raw-target', action='store_true')
    parser.add_argument('--fit-from-scratch', action='store_true')
    parser.add_argument('--report-objective', action='store_true')
    parser.add_argument('--calibrate', action='store_true',
                        help='Reveal calibration labels at evaluation, in addition to the fitting budget')
    args = parser.parse_args()
    pairs = ([pair.split(':', 1) for pair in args.pairs.split(',')] if args.pairs else
             [(m, p) for m in args.methods.split(',') for p in args.policies.split(',')])
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = vars(args).copy()
    manifest.pop('output')
    root = Path(__file__).resolve().parents[1]
    sources = (Path(__file__), root / 'pttbo/torch_discrete.py',
               root / 'pttbo/tensor_completion.py', root / 'pttbo/completion_baselines.py',
               root / 'pttbo/completion_calibration.py')
    manifest['code_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    if args.source:
        manifest['data_sha256'] = hashlib.sha256(Path(args.source).read_bytes()).hexdigest()
    manifest_path = args.output / 'manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError('existing manifest describes a different experiment')
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    pending = {}
    failures = 0
    with ProcessPoolExecutor(max_workers=args.workers,
                             max_tasks_per_child=1 if args.fresh_process_memory else None) as executor:
        for seed in args.seeds:
            for method, policy in pairs:
                key = f'{seed}_{method}_{policy}'
                path = args.output / (key + '.json')
                if not path.exists():
                    pending[executor.submit(run_one, args, seed, method, policy)] = path
        for future in as_completed(pending):
            path = pending[future]
            try:
                run = future.result()
                temporary = path.with_suffix('.tmp')
                temporary.write_text(json.dumps(run, allow_nan=False) + '\n')
                temporary.replace(path)
                final = run['checkpoints'][str(args.budget)]
                print(f"{path.stem}: rel={final['relative']:.5f} sd={final['mean_sd']:.5g} "
                      f"seconds={sum(final['times'].values()):.2f}", flush=True)
            except Exception as error:
                failures += 1
                print(f'{path.stem}: {type(error).__name__}: {error}', flush=True)
    if failures:
        raise SystemExit(f'{failures} failed runs')


if __name__ == '__main__':
    main()
