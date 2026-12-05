"""Tune completion models on synthetic tensors, then evaluate the frozen configurations."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter, process_time

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_tensor_completion import GPCompletion, build_model, load_tensor, working_set_bytes
from pttbo.completion_calibration import weighted_conformal_radii
from pttbo.gp import AdditiveGP
from pttbo.tensor_completion import FitConfig


ROOT = Path(__file__).resolve().parents[1]
BUDGETS = (32, 64, 128, 224, 320, 640, 1000)
TUNING_BUDGETS = BUDGETS[:5]
GP_REFIT_BUDGET = TUNING_BUDGETS[-1]
FAMILIES = ('smooth-tt', 'axis-gp', 'peaks', 'scrambled')
TUNE_SEEDS = tuple(range(600, 606))
CHECK_SEEDS = tuple(range(620, 624))
REAL_SEEDS = tuple(range(640, 656))
ANCHORS = (0, 2, 4, 8, 16)
SOURCES = {
    'flow': 'active_fia_td_flow.mat',
    'amino': 'active_amino.mat',
    'swnir-spectra': 'active_swnir.mat',
    'carphone': 'carphone_qcif.y4m',
    'indian-pines': 'tmp/completion_transfer/Indian_pines_corrected.mat',
}
EXPECTED_HASHES = {
    'flow': '74ad9793f66295ef83b39db9f973be3688cc42f4c105becf277b309b54f50da1',
    'amino': 'ff86e63b7c4ca772fdb9d0206d9812139cbd55867c796ec0681fbd82d4532d10',
    'swnir-spectra': 'fd8075b1a88905674096777d212d57949f5d1a6a68845430e7ba379fa9c52fc3',
    'carphone': 'bd176aee36dd839dcec88671acc811c61f72ea45ee458afb82b35e8b92328aa9',
    'indian-pines': 'ec2f8808710919d566f70f0d4aa885aae1ddfd42b734aba71c5e12ca65450939',
}
TT = 'vi+additive+post0.15+decouple'
BASE_CONFIG = FitConfig(steps=100, update_steps=35)
GRID = {
    'tt': tuple((f'{TT}+sm{weight}', rank) for rank in (2, 3, 5) for weight in (0.15, 1, 4)),
    'sptt': tuple(('sptt', rank) for rank in (2, 3, 5)),
    'linked': tuple((f'sptt+fiber{weight}', rank) for rank in (2, 3, 5) for weight in (4, 16, 64)),
    'basis': tuple((f'basis-{kind}-{count}-{rank}-sm{weight}', rank)
                   for kind in ('linear', 'cubic') for count, rank in ((16, 3), (32, 5))
                   for weight in (0, 1)),
    'gp': (('gp-mixed', 3), ('gp-additive-mixed', 3)),
    'cp': tuple(('cp-smooth', rank) for rank in (3, 4, 5)),
    'tucker': tuple(('tucker-smooth', rank) for rank in (2, 3, 5)),
    'effects': (('effects-smooth', 3), ('effects', 3), ('constant', 3)),
}
CODE = ('experiments/run_completion_transfer.py', 'experiments/run_tensor_completion.py',
        'pttbo/tensor_completion.py', 'pttbo/torch_discrete.py', 'pttbo/completion_baselines.py',
        'pttbo/completion_calibration.py', 'pttbo/gp.py')


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def synthetic(family, seed):
    rng = np.random.default_rng(seed)
    shape = (4 + seed % 3, 32 + 8 * (seed % 3), 36 + 8 * (seed % 2))
    x, y = (np.linspace(0, 1, n) for n in shape[1:])
    if family in ('smooth-tt', 'scrambled'):
        left = np.array([np.sin(2 * np.pi * f * x + p) for f, p in zip(
            rng.uniform(0.25, 2.5, 3), rng.uniform(0, 2 * np.pi, 3))]).T
        right = np.array([np.cos(2 * np.pi * f * y + p) for f, p in zip(
            rng.uniform(0.25, 2.5, 4), rng.uniform(0, 2 * np.pi, 4))]).T
        target = np.einsum('iab,ja,kb->ijk', rng.normal(size=(shape[0], 3, 4)), left, right)
        if family == 'scrambled':
            target = target[:, rng.permutation(shape[1]), :][:, :, rng.permutation(shape[2])]
    elif family == 'axis-gp':
        def factor(grid):
            distance = np.sqrt(3) * np.abs(grid[:, None] - grid[None, :]) / rng.uniform(0.07, 0.3)
            return np.linalg.cholesky((1 + distance) * np.exp(-distance) + 1e-8 * np.eye(len(grid)))

        left, right = factor(x), factor(y)
        target = np.stack([left @ rng.normal(size=shape[1:]) @ right.T for _ in range(shape[0])])
        target += 0.75 * target[:1].copy()
    else:
        target = np.empty(shape)
        for i in range(shape[0]):
            image = (x[:, None] + y[None, :]) * rng.normal()
            for _ in range(6):
                cx, cy = rng.uniform(0.05, 0.95, 2)
                sx, sy = rng.uniform(0.015, 0.10, 2)
                image += rng.uniform(1, 4) * np.exp(-((x[:, None] - cx) / sx) ** 2
                                                     - ((y[None, :] - cy) / sy) ** 2)
            target[i] = image
    target /= target.std()
    target += rng.uniform(0, 2)
    return target + rng.normal(0, (0, 0.04, 0.12)[seed % 3], shape), target, (1, 2)


def read_dataset(name, source_dir, seed):
    if name in FAMILIES:
        return synthetic(name, seed)
    path = source_dir / SOURCES[name]
    if name == 'indian-pines':
        values = loadmat(path)['indian_pines_corrected']
        if values.shape != (145, 145, 200) or not np.isfinite(values).all():
            raise ValueError(f'Unexpected Indian Pines input: {values.shape}')
        return values, values, (0, 1, 2)
    return load_tensor(name, path, seed)


def coordinates(indices, shape):
    return np.column_stack(np.unravel_index(indices, shape))


def indices_for(shape, seed, budget, split='random', axis=0, anchor_count=0):
    rng = np.random.default_rng(seed)
    count = int(np.prod(shape))
    if split == 'random':
        perm = rng.choice(count, budget + 1024, replace=False)
        return perm[:budget], perm[budget:], None
    if split == 'series':
        volume = count // shape[axis]
        group = seed % shape[axis]
        rows = np.arange(volume)
        def full_indices(values, level):
            folded = np.unravel_index(values, shape[:axis] + shape[axis+1:])
            return np.ravel_multi_index((*folded[:axis], np.full(len(values), level), *folded[axis:]), shape)

        same = rng.choice(rows, 1024 + max(ANCHORS), replace=False)
        test = full_indices(same[:1024], group)
        anchors = full_indices(same[1024:1024+anchor_count], group)
        others = rng.choice((shape[axis] - 1) * volume, budget, replace=False)
        groups, positions = np.divmod(others, volume)
        groups += groups >= group
        folded = np.unravel_index(positions, shape[:axis] + shape[axis+1:])
        outside = np.ravel_multi_index((*folded[:axis], groups, *folded[axis:]), shape)
        return np.r_[anchors, outside[:budget-anchor_count]], test, group
    # Reserve training before drawing the independent Bernoulli reveal mask.
    pool = rng.choice(count, 8192 + budget, replace=False)
    train, pool = pool[:budget], pool[budget:]
    bands = coordinates(pool, shape)[:, axis]
    rare = bands >= shape[axis] // 2
    propensity = np.where(rare, 0.005, 0.035)
    revealed = rng.random(len(pool)) < propensity
    missing = rng.choice(np.flatnonzero(~revealed), 1024, replace=False)
    return train, pool[missing], (pool[revealed], propensity[revealed], propensity[missing], rare[missing])


def prepare_model(method, rank, shape, ordered, seed):
    config = replace(BASE_CONFIG, rank=rank)
    if method == 'gp-additive-mixed':
        model = build_model('gp-mixed', shape, ordered, seed, config)
        model.model = AdditiveGP(seed=seed)
        return model
    return build_model(method, shape, ordered, seed, config)


def one_trajectory(name, source_dir, seed, arm, budgets, split, anchors):
    observed, truth, ordered = read_dataset(name, source_dir, seed)
    shape = observed.shape
    category = tuple(i for i in range(len(shape)) if i not in ordered)
    axis = category[0] if split == 'series' else ordered[0]
    history, test, extra = indices_for(shape, seed, budgets[-1], split, axis, anchors)
    y = observed.ravel()[history].astype(float)
    target = truth.ravel()[test].astype(float)
    default_start = budgets[0] if split == 'random' else (32 if split == 'series' else 64)
    location, scale = float(y[:default_start].mean()), float(max(y[:default_start].std(), 1e-8))
    x = coordinates(history, shape)
    x_test = coordinates(test, shape)
    y = (y - location) / scale
    initial_memory, _ = working_set_bytes()
    method, rank = arm
    model = prepare_model(method, rank, shape, ordered, seed)
    fit_wall = fit_cpu = predict_wall = 0.
    records = {}
    for budget in budgets:
        started, cpu_started = perf_counter(), process_time()
        if isinstance(model, GPCompletion):
            model.fit(x[:budget], y[:budget], refit_kernel=budget <= GP_REFIT_BUDGET)
        else:
            model.fit(x[:budget], y[:budget])
        fit_wall += perf_counter() - started
        fit_cpu += process_time() - cpu_started
        started = perf_counter()
        mean, var = model.predict(x_test)
        predict_wall += perf_counter() - started
        error = np.linalg.norm(location + scale * mean - target) / np.linalg.norm(target)
        if not np.isfinite(error):
            raise ValueError(f'Non-finite relative error for {name}, {seed}, {arm}, {budget}')
        rss, peak = working_set_bytes()
        records[str(budget)] = dict(relative=float(error), fit_wall=fit_wall, fit_cpu=fit_cpu,
                                    predict_wall=predict_wall, rss=rss, peak=peak)
    result = dict(dataset=name, shape=list(shape), ordered=list(ordered), seed=seed, method=method,
                  rank=rank, phase_split=split, anchors=anchors, history=history.tolist(),
                  test=test.tolist(), location=location, scale=scale,
                  initial_rss=initial_memory, checkpoints=records)
    if split == 'series':
        result['held_out'] = extra
    if split == 'shift':
        result['calibration'] = evaluate_intervals(model, observed, test, mean, var, location, scale, extra)
    return result


def evaluate_intervals(model, observed, test, mean, variance, location, scale, extra):
    cal, cal_p, test_p, rare = extra
    cal_y = (observed.ravel()[cal] - location) / scale
    test_y = (observed.ravel()[test] - location) / scale
    cal_mean, cal_var = model.predict(coordinates(cal, observed.shape))
    noise = model.noise_variance
    cal_sd = np.sqrt(np.maximum(cal_var + noise, 1e-12))
    test_sd = np.sqrt(np.maximum(variance + noise, 1e-12))
    scores = np.abs(cal_y - cal_mean) / cal_sd
    test_error = np.abs(test_y - mean)
    result = {'n_cal': len(cal), 'n_rare_cal': int((cal_p == 0.005).sum()), 'methods': {}}
    for level in (0.9, 0.95):
        for weighted in (False, True):
            radius = weighted_conformal_radii(
                scores, (1 - cal_p) / cal_p if weighted else np.ones(len(cal)),
                (1 - test_p) / test_p if weighted else np.ones(len(test)), 1 - level) * test_sd
            finite = np.isfinite(radius)
            hit = test_error <= radius
            finite_width = 2 * radius[finite]
            result['methods'][f'{level}-{"weighted" if weighted else "unweighted"}'] = dict(
                coverage=float(hit.mean()), coverage_rare=float(hit[rare].mean()),
                coverage_common=float(hit[~rare].mean()), unbounded=float((~finite).mean()),
                finite_width=float(finite_width.mean()) if finite.any() else None,
                interval_score=float(np.mean(finite_width + 2 / (1 - level)
                                             * np.maximum(test_error - radius, 0)[finite]))
                if finite.all() else None)
    return result


def run_job(path, phase, group, name, source_dir, seed, arm, budgets, split, anchors):
    result = one_trajectory(name, source_dir, seed, arm, budgets, split, anchors)
    result.update(group=group, phase=phase)
    write_json(path, result)
    return name, seed, group


def selections(output, make=False):
    lock = output / 'frozen.json'
    if not make:
        return read_json(lock)['selected']
    if lock.exists():
        raise ValueError(f'Configurations already frozen in {lock}')
    ranking = {}
    for group, candidates in GRID.items():
        ranking[group] = []
        for index, (method, rank) in enumerate(candidates):
            log_errors = []
            for name in FAMILIES:
                for seed in TUNE_SEEDS:
                    run = read_json(output / 'tune' / f'{name}_{seed}_{group}_{index}.json')
                    if (run['method'], run['rank']) != (method, rank):
                        raise ValueError(f'Unexpected tune configuration in {group}/{index}')
                    log_errors.extend(np.log([run['checkpoints'][str(b)]['relative']
                                              for b in TUNING_BUDGETS[1:]]))
            ranking[group].append(dict(arm=[method, rank], score=float(np.exp(np.mean(log_errors)))))
    chosen = {group: min(scores, key=lambda x: x['score'])['arm'] for group, scores in ranking.items()}
    name, rank = chosen['tt']
    chosen['tt-mean'] = [name.replace('vi+', 'mean+', 1), rank]
    chosen['tt-no-penalty'] = [TT, rank]
    write_json(lock, dict(selected=chosen, ranking=ranking, tune_seeds=list(TUNE_SEEDS),
                          check_seeds=list(CHECK_SEEDS), evaluation_seeds=list(REAL_SEEDS),
                          fit=asdict(BASE_CONFIG), gp_refit_budget=GP_REFIT_BUDGET,
                          manifest_sha256=checksum(output / 'tune' / 'manifest.json')))
    print(json.dumps(chosen, indent=2), flush=True)
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('tune', 'freeze', 'check', 'real', 'anchors', 'shift', 'cost'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source-dir', type=Path, default=ROOT.parent)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    if args.phase == 'freeze':
        selections(args.output, make=True)
        return
    chosen = GRID if args.phase == 'tune' else {k: (v,) for k, v in selections(args.output).items()}
    seeds = TUNE_SEEDS if args.phase == 'tune' else CHECK_SEEDS if args.phase == 'check' else REAL_SEEDS
    split, anchors = 'random', (0,)
    budgets = TUNING_BUDGETS if args.phase in ('tune', 'check') else BUDGETS
    names = FAMILIES if args.phase in ('tune', 'check') else tuple(SOURCES)
    if args.phase in ('anchors', 'shift'):
        names = ('flow', 'amino', 'swnir-spectra')
        split = 'series' if args.phase == 'anchors' else 'shift'
        anchors = ANCHORS if split == 'series' else (0,)
        budgets = (32, 128, 320) if split == 'series' else (64, 128, 240)
        keep = ('tt', 'sptt', 'gp', 'basis') if split == 'series' else ('tt',)
        chosen = {k: v for k, v in chosen.items() if k in keep}
    if args.phase == 'cost':
        names, seeds = ('swnir-spectra', 'indian-pines'), REAL_SEEDS[:4]
        chosen = {k: v for k, v in chosen.items() if k in ('tt', 'sptt', 'gp', 'basis')}
    inputs = {name: checksum(args.source_dir / SOURCES[name]) for name in names if name in SOURCES}
    for name in inputs.keys() & EXPECTED_HASHES.keys():
        if inputs[name] != EXPECTED_HASHES[name]:
            raise ValueError(f'{name}: source checksum differs from the original study')
    folder = args.output / args.phase
    manifest_path = folder / 'manifest.json'
    manifest = dict(phase=args.phase, names=names, seeds=seeds, budgets=budgets, models=chosen,
                    split=split, anchors=anchors, inputs=inputs, workers=args.workers,
                    fit=asdict(BASE_CONFIG), gp_refit_budget=GP_REFIT_BUDGET,
                    code={name: checksum(ROOT / name) for name in CODE},
                    lock=None if args.phase == 'tune' else checksum(args.output / 'frozen.json'))
    if manifest_path.exists() and read_json(manifest_path) != json.loads(json.dumps(manifest)):
        raise ValueError(f'The existing {manifest_path} belongs to a different experiment')
    write_json(manifest_path, manifest)
    jobs = []
    for name in names:
        for seed in seeds:
            for count in anchors:
                for group, candidates in chosen.items():
                    for i, arm in enumerate(candidates):
                        suffix = f'_{count}' if split == 'series' else ''
                        path = folder / f'{name}_{seed}_{group}_{i}{suffix}.json'
                        if not path.exists():
                            jobs.append((path, args.phase, group, name, args.source_dir, seed,
                                         arm, budgets, split, count))
    if jobs:
        executor_options = dict(max_workers=args.workers)
        if args.phase == 'cost':
            executor_options['max_tasks_per_child'] = 1
        with ProcessPoolExecutor(**executor_options) as executor:
            futures = {executor.submit(run_job, *job): job[0] for job in jobs}
            for i, future in enumerate(as_completed(futures), 1):
                try:
                    future.result()
                except Exception as error:
                    raise RuntimeError(f'Failed run {futures[future].name}') from error
                if i % 25 == 0 or i == len(jobs):
                    print(f'{args.phase}: {i}/{len(jobs)} new trajectories', flush=True)


if __name__ == '__main__':
    main()
