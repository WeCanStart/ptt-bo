"""Summarize paired completion runs without pooling seeds across tensors."""

import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
from statistics import median

import numpy as np


def load_runs(path):
    runs = {}
    for file in sorted(path.glob('*.json')):
        value = json.loads(file.read_text())
        if 'history' in value:
            key = (value['method'], value['policy'], value['seed'])
            if key in runs:
                raise ValueError(f'duplicate run {key}')
            runs[key] = value
    return runs


def signflip_p(effect, rng):
    n = len(effect)
    observed = abs(effect.sum())
    if n <= 16:
        signs = np.asarray(list(product((-1, 1), repeat=n)), dtype=np.int8)
        return float(np.mean(np.abs(signs @ effect) >= observed - 1e-14))
    signs = rng.choice((-1, 1), size=(20_000, n))
    return float((1 + np.count_nonzero(np.abs(signs @ effect) >= observed - 1e-14)) / (len(signs) + 1))


def paired(runs, left, right, budget):
    a = {s: r for (*key, s), r in runs.items() if tuple(key) == left}
    b = {s: r for (*key, s), r in runs.items() if tuple(key) == right}
    seeds = sorted(a.keys() & b.keys())
    effect = []
    for seed in seeds:
        r, s = a[seed], b[seed]
        if r['test'] != s['test'] or r['history'][:min(map(int, r['checkpoints']))] != s['history'][:min(map(int, s['checkpoints']))]:
            raise ValueError(f'unpaired holdout or initial points for seed {seed}')
        cp = str(budget) if budget else max(r['checkpoints'], key=int)
        lhs, rhs = [row['checkpoints'][cp]['relative'] for row in (r, s)]
        effect.append(np.log(max(lhs, 1e-12) / max(rhs, 1e-12)))
    if not effect:
        return None
    effect = np.asarray(effect)
    rng = np.random.default_rng(749513)
    boot = rng.choice(effect, size=(10_000, len(effect))).mean(axis=1)
    ci = np.quantile(np.exp(boot), [0.025, 0.975])
    return dict(left=':'.join(left), right=':'.join(right), n=len(seeds),
                geometric_ratio=float(np.exp(effect.mean())), ci95=ci.tolist(),
                wins=int(np.sum(effect < 0)), p=signflip_p(effect, rng))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='+', type=Path)
    parser.add_argument('--budget', type=int)
    parser.add_argument('--compare', action='append', default=[],
                        help='method:policy,method:policy')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = {}
    for path in args.paths:
        runs = load_runs(path)
        groups = defaultdict(list)
        for (model, policy, _), run in runs.items():
            cp = str(args.budget) if args.budget else max(run['checkpoints'], key=int)
            if cp in run['checkpoints']:
                groups[(model, policy)].append(run['checkpoints'][cp])
        table = []
        for (model, policy), values in groups.items():
            row = {m: median(x[m] for x in values) for m in ('relative', 'rmse', 'mean_sd', 'covered')}
            table.append(dict(method=model, policy=policy, n=len(values), **row,
                              seconds=median(sum(x['times'].values()) for x in values)))
        table.sort(key=lambda t: t['relative'])
        comparisons = []
        for pair in args.compare:
            left, right = (tuple(group.split(':', 1)) for group in pair.split(',', 1))
            test = paired(runs, left, right, args.budget)
            if test is not None:
                comparisons.append(test)
        running_max = 0.
        for i, t in enumerate(sorted(comparisons, key=lambda x: x['p'])):
            running_max = max(running_max, min(1., (len(comparisons) - i) * t['p']))
            t['p_holm'] = running_max
        result[path.name] = dict(table=table, comparisons=comparisons)
        print(f'\n{path.name}')
        for row in table:
            print(f"{row['method']:37s} {row['policy']:10s} {row['n']:2d} "
                  f"rel={row['relative']:.4f} cover={row['covered']:.3f} sec={row['seconds']:.3f}")
        for t in comparisons:
            print(f"{t['left']} / {t['right']} ratio={t['geometric_ratio']:.3f} "
                  f"ci={t['ci95'][0]:.3f},{t['ci95'][1]:.3f} wins={t['wins']}/{t['n']} pHolm={t['p_holm']:.4g}")
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
