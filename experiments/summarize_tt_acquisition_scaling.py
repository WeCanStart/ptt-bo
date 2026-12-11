"""Summarize paired acquisition scaling and sequential BO, and plot both."""

import argparse
import json
from math import comb, prod
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


TT_POLICIES = ('tt-ucb', 'tt-threshold')
LABELS = {'additive': 'Additive', 'interactions': 'Interactions', 'swnir-spectra': 'SW-NIR',
          'tt-ucb': 'TT-cross UCB', 'tt-threshold': 'Threshold TT',
          'random-prefix-ucb': 'Random prefixes', 'pool-ucb': '128 random points',
          'tt-mean': 'TT mean'}
COLORS = {'tt-ucb': '#1a55a6', 'tt-threshold': '#7d5415', 'random-prefix-ucb': '#267351',
          'pool-ucb': '#63758e', 'tt-mean': '#962c5c', 'exact': '#252d39'}
NEAR_EXACT = .01


def median_interval(values):
    a = np.asarray(values, dtype=float)
    sample = np.random.default_rng(42).choice(a, size=(10000, len(a)))
    median = float(np.median(a))
    interval = np.quantile(np.median(sample, axis=1), [.025, .975]).tolist()
    return median, interval


def paired_difference(left, right):
    delta = left - right
    effect, interval = median_interval(delta)
    return dict(median_difference=effect, ci95=interval,
                wins=int(np.sum(delta < -1e-12)), losses=int(np.sum(delta > 1e-12)),
                ties=int(np.sum(np.abs(delta) <= 1e-12)))


def add_primary_sign_tests(results):
    pairs = [family['comparisons']['tt-ucb vs random-prefix-ucb'] for family in results.values()]
    for pair in pairs:
        n = pair['wins'] + pair['losses']
        tail = min(pair['wins'], pair['losses'])
        pair['p_sign'] = min(1., 2 * sum(comb(n, k) for k in range(tail + 1)) / 2**n)
    previous = 0.
    for i, pair in enumerate(sorted(pairs, key=lambda p: p['p_sign'])):
        previous = min(1., max(previous, (len(pairs) - i) * pair['p_sign']))
        pair['p_sign_holm'] = previous


def regrets_at_time(curves, seconds):
    regrets = []
    for curve in curves:
        indices = np.searchsorted(curve[:, 2:].sum(axis=1), seconds, side='right') - 1
        # The best of the common starting observations is known before fitting.
        regrets.append(curve[np.maximum(indices, 0), 1])
    return np.array(regrets)


def scaling_summary(data):
    groups = {}
    for r in data['runs']:
        groups.setdefault((r['family'], prod(r['shape'])), []).append(r)
    results = []
    for (family, size), rows in sorted(groups.items()):
        record = {'family': family, 'size': size, 'n': len(rows),
                  'exact_ms': 1000 * float(np.median([r['exact']['seconds'] for r in rows])),
                  'pool128_gap': float(np.median([r['pool128']['gap'] for r in rows])),
                  'methods': {}}
        for policy in TT_POLICIES:
            tt = [r['methods'][policy]['tt'] for r in rows]
            timed = [r['methods'][policy]['random_prefix'] for r in rows]
            reference = np.array([np.median([trial['gap'] for trial in t]) for t in timed])
            gap = np.array([x['gap'] for x in tt])
            ratios = [r['exact']['seconds'] / t['seconds'] for r, t in zip(rows, tt)]
            advantage, interval = median_interval(gap - reference)
            speedup, speedup_ci = median_interval(ratios)
            record['methods'][policy] = {
                'milliseconds': 1000 * float(np.median([x['seconds'] for x in tt])),
                'build_ms': 1000 * float(np.median([x['build_seconds'] for x in tt])),
                'median_calls': float(np.median([x['calls'] for x in tt])),
                'median_gap': float(np.median(gap)), 'max_gap': float(np.max(gap)),
                'exact_hits': int(np.sum(np.abs(gap) <= 1e-10)),
                'near_exact': int(np.sum(gap <= NEAR_EXACT)),
                'speedup': speedup, 'speedup_ci': speedup_ci,
                'random_prefix_ms': 1000 * float(np.median([
                    np.median([trial['seconds'] for trial in t]) for t in timed])),
                'random_prefix_calls': float(np.median([
                    np.median([trial['calls'] for trial in t]) for t in timed])),
                'random_prefix_gap': float(np.median(reference)),
                'random_prefix_near_exact': int(np.sum(reference <= NEAR_EXACT)),
                'gap_delta_vs_timed': advantage, 'gap_delta_vs_timed_ci': interval,
                'wins_vs_timed': int(np.sum(gap < reference - 1e-10)),
                'losses_vs_timed': int(np.sum(gap > reference + 1e-10)),
            }
        results.append(record)
    return results


def bo_summary(data):
    results = {}
    for family in data['settings']['families']:
        runs = [r for r in data['runs'] if r['family'] == family]
        policies = runs[0]['policies']
        curves = {p: np.array([r['policies'][p]['curve'] for r in runs]) for p in policies}
        final = {p: value[:, -1, 1:] for p, value in curves.items()}
        arms = {p: {'median_regret': float(np.median(v[:, 0])),
                    'selection_cpu_s': float(np.median(v[:, 2])),
                    'total_cpu_s': float(np.median(v[:, 1:].sum(axis=1))),
                    'optimal_hits': int(np.sum(v[:, 0] <= 1e-12))} for p, v in final.items()}
        deltas = {}
        for left in TT_POLICIES:
            for right in ('random-prefix-ucb', 'pool-ucb', 'tt-mean'):
                deltas[left + ' vs ' + right] = paired_difference(final[left][:, 0], final[right][:, 0])
        time_comparisons = {}
        for seconds in (.5, 1, 2, 4, 8):
            per_method = {p: regrets_at_time(c, seconds) for p, c in curves.items()}
            time_comparisons[str(seconds)] = {
                'median_regrets': {p: float(np.median(v)) for p, v in per_method.items()},
                'tt_ucb_vs_random_prefix': paired_difference(
                    per_method['tt-ucb'], per_method['random-prefix-ucb'],
                ),
            }
        results[family] = {'n': len(runs), 'policies': arms, 'comparisons': deltas,
                           'common_cpu_budgets': time_comparisons}
    add_primary_sign_tests(results)
    return results


def styling(ax):
    ax.grid(color='#e0e5ec', linewidth=.7)
    ax.spines[['top', 'right']].set_visible(False)


def plot_scaling(rows, path):
    fig, axes = plt.subplots(2, 2, sharex='col', figsize=(10, 7))
    for i, family in enumerate(('additive', 'interactions')):
        group = [r for r in rows if r['family'] == family]
        sizes = [r['size'] for r in group]
        axes[0, i].set_title(LABELS[family], fontweight='bold')
        axes[0, i].loglog(sizes, [r['exact_ms'] for r in group], 'o-', color=COLORS['exact'],
                           label='Batched exhaustive UCB')
        axes[1, i].plot(sizes, [r['pool128_gap'] for r in group], 'o:',
                        color=COLORS['pool-ucb'], label=LABELS['pool-ucb'])
        for method in TT_POLICIES:
            items = [r['methods'][method] for r in group]
            color = COLORS[method]
            axes[0, i].loglog(sizes, [r['milliseconds'] for r in items], 'o-', color=color,
                               label=LABELS[method])
            axes[1, i].plot(sizes, [r['median_gap'] for r in items], 'o-', color=color,
                            label=LABELS[method])
            axes[1, i].plot(sizes, [r['random_prefix_gap'] for r in items], 'o--', color=color,
                            alpha=.6, label='Timed random prefixes · ' + LABELS[method])
        axes[1, i].set_yscale('symlog', linthresh=.01)
        axes[1, i].set_xlabel('Grid cells')
        for ax in axes[:, i]:
            styling(ax)
    axes[0, 0].set_ylabel('Median acquisition time (ms)')
    axes[1, 0].set_ylabel('Median score gap to exact maximum')
    axes[0, 0].legend(frameon=False, loc='upper left', fontsize=8)
    axes[1, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=175)
    fig.savefig(path.with_suffix('.pdf'))
    plt.close(fig)


def plot_bo(data, path):
    fig, axes = plt.subplots(2, 2, sharey='col', figsize=(10, 7))
    for i, family in enumerate(data['settings']['families']):
        group = [r for r in data['runs'] if r['family'] == family]
        curves = {p: np.array([r['policies'][p]['curve'] for r in group])
                  for p in group[0]['policies']}
        time_end = max(np.quantile(c[:, -1, 2:].sum(axis=1), .9) for c in curves.values())
        times = np.linspace(0, time_end, 150)
        for p, all_curves in curves.items():
            budgets = all_curves[0, :, 0]
            q1, median, q3 = np.quantile(all_curves[:, :, 1], [.25, .5, .75], axis=0)
            style = '-' if p in TT_POLICIES else '--'
            axes[0, i].plot(budgets, median, style, color=COLORS[p], label=LABELS[p], linewidth=1.8)
            if p in ('tt-ucb', 'random-prefix-ucb'):
                axes[0, i].fill_between(budgets, q1, q3, color=COLORS[p], alpha=.10)
            median_at_time = np.median(regrets_at_time(all_curves, times), axis=0)
            axes[1, i].plot(times, median_at_time, style, color=COLORS[p], linewidth=1.8)
        axes[0, i].set_title(LABELS[family], fontweight='bold')
        axes[0, i].set_xlabel('Observations')
        axes[1, i].set_xlabel('Cumulative CPU time (s)')
        axes[1, i].set_xscale('symlog', linthresh=.25)
        ticks = [x for x in (0, .25, .5, 1, 2, 4, 8, 16, 32) if x <= time_end]
        axes[1, i].set_xticks(ticks, [str(x) for x in ticks])
        axes[1, i].set_xlim(0, time_end)
        for ax in axes[:, i]:
            styling(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel('Simple regret')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc='lower center', ncol=len(labels), fontsize=9)
    fig.tight_layout(rect=(0, .055, 1, 1))
    fig.savefig(path, dpi=175)
    fig.savefig(path.with_suffix('.pdf'))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    directory = args.directory
    scaling = json.loads((directory / 'scaling.json').read_text(encoding='utf-8'))
    summary = {'near_exact': NEAR_EXACT, 'scaling': scaling_summary(scaling)}
    plot_scaling(summary['scaling'], directory / 'scaling.png')
    if (directory / 'bo.json').exists():
        bo = json.loads((directory / 'bo.json').read_text(encoding='utf-8'))
        summary['bo'] = bo_summary(bo)
        plot_bo(bo, directory / 'bo.png')
    (directory / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n',
                                           encoding='utf-8')


if __name__ == '__main__':
    main()
