"""Reproduce the paired quality summary and curves for real-data TT query experiments."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

from summarize_tt_acquisition_scaling import paired_difference


LABELS = {'tt-ucb': 'TT-cross UCB', 'random-prefix-ucb': 'UCB / random prefixes',
          'pool-ucb': 'UCB / 128 candidates', 'tt-mean': 'TT mean', 'random': 'Random queries',
          'maximin': 'Distance only', 'space-var': 'Variance × distance',
          'sampled-integrated': 'Integrated / 64 reference cells', 'grid-integrated': 'Integrated / whole grid',
          'grid-space': 'Integrated × distance',
          'digits': 'Digits', 'wine': 'Wine', 'swnir-spectra': 'SW-NIR', 'indian-pines': 'Indian Pines'}
COLORS = {'tt-ucb': '#1a55a6', 'random-prefix-ucb': '#327959', 'pool-ucb': '#63758e',
          'tt-mean': '#962c5c', 'random': '#8d949e', 'maximin': '#815226',
          'space-var': '#267351', 'sampled-integrated': '#9e6040', 'grid-integrated': '#1a55a6',
          'grid-space': '#1a55a6'}


def primary_tests(pairs):
    for pair in pairs:
        n = pair['wins'] + pair['losses']
        pair['p_sign'] = float(binomtest(pair['wins'], n).pvalue) if n else 1.
    adjusted = 0.
    for i, pair in enumerate(sorted(pairs, key=lambda p: p['p_sign'])):
        adjusted = min(1., max(adjusted, (len(pairs) - i) * pair['p_sign']))
        pair['p_sign_holm'] = adjusted


def summarize(data):
    settings = data['settings']
    hpo = settings['mode'] == 'hpo'
    policies = settings['policies']
    left, right = ('tt-ucb', 'random-prefix-ucb') if hpo else ('grid-integrated', 'sampled-integrated')
    if 'grid-space' in policies:
        left, right = 'grid-space', 'space-var'
    primary = f'{left} vs {right}'
    report = {}
    for dataset in settings['datasets']:
        runs = [r for r in data['runs'] if r['dataset'] == dataset]
        curves = {p: np.array([r['runs'][p]['curve'] for r in runs]) for p in policies}
        curve_scores = {p: c[:, :, 1] for p, c in curves.items()}
        final = {p: c[:, -1] for p, c in curve_scores.items()}
        score = ({p: np.array([r['runs'][p]['test_log_loss'] for r in runs]) for p in policies}
                 if hpo else final)
        cpu = {p: c[:, -1, 2:].sum(axis=1) for p, c in curves.items()}
        arms = {}
        for p in policies:
            arms[p] = {'end_objective': float(np.median(final[p])),
                       'primary_error': float(np.median(score[p])),
                       'cpu_seconds': float(np.median(cpu[p])),
                       'acquisition_cpu_seconds': float(np.median(curves[p][:, -1, 3]))}
            if hpo:
                arms[p]['test_accuracy'] = float(np.median([r['runs'][p]['test_accuracy'] for r in runs]))
        pairs = {f'{left} vs {p}': paired_difference(score[left], score[p])
                 for p in policies if p != left}
        if not hpo:
            for p in ('maximin', 'random'):
                if p in policies:
                    pairs[f'space-var vs {p}'] = paired_difference(score['space-var'], score[p])
        series = {f'{left} vs {p}': paired_difference(curve_scores[left][:, 1:].mean(axis=1),
                                                     curve_scores[p][:, 1:].mean(axis=1))
                  for p in policies if p != left}
        validation = ({f'{left} vs {p}': paired_difference(final[left], final[p])
                       for p in policies if p != left} if hpo else {})
        report[dataset] = {'n': len(runs), 'policies': arms, 'primary': primary,
                           'pairs': pairs, 'mean_curve_pairs': series, 'validation_pairs': validation}
    primary_tests([v['pairs'][primary] for v in report.values()])
    return report


def plot(data, output):
    settings = data['settings']
    hpo = settings['mode'] == 'hpo'
    highlights = ('tt-ucb', 'random-prefix-ucb') if hpo else ('grid-integrated', 'sampled-integrated')
    if 'grid-space' in settings['policies']:
        highlights = ('grid-space', 'space-var')
    fig, axes = plt.subplots(2 if hpo else 1, len(settings['datasets']), squeeze=False,
                             figsize=(10, 7 if hpo else 4))
    for col, dataset in enumerate(settings['datasets']):
        runs = [r for r in data['runs'] if r['dataset'] == dataset]
        ax = axes[0, col]
        for policy in settings['policies']:
            curves = np.array([r['runs'][policy]['curve'] for r in runs])
            q1, median, q3 = np.quantile(curves[:, :, 1], [.25, .5, .75], axis=0)
            steps = curves[0, :, 0]
            color = COLORS[policy]
            ax.plot(steps, median, '-' if policy in highlights else '--', linewidth=1.7,
                    color=color, label=LABELS[policy])
            if policy in highlights:
                ax.fill_between(steps, q1, q3, color=color, alpha=.12)
        ax.set_title(LABELS[dataset], fontweight='bold')
        ax.set_xlabel('Configurations evaluated' if hpo else 'Measurements revealed')
        ax.grid(color='#e1e6ed', linewidth=.7)
        ax.spines[['top', 'right']].set_visible(False)
        if hpo:
            ax = axes[1, col]
            tests = [[r['runs'][p]['test_log_loss'] for r in runs] for p in settings['policies']]
            boxes = ax.boxplot(tests, patch_artist=True, medianprops={'color': '#252d39'})
            for box, policy in zip(boxes['boxes'], settings['policies']):
                box.set(facecolor=COLORS[policy], alpha=.52)
            ax.set_xticks(range(1, len(settings['policies']) + 1),
                          ['TT-cross', 'Prefixes', '128 points', 'TT mean'])
            ax.set_title(f"Untouched test after {settings['budget']} evaluations")
            ax.grid(axis='y', color='#e1e6ed', linewidth=.7)
            ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].set_ylabel('Best validation log loss' if hpo else 'Relative reconstruction error')
    if hpo:
        axes[1, 0].set_ylabel('Test log loss')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', frameon=False, ncol=3, fontsize=9)
    fig.tight_layout(rect=(0, .08 if hpo else .13, 1, 1))
    fig.savefig(output, dpi=175)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    summary = {}
    for mode in ('hpo', 'completion', 'completion_hybrid'):
        source = args.directory / f'{mode}.json'
        if source.exists():
            data = json.loads(source.read_text(encoding='utf-8'))
            summary[mode] = summarize(data)
            plot(data, args.directory / f'{mode}.png')
    (args.directory / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n',
                                               encoding='utf-8')
