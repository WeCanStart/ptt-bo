"""Plot paired sequential search curves from run_tt_acquisition_study.py."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from run_tt_acquisition_study import LABELS


COLORS = {'pool-ucb': '#657995', 'tt-ucb': '#1a55a6', 'full-ucb': '#4f814d',
          'tt-mean': '#9e6040', 'random': '#8d949e', 'space-var': '#126b53',
          'pool-variance': '#657995', 'tt-variance': '#1a55a6', 'integrated': '#9e6040'}
DASHED = {'full-ucb', 'tt-mean', 'random', 'pool-variance'}


def plot(data, output):
    settings = data['settings']
    datasets = settings['datasets']
    mode = data['mode']
    bo = mode == 'bo'
    fig, axes = plt.subplots(2, len(datasets), squeeze=False, sharey='col',
                             figsize=(5 * len(datasets), 6.8))
    for column, dataset in enumerate(datasets):
        rows = [r for r in data['runs'] if r['dataset'] == dataset]
        for policy in settings['policies']:
            curves = [r['policies'][policy]['curve'] for r in rows]
            budgets = [s['budget'] for s in curves[0]]
            errors = np.array([[s['error'] for s in curve] for curve in curves])
            cpu = np.array([[s['fit_seconds'] + s['select_seconds'] for s in curve] for curve in curves])
            q1, median, q3 = np.quantile(errors, [.25, .5, .75], axis=0)
            style = {'color': COLORS[policy], 'linestyle': '--' if policy in DASHED else '-',
                     'linewidth': 1.8}
            axes[0, column].plot(budgets, median, **style, label=LABELS[policy])
            if policy in ('tt-ucb', 'pool-ucb', 'tt-variance', 'space-var'):
                axes[0, column].fill_between(budgets, q1, q3, color=COLORS[policy], alpha=.10)
            axes[1, column].plot(np.median(cpu, axis=0), median, **style)
        axes[0, column].set_title(LABELS[dataset], fontweight='bold')
        axes[0, column].set_xlabel('Observations')
        axes[0, column].xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        axes[1, column].set_xlabel('CPU time, median (s)')
        for ax in axes[:, column]:
            ax.grid(color='#e0e5ec', linewidth=.7)
            ax.spines[['top', 'right']].set_visible(False)
    ylabel = 'Simple regret' if bo else 'Relative error on hidden cells'
    axes[0, 0].set_ylabel(ylabel)
    axes[1, 0].set_ylabel(ylabel)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', frameon=False, ncol=len(labels))
    fig.suptitle('Bayesian optimization' if bo else 'Active tensor completion', fontsize=15)
    fig.tight_layout(rect=(0, .07, 1, .95))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    plot(json.loads(args.input.read_text(encoding='utf-8')), args.output)
