"""Rebuild the transfer, cost, and missing-data figures from the verified summary."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np


DATASETS = {
    'flow': 'Flow Injection', 'amino': 'Amino Acid', 'swnir-spectra': 'SW-NIR',
    'carphone': 'Carphone', 'indian-pines': 'Indian Pines',
}
STYLES = {
    'tt': ('Сглаженный TT', '#007d69', '-', 'o'),
    'sptt': ('SPTT', '#85447d', '-.', '^'),
    'gp': ('GP', '#2f61aa', '--', 'D'),
    'linked': ('SPTT со связями', '#975924', ':', 'v'),
    'basis': ('Базисный TT', '#55595e', ':', 's'),
    'effects': ('Главные эффекты', '#797d36', '--', 'x'),
}
BUDGETS = (32, 64, 128, 224, 320, 640, 1000)


def save(fig, path):
    fig.savefig(path, metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def numbers(value, _):
    return f'{value:g}'.replace('.', ',')


def panel(ax, title, *, budgets=True):
    ax.set_title(title, fontsize=9)
    ax.grid(axis='y', color='#d7dee4', lw=0.65)
    ax.yaxis.set_major_formatter(FuncFormatter(numbers))
    if budgets:
        ax.set_xscale('log', base=2)
        ax.xaxis.set_major_locator(FixedLocator((32, 64, 128, 320, 1000)))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(numbers))


def curve(ax, x, quartiles, group, band=False):
    label, color, style, marker = STYLES[group]
    low, middle, high = np.asarray(quartiles).T
    if band:
        ax.fill_between(x, low, high, color=color, alpha=0.12, linewidth=0)
    return ax.plot(x, middle, label=label, color=color, ls=style, marker=marker, lw=1.35,
                   markersize=3.0)[0]


def real(data, path):
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.0), layout='constrained')
    groups = ('tt', 'gp', 'sptt', 'linked', 'basis', 'effects')
    for ax, (name, title) in zip(axes.flat, DATASETS.items()):
        panel(ax, title)
        handles = [
            curve(ax, BUDGETS, [data[name][group][str(n)]['relative'] for n in BUDGETS],
                  group, group in ('tt', 'gp'))
            for group in groups]
        ax.set_ylim(bottom=0)
    axes[1, 2].set_axis_off()
    axes[1, 2].legend(handles=handles, loc='center', frameon=False)
    fig.supxlabel('Число наблюдений', fontsize=9)
    fig.supylabel('Относительная ошибка', fontsize=9)
    save(fig, path)


def cost(data, path):
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 3.65), layout='constrained')
    for i, name in enumerate(('swnir-spectra', 'indian-pines')):
        for ax, field, title, scale in (
                (axes[i, 0], 'fit_cpu', 'Время CPU подгонки, с', 1.),
                (axes[i, 1], 'peak', 'Пиковая память, МиБ', 2**20)):
            panel(ax, f'{DATASETS[name]} · {title}')
            handles = [
                curve(ax, BUDGETS, np.asarray([models[str(n)][field] for n in BUDGETS]) / scale, group)
                for group, models in data[name].items()]
            if field == 'fit_cpu':
                ax.set_yscale('log')
                ax.set_ylim(0.012, 3.2)
                ax.yaxis.set_major_locator(FixedLocator((0.02, 0.05, 0.1, 0.2, 0.5, 1, 2)))
                ax.yaxis.set_minor_locator(NullLocator())
                ax.yaxis.set_major_formatter(FuncFormatter(numbers))
    fig.legend(handles=handles, frameon=False, loc='outside upper center', ncols=4)
    fig.supxlabel('Число наблюдений', fontsize=9)
    save(fig, path)


def missing(anchors, intervals, path):
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 3.9), layout='constrained')
    min_coverage = min(stats[measure]['quartiles'][0]
                       for panel in intervals.values()
                       for method, stats in panel['methods'].items() if method.startswith('0.9-')
                       for measure in ('coverage', 'coverage_rare'))
    lower_limit = max(0, min(80, 5 * np.floor(20 * min_coverage) - 5))
    for j, name in enumerate(('flow', 'amino', 'swnir-spectra')):
        ax = axes[0, j]
        panel(ax, DATASETS[name], budgets=False)
        models = ('tt', 'gp', 'sptt', 'basis')
        handles = [curve(ax, list(map(int, anchors[name][group]['errors'])),
                         list(anchors[name][group]['errors'].values()), group, group in ('tt', 'gp'))
                   for group in models]
        ax.set_xticks([0, 2, 4, 8, 16])
        ax.set_xlabel('Опорные измерения')
        low = axes[1, j]
        panel(low, '', budgets=False)
        low.axhline(90, color='#686868', lw=0.8, ls='--')
        for weight, position, color, marker in (
                ('unweighted', -0.10, '#985d18', 's'), ('weighted', 0.10, '#007d69', 'o')):
            values = intervals[name]['methods'][f'0.9-{weight}']
            ranges = np.asarray([values[k]['quartiles'] for k in ('coverage', 'coverage_rare')]) * 100
            lower, center, upper = ranges.T
            low.errorbar(np.arange(2) + position, center, yerr=[center-lower, upper-center],
                         color=color, marker=marker, markersize=3, capsize=2, linestyle='none',
                         label='С весами' if weight == 'weighted' else 'Без весов')
        low.set_xticks([0, 1], ['Весь тест', 'Редкая область'])
        low.set_ylim(lower_limit, 102)
    axes[0, 0].set_ylabel('Относительная ошибка')
    axes[1, 0].set_ylabel('Покрытие, %')
    fig.legend(handles=handles, frameon=False, loc='outside upper center', ncols=4)
    extra_handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(extra_handles, labels, frameon=False, loc='outside lower center', ncols=2)
    save(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.summary.read_text(encoding='utf-8'))
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42})
    real(data['real'], args.output / 'tt_completion_transfer.pdf')
    cost(data['isolated_cost'], args.output / 'tt_completion_cost.pdf')
    missing(data['anchors'], data['intervals'], args.output / 'tt_completion_missing.pdf')


if __name__ == '__main__':
    main()
