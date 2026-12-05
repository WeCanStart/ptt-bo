"""Draw vector figures for the manuscript from the archived completion and BO runs."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullFormatter
import numpy as np

from summarize_basis_penalty import ARMS, BO_METHODS, BO_TT
from summarize_completion_followup import BASIS10, GP, LINKED, TT


GREEN, BLUE, OCHRE = '#007d69', '#2f61aa', '#985d18'
RECON_LABELS = ('Сглаженный TT', 'SPTT со связями', 'Базисный TT', 'GP')
BASIS_LABELS = ('Свободные срезы', 'Линейный базис', 'Косинусы', 'Кубические сплайны', 'Лагранж')
BO_LABELS = ('Дискретный TT с EI', 'TuRBO', 'LogEI', 'Hamming-GP с TS', 'PROTES', 'Случайный выбор')


def archived_runs(archive, directory):
    for path in archive.namelist():
        if path.startswith(directory + '/') and path.endswith('.json') and not path.endswith('/manifest.json'):
            yield json.loads(archive.read(path))


def errors(archive, directory, methods, expected_count):
    groups = {method: {} for method in methods}
    for run in archived_runs(archive, directory):
        if run['method'] in groups:
            group = groups[run['method']]
            if run['seed'] in group:
                raise ValueError(f'{directory}: duplicate seed')
            group[run['seed']] = run['checkpoints']['320']['relative']
    if any(len(group) != expected_count for group in groups.values()):
        raise ValueError(f'{directory}: incomplete figure panel')
    return [list(groups[method].values()) for method in methods]


def save(fig, path):
    fig.savefig(path, metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def comma(value, _):
    return f'{value:g}'.replace('.', ',')


def dot_axes(fig, axes, labels, xlabel):
    positions = np.arange(len(labels))
    for ax in axes:
        ax.set_yticks(positions, labels)
        ax.grid(axis='x', color='#dce2e6', lw=0.6)
        ax.tick_params(axis='y', length=0)
        ax.xaxis.set_major_formatter(FuncFormatter(comma))
    axes[0].invert_yaxis()
    fig.supxlabel(xlabel, fontsize=9)
    return positions


def structured(archive, path):
    fig, axes = plt.subplots(1, 2, sharey=True, sharex=True, figsize=(7.1, 2.45), layout='constrained')
    positions = dot_axes(fig, axes, RECON_LABELS, 'Относительная ошибка')
    methods = (TT, LINKED, BASIS10, GP)
    for ax, (key, title) in zip(axes, (('swnir', 'SW-NIR'), ('amino', 'Amino Acid'))):
        ax.set_title(title, fontsize=10)
        for split, label, offset, color, marker in (
                ('block', 'Блок координат', -0.15, GREEN, 'o'),
                ('series', 'Отложенная серия', 0.15, BLUE, 'D')):
            values = errors(archive, f'followup_{split}_{key}', methods, 16)
            low, middle, high = np.quantile(values, [0.25, 0.5, 0.75], axis=1)
            ax.errorbar(middle, positions + offset, xerr=[middle - low, high - middle],
                        color=color, fmt=marker, markersize=4, capsize=2, lw=1.1, label=label)
    axes[0].set_xlim(left=0)
    axes[0].xaxis.set_major_locator(MaxNLocator(4))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', frameon=False, ncols=2)
    save(fig, path)


def basis_penalty(archive, path):
    fig, axes = plt.subplots(1, 3, sharey=True, sharex=True, figsize=(7.1, 2.65), layout='constrained')
    positions = dot_axes(fig, axes, BASIS_LABELS, 'Относительная ошибка (логарифмическая шкала)')
    states = {penalty: tuple(arm[penalty] for arm in ARMS.values()) for penalty in (0, 1)}
    for ax, (key, title) in zip(axes, (('flow', 'Flow Injection'), ('swnir', 'SW-NIR'), ('amino', 'Amino Acid'))):
        ax.set_title(title, fontsize=10)
        zero, one = [np.median(errors(archive, f'basis_penalty_{key}', states[p], 12), axis=1)
                     for p in (0, 1)]
        ax.hlines(positions, np.minimum(zero, one), np.maximum(zero, one), color='#a0a9ad', lw=1.3)
        ax.scatter(zero, positions, color=OCHRE, facecolors='white', marker='s', s=24, label='Без штрафа')
        ax.scatter(one, positions, color=GREEN, marker='o', s=26, label='Со штрафом')
        ax.set_xscale('log')
        ax.xaxis.set_major_locator(FixedLocator([0.08, 0.16, 0.32, 0.64]))
        ax.xaxis.set_major_formatter(FuncFormatter(comma))
        ax.xaxis.set_minor_formatter(NullFormatter())
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', frameon=False, ncols=2)
    save(fig, path)


def optimization(archive, path):
    runs = list(archived_runs(archive, 'basis_penalty_bo'))
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.1, 2.65), layout='constrained')
    positions = dot_axes(fig, axes, BO_LABELS, 'Простой регрет')
    offsets = np.linspace(-0.25, 0.25, 6)
    for ax, (task, title) in zip(axes, (('qubo-0', 'QUBO-0'), ('nas101', 'NAS-Bench-101'))):
        ax.set_title(title, fontsize=10)
        for y, method in zip(positions, BO_METHODS):
            values = [min(run['y']) - run['minimum'] for run in runs
                      if run['problem'] == task and run['method'] == method]
            if len(values) != 6:
                raise ValueError(f'{task}: expected six runs for {method}')
            color = GREEN if method == BO_TT else BLUE
            light = ax.scatter(sorted(values), y + offsets, color=color, alpha=0.36, s=15, zorder=2)
            center = ax.scatter(np.median(values), y, marker='D', color=color, s=32, zorder=3)
        ax.set_xlim(left=-0.02 * ax.get_xlim()[1])
        ax.xaxis.set_major_locator(MaxNLocator(4, prune='lower'))
    fig.legend((light, center), ('Отдельный старт', 'Медиана'), loc='outside upper center',
               frameon=False, ncols=2)
    save(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path, help='directory containing the archived runs')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.spines.left': False, 'pdf.fonttype': 42})
    with ZipFile(args.results / 'completion_followup' / 'runs.zip') as archive:
        structured(archive, args.output / 'tt_completion_structured.pdf')
    with ZipFile(args.results / 'basis_penalty' / 'runs.zip') as archive:
        basis_penalty(archive, args.output / 'tt_completion_basis.pdf')
        optimization(archive, args.output / 'tt_completion_bo.pdf')


if __name__ == '__main__':
    main()
