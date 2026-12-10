"""Build the SW-NIR data and penalty-effect figures from archived inputs."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parents[1]
BUDGET = 320
SERIES = 0
SWNIR_PREFIX = 'active_swnir_spectra_main/'
SWNIR_MODELS = ('vi+additive+post0.15+decouple', 'vi+additive+post0.15+sm1+decouple')


def plot_data(source, history, output):
    raw = loadmat(source)['X']
    wavelengths = raw[:, 0, SERIES]
    if raw.shape != (301, 241, 8) or not np.array_equal(wavelengths, np.arange(800, 1101)):
        raise ValueError('Unexpected SW-NIR shape or wavelength grid')
    signal = raw[:, 1:, SERIES]
    wavelength, time, series = np.unravel_index(history, (301, 240, 8))
    selected = series == SERIES

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(6.45, 2.65), layout='constrained')
    extent = (0.5, 240.5, 799.5, 1100.5)
    limits = {'vmin': signal.min(), 'vmax': signal.max(), 'cmap': 'viridis'}
    heatmap = axes[0].imshow(signal, origin='lower', extent=extent, aspect='auto',
                             interpolation='nearest', **limits)
    axes[1].scatter(time[selected] + 1, wavelengths[wavelength[selected]],
                    c=signal[wavelength[selected], time[selected]], s=15,
                    edgecolors='#333333', linewidths=0.25, **limits)
    axes[0].set(title='а) Полная серия', ylabel='Длина волны, нм')
    axes[1].set(title=f'б) Раскрытые ячейки ({selected.sum()})', facecolor='#f4f4f4')
    for ax in axes:
        ax.set(xlabel='Номер момента измерения', xlim=extent[:2], ylim=extent[2:],
               xticks=[1, 60, 120, 180, 240], yticks=[800, 900, 1000, 1100])
    fig.colorbar(heatmap, ax=axes, label='Значение сигнала', shrink=0.9)
    fig.savefig(output)
    plt.close(fig)


def plot_penalty(real, synthetic, output):
    families = ('smooth-tt', 'scrambled')
    configurations = ('tt-no-penalty', 'tt')
    controls = np.asarray([[synthetic[family][model][str(BUDGET)]['relative']
                            for family in families] for model in configurations])
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(6.45, 2.8), layout='constrained',
                             gridspec_kw={'width_ratios': [1, 1.65]})
    upper = 1.08 * max(real.max(), controls.max())
    for ax, groups in zip(axes, (real[:, None, :], controls)):
        x = np.arange(groups.shape[1])
        for quartiles, offset, marker, color, label in zip(
                groups, (-0.16, 0.16), ('s', 'o'), ('#575757', '#00798c'),
                ('Без штрафа', 'Со штрафом')):
            low, median, high = quartiles.T
            ax.errorbar(x + offset, median, yerr=[median - low, high - median],
                        fmt=marker, color=color, capsize=3, label=label)
        ax.set(xlim=(-0.48, len(x) - 0.52), ylim=(0, upper))
        ax.grid(axis='y', alpha=0.2)
        ax.set_axisbelow(True)
    axes[0].set(title='а) Реальные измерения', ylabel='Относительная ошибка',
                xticks=[0], xticklabels=['SW-NIR'])
    axes[1].set(title='б) Синтетический контроль', xticks=[0, 1],
                xticklabels=['Гладкий тензор', 'Перемешанные\nкоординаты'])
    axes[0].legend(loc='upper left', frameon=False, handletextpad=0.4)
    fig.savefig(output)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('swnir_mat', type=Path)
    args = parser.parse_args()
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42})

    archive_path = ROOT / 'results/swnir_transfer/runs.zip'
    with ZipFile(archive_path) as archive:
        runs = [[json.loads(archive.read(f'{SWNIR_PREFIX}{seed}_{model}_random.json'))
                 for seed in range(266, 282)] for model in SWNIR_MODELS]
    for baseline, penalized in zip(*runs):
        if baseline['history'] != penalized['history'] or baseline['test'] != penalized['test']:
            raise ValueError('The SW-NIR comparisons must use identical observations and tests')
    errors = [[run['checkpoints'][str(BUDGET)]['relative'] for run in group] for group in runs]
    real = np.quantile(errors, [0.25, 0.5, 0.75], axis=1).T
    with (ROOT / 'results/completion_transfer/summary.json').open(encoding='utf-8') as file:
        synthetic = json.load(file)['synthetic']

    paper = ROOT / 'paper'
    plot_data(args.swnir_mat, runs[0][0]['history'][:BUDGET], paper / 'tt_completion_data.pdf')
    plot_penalty(real, synthetic, paper / 'tt_completion_penalty.pdf')


if __name__ == '__main__':
    main()
