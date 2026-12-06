"""Draw the manuscript learning curves from the archived SW-NIR runs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np


BUDGETS = (64, 128, 224, 320)
PREFIX = 'active_swnir_spectra_main/'
SMOOTH = 'vi+additive+post0.15+sm1+decouple'
NO_SMOOTH = 'vi+additive+post0.15+decouple'
SERIES = {
    SMOOTH: ('TT со сглаживанием', '#007d69', 'o', '-'),
    NO_SMOOTH: ('TT без штрафа гладкости', '#985d18', 's', '--'),
    'sptt': ('SPTT', '#85447d', '^', '-.'),
    'gp-mixed': ('GP с категориальной осью', '#2f61aa', 'D', ':'),
}


def load_curves(path):
    groups = defaultdict(dict)
    with ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.startswith(PREFIX) or not name.endswith('.json'):
                continue
            run = json.loads(archive.read(name))
            if 'checkpoints' in run and 'method' in run:
                group = groups[run['method'], run['policy']]
                if run['seed'] in group:
                    raise ValueError(f'duplicate seed in {name}')
                group[run['seed']] = [run['checkpoints'][str(n)]['relative'] for n in BUDGETS]
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    groups = load_curves(args.archive)
    panels = (
        ('random', 'Общие случайные индексы', (SMOOTH, NO_SMOOTH, 'sptt')),
        ('space-var', 'Общее активное правило', (SMOOTH, NO_SMOOTH, 'sptt', 'gp-mixed')),
    )
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.1, 2.9), layout='constrained')
    handles = {}
    for ax, (policy, title, models) in zip(axes, panels):
        for model in models:
            group = groups[model, policy]
            if group.keys() != set(range(266, 282)):
                raise ValueError(f'unexpected seed panel for {model}/{policy}')
            low, middle, high = np.quantile(list(group.values()), [0.25, 0.5, 0.75], axis=0)
            label, color, marker, linestyle = SERIES[model]
            ax.fill_between(BUDGETS, low, high, color=color, alpha=0.15, linewidth=0)
            handles[model], = ax.plot(BUDGETS, middle, label=label, color=color, marker=marker,
                                      linestyle=linestyle, lw=1.6, ms=4)
        ax.set(title=title, xticks=BUDGETS, xlabel='Число наблюдений')
        ax.grid(axis='y', color='#d9dedb', lw=0.6)
    axes[0].set_ylabel('Относительная ошибка')
    axes[0].set_ylim(bottom=0)
    fig.legend(handles.values(), [handle.get_label() for handle in handles.values()],
               loc='outside lower center', ncols=2, frameon=False)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(args.output, metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


if __name__ == '__main__':
    main()
