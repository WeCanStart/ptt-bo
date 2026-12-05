"""Plot paired reconstruction curves from the archived completion runs."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from summarize_tensor_completion import load_runs


TT = 'vi+additive+post0.15+sm1+decouple'
PALETTE = {'Active TT': '#007d69', 'Random TT': '#729387', 'GP-ARD': '#2f61aa',
           'SPTT': '#a06643', 'Main effects': '#66548e', 'Mixed-input GP': '#413190'}
MIXED_CONTROLS = {'flow_locked': 'flow_mixed_gp', 'amino_transfer': 'amino_mixed_gp'}
PANELS = (
    ('Flow Injection', 'flow_locked', ((TT, 'space-var', 'Active TT'), (TT, 'random', 'Random TT'),
                                      ('gp-ard', 'random', 'GP-ARD'), ('sptt', 'variance', 'SPTT'))),
    ('Amino Acid Fluorescence', 'amino_transfer', ((TT, 'space-var', 'Active TT'),
                (TT, 'random', 'Random TT'), ('gp-ard', 'integrated', 'GP-ARD'),
                ('sptt', 'variance', 'SPTT'))),
    ('Carphone, full', 'carphone_full_holdout', ((TT, 'space-var', 'Active TT'),
                (TT, 'random', 'Random TT'), ('gp-ard', 'space-var', 'GP-ARD'),
                ('sptt', 'space-var', 'SPTT'))),
    ('ALOG, observed entries', 'alog_holdout', ((TT.replace('+sm1', ''), 'coverage', 'Active TT'),
                (TT.replace('+sm1', ''), 'random', 'Random TT'),
                ('effects-smooth', 'coverage', 'Main effects'), ('sptt', 'variance', 'SPTT'))),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs_root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.titleweight': 'bold', 'figure.facecolor': 'white'})
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), layout='constrained')
    legend = {}
    for ax, (title, folder, series) in zip(axes.ravel(), PANELS):
        runs = load_runs(args.runs_root / ('active_tt_' + folder))
        if folder in MIXED_CONTROLS:
            runs.update(load_runs(args.runs_root / ('active_tt_' + MIXED_CONTROLS[folder])))
            series = (*series, ('gp-mixed', 'integrated', 'Mixed-input GP'))
        for model, policy, label in series:
            observations = [r['checkpoints'] for (m, p, _), r in runs.items() if (m, p) == (model, policy)]
            if not observations:
                raise ValueError(f'no data for {title}: {model}/{policy}')
            budgets = sorted(map(int, observations[0]))
            curves = [[c[str(n)]['relative'] for n in budgets] for c in observations]
            low, middle, high = np.quantile(curves, [0.25, 0.5, 0.75], axis=0)
            color = PALETTE[label]
            ax.fill_between(budgets, low, high, color=color, alpha=0.12, linewidth=0)
            handle, = ax.plot(budgets, middle, label=label, color=color, marker='o', ms=4, lw=2)
            legend[label] = handle
        ax.set_title(title, loc='left')
        ax.set_xlabel('Revealed entries')
        ax.set_ylabel('Relative reconstruction error')
        ax.grid(axis='y', color='#d9dedb', lw=0.6)
        ax.set_ylim(bottom=0)
    fig.legend(legend.values(), legend.keys(), loc='outside upper center', ncols=len(legend), frameon=False)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(args.output, dpi=180)


if __name__ == '__main__':
    main()
