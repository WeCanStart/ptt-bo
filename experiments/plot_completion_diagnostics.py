"""Plot the new Carphone masks and the calibration budget tradeoff."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.summary.read_text())
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'bold'})
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    rank_styles = {'3': '#64847e', '5': '#168676', '8': '#385d9c', '12': '#3c286e', 'gp': '#ba6b42'}
    rows = data['carphone']['rank_transfer']['rows']
    for row in rows:
        if row['suite'] != 'standard':
            continue
        method = row['model']
        rank = 'gp' if method == 'gp-ard' else method.rsplit('+r', 1)[-1] if '+r' in method else '3'
        label = 'GP-ARD' if rank == 'gp' else f'TT rank {rank}'
        budget = sorted(map(int, row['errors']))
        left.plot(budget, [row['errors'][str(n)] for n in budget], marker='o',
                  ms=4, color=rank_styles[rank], label=label)
    left.set(title='Carphone, 16 new masks', xlabel='Revealed entries', ylabel='Relative reconstruction error')
    left.legend(frameon=False, loc='upper right')
    left.grid(axis='y', alpha=.2)

    colors = {'flow': '#168676', 'amino': '#385d9c', 'carphone': '#a66040'}
    labels = {'flow': 'Flow Injection', 'amino': 'Amino Acid', 'carphone': 'Carphone'}
    for name in colors:
        groups = data[name]['calibration_budget']['budgets']
        rows = [groups[n]['intervals']['0.9'] for n in ('0', '20', '40')]
        width = [r['width'] / rows[0]['width'] for r in rows]
        coverage = [r['coverage'] for r in rows]
        right.plot(width, coverage, '-o', ms=4, color=colors[name], label=labels[name])
        for i, count in enumerate((0, 20, 40)):
            # Move annotations for nearly coincident points to opposite sides.
            shift = 7 if i == 1 or (i == 0 and name == 'amino') else -13
            right.annotate(str(count), (width[i], coverage[i]), xytext=(3, shift),
                           textcoords='offset points', color=colors[name], fontsize=8)
    right.axhline(.9, color='#7a7a7a', linewidth=.8, linestyle=':')
    right.set(title='90% intervals, equal observation budget', xlabel='Width relative to zero calibration labels',
              ylabel='Empirical coverage', xlim=(.35, 1.37), ylim=(.80, 1.02))
    right.legend(frameon=False, loc='lower left')
    right.grid(axis='y', alpha=.2)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(args.output, dpi=180)


if __name__ == '__main__':
    main()
