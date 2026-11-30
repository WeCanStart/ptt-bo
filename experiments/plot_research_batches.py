"""Plot completed, audited UCI and/or E14 summary files."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--uci', type=Path, help='Path to UCI comparisons.json')
    parser.add_argument('--e14', type=Path, help='Path to E14 comparisons.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not args.uci and not args.e14:
        parser.error('give --uci and/or --e14')
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    if args.uci:
        data = json.loads(args.uci.read_text(encoding='utf-8'))
        problems = list(dict.fromkeys(x['problem'] for x in data))
        labels = {'uci_airfoil': 'Акустика профиля', 'uci_wine_red': 'Качество вина',
                  'uci_abalone': 'Возраст абалона', 'uci_concrete': 'Прочность бетона'}
        method_labels = {'tt_tr minus random': 'vs случайный поиск',
                         'tt_tr minus bt_turbo': 'vs TuRBO',
                         'tt_tr minus bt_logei': 'vs LogEI'}
        fig, axes = plt.subplots(len(problems), 1, figsize=(10.5, 2.05 * len(problems)),
                                 squeeze=False, layout='constrained')
        for ax, problem in zip(axes[:, 0], problems):
            subset = [v for v in data if v['problem'] == problem]
            for y, result in enumerate(subset[::-1]):
                lo, hi = result['ci95_uncorrected']
                mean = result['mean_difference']
                if lo is not None:
                    ax.errorbar(mean, y, xerr=[[mean - lo], [hi - mean]], fmt='o',
                                color='#2457b2', capsize=3)
                adjusted = result['p_holm']
                ax.text(1.02, y, 'p Holm: ' + ('—' if adjusted is None else f'{adjusted:.3g}'),
                        transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=9)
            ax.axvline(0, color='#555555', linewidth=.8)
            ax.set_yticks(range(len(subset)), [method_labels.get(v['comparison'], v['comparison'])
                                               for v in subset[::-1]])
            ax.set_title(labels.get(problem, problem), loc='left', fontweight='bold')
            ax.grid(axis='x', color='#dddddd', linewidth=.6)
        axes[-1, 0].set_xlabel('Средняя разность нормированного MSE: TR-PTT минус конкурент')
        fig.suptitle('Новые данные: парные разности по групповым разбиениям', fontweight='bold')
        fig.text(.5, -.015, 'Интервалы 95% без поправки на множественность; p скорректированы Холмом. '
                 'Коррекция зависимости разбиений приближённая.', ha='center', fontsize=8)
        fig.savefig(args.output / 'uci_grouped_differences.png', dpi=180, bbox_inches='tight')
        plt.close(fig)
    if args.e14:
        data = json.loads(args.e14.read_text(encoding='utf-8'))['comparisons']
        families = sorted({name for result in data for name in result['families']})
        fig, ax = plt.subplots(figsize=(10, 5.2), layout='constrained')
        ypos = np.arange(len(families))
        for offset, result, color in zip((-.13, .13), data, ('#2457b2', '#d06b28')):
            vals = [result['families'].get(f, np.nan) for f in families]
            competitor = result['comparison'].removeprefix('tt_tr minus ')
            label = {'bt_turbo': 'TR-PTT / TuRBO', 'bt_logei': 'TR-PTT / LogEI'}.get(competitor, competitor)
            ax.scatter(vals, ypos + offset, s=35, color=color, label=label)
        ax.axvline(0, color='#555555', linewidth=.8)
        ax.set_yticks(ypos, families)
        ax.set_xlabel('Средняя по конфигурациям медиана log₁₀(регрет TR-PTT / регрет конкурента)')
        ax.set_title('Повтор E14: сравнение с общими начальными точками', fontweight='bold')
        ax.grid(axis='x', color='#dddddd', linewidth=.6)
        ax.legend(frameon=False)
        fig.savefig(args.output / 'e14_paired_families.png', dpi=180, bbox_inches='tight')
        plt.close(fig)


if __name__ == '__main__':
    main()
