"""Rebuild the overview, search scaling and paired outcomes from archived runs."""
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle


ROOT = Path(__file__).resolve().parents[1]
TASKS = {'carphone': 'Carphone', 'indian-pines': 'Indian Pines', 'har': 'UCI HAR',
         'jpeg': 'JPEG', 'grid33': 'Сеть, 33 узла'}
METHODS = {'pool-ucb': 'UCB по 128\nточкам', 'random-prefix-ucb': 'UCB по\nпрефиксам',
           'tt-mean': 'TT по\nсреднему', 'bt-logei': 'GP-LogEI',
           'coordinate': 'По одной\nоси', 'random': 'Случайный\nпоиск'}
COLORS = ('#006b68', '#c4cbd0', '#b35020')


def budget_plots():
    common = ROOT/'results/comparison_audit/common128'
    with (common/'curves.csv').open(encoding='utf-8', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['axis']=='queries']
    with (ROOT/'results/real_selection/curves.csv').open(encoding='utf-8', newline='') as f:
        video = [r for r in csv.DictReader(f) if r['dataset']=='carphone']
    colors = ('#006b68','#b35020','#36568e','#704073')
    styles = ('-','--','-.',':')
    def series(ax, data, methods, title, ylabel, discrete=True):
        for i,(method,name) in enumerate(methods):
            curve = sorted((int(r['step']),float(r['q1']),float(r['median']),float(r['q3']))
                           for r in data if r['method']==method)
            assert len(curve)==(97 if discrete else 4)
            steps, lower, median, upper = zip(*curve)
            ax.fill_between(steps, lower, upper, step='post' if discrete else None,
                            color=colors[i], alpha=.13, linewidth=0)
            ax.plot(steps, median, color=colors[i], ls=styles[i], lw=1.6,
                    drawstyle='steps-post' if discrete else 'default',
                    marker=None if discrete else 'o', ms=3, label=name)
        ax.set(title=title, xlabel='Число запросов', ylabel=ylabel, xticks=[32,64,96,128])
        ax.grid(axis='y',alpha=.2)
        ax.set_ylim(bottom=0)

    fig, (a,b) = plt.subplots(1,2,figsize=(6.45,2.7),layout='constrained')
    series(a,[r for r in rows if r['mode']=='fixed' and r['dataset']=='swnir-spectra'],
           [('tt','TT со штрафом'),('tt-no-penalty','TT без штрафа'),('gp','GP')],
           'а) Восстановление SW-NIR','Относительная ошибка',False)
    series(b,video,[('tt-ucb','TT-cross UCB'),('pool-ucb','UCB по 128 точкам'),('bt-logei','GP-LogEI')],
           'б) Выбор кадров Carphone','Превышение ошибки над минимумом')
    for ax in (a,b):
        ax.legend(loc='upper right',frameon=False,fontsize=7.6)
        ax.set_ylim(top=ax.get_ylim()[1]*1.33)
    fig.savefig(ROOT/'paper/tt_objectives.pdf',metadata={'CreationDate':None})
    plt.close(fig)

    fig, (a,b) = plt.subplots(1,2,figsize=(6.45,2.65),layout='constrained')
    with (common/'snapshots.csv').open(encoding='utf-8', newline='') as f:
        shots = [r for r in csv.DictReader(f) if r['dataset']=='interactions' and int(r['level'])>=5]
    with ZipFile(common/'runs.zip') as archive:
        for i,(m,label) in enumerate([('tt-ucb','TT-cross UCB'),('exact','Полный просмотр')]):
            data = sorted((int(r['level']),float(r['cpu_seconds'])) for r in shots if r['method']==m)
            levels, times = zip(*data)
            samples = [[json.loads(archive.read(f'snapshots/interactions_{n}_{seed}.json'))
                        ['results'][m]['cpu'] for seed in range(2000,2020)] for n in levels]
            lower, median, upper = np.quantile(samples, [.25,.5,.75], axis=1)
            np.testing.assert_allclose(median, times)
            a.fill_between(levels,lower,upper,color=colors[i],alpha=.18,linewidth=0)
            a.plot(levels,times,label=label,color=colors[i],ls=styles[i],lw=1.6,marker='o',ms=3)
    a.set(yscale='log',xticks=[5,8,12,16],xlabel='Число уровней на оси',ylabel='Процессорное время, с',
          title='а) Один поиск максимума UCB')
    a.grid(axis='y',alpha=.2)
    a.legend(frameon=False,fontsize=7.5)
    series(b,[r for r in rows if r['mode']=='bo' and r['dataset']=='interactions'],
           [('tt-ucb','TT-cross UCB'),('pool-ucb','UCB по 128 точкам'),('bt-logei','GP-LogEI'),
            ('random-prefix-ucb','UCB по префиксам')],
           'б) Оптимизация на сетке $16^6$','Отклонение от минимума')
    b.set_ylim(top=b.get_ylim()[1]*1.35)
    b.legend(loc='upper right',frameon=False,fontsize=7.4)
    fig.savefig(ROOT/'paper/tt_search_scale.pdf',metadata={'CreationDate':None})
    plt.close(fig)


def main():
    rows = {}
    for series in ('real_selection', 'applied_selection'):
        with (ROOT/'results'/series/'pairs.csv').open(encoding='utf-8', newline='') as f:
            for r in csv.DictReader(f):
                key = r['dataset'], r['comparator']
                assert key not in rows
                rows[key] = r
    plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 8.3})
    budget_plots()
    fig, ax = plt.subplots(figsize=(6.45, 2.26))
    ax.set(xlim=(-1.51, 6), ylim=(-.45, 6.05))
    ax.axis('off')
    for j, title in enumerate(METHODS.values()):
        ax.text(j+.5, 5.57, title, ha='center', va='center', fontsize=8)
    for i, (name, title) in enumerate(TASKS.items()):
        y = 4.65-i
        ax.text(-.06, y, title, va='center', ha='right')
        for j, method in enumerate(METHODS):
            r = rows[name, method]
            vals = [int(r[k]) for k in ('wins','ties','losses')]
            assert sum(vals) == 20
            left = j + .07
            for count, color in zip(vals, COLORS):
                width = .86 * count/20
                ax.add_patch(Rectangle((left,y-.27),width,.18,color=color,lw=0))
                left += width
            label = ' / '.join(map(str,vals)) + ('*' if float(r['p_holm']) < .05 else '')
            ax.text(j+.5, y+.14, label, ha='center',va='center',fontsize=7.6)
    fig.legend([Patch(facecolor=c) for c in COLORS], ['Победы TT-cross UCB', 'Ничьи', 'Поражения TT-cross UCB'],
               frameon=False, loc='lower center', ncols=3, handlelength=1.3, borderaxespad=0.)
    fig.subplots_adjust(left=.01,right=.99,top=.99,bottom=.11)
    fig.savefig(ROOT/'paper/tt_completion_ucb.pdf',metadata={'CreationDate':None})
    plt.close(fig)


if __name__ == '__main__':
    main()
