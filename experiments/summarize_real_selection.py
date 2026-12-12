"""Audit 128-query real selection trials and rebuild all aggregate tables."""
import csv
import json
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

from run_real_selection import TASKS, OUT, SEEDS, METHODS, START, BUDGET, SHAPE, task

LABELS = {'tt-ucb': 'TT-cross UCB', 'pool-ucb': 'UCB по пулу', 'random-prefix-ucb': 'UCB по префиксам',
          'tt-mean': 'TT по среднему', 'bt-logei': 'GP-LogEI', 'coordinate': 'Покоординатный',
          'random': 'Случайный'}
NAMES = {'carphone': 'Carphone', 'indian-pines': 'Indian Pines'}
TARGET = 'tt-ucb'


def write_table(name, rows, out=OUT):
    with (out/name).open('w', encoding='utf8', newline='') as f:
        csvout = csv.DictWriter(f, fieldnames=rows[0])
        csvout.writeheader()
        csvout.writerows(rows)


def read(path):
    return json.loads((OUT/path).read_bytes())


def audit(name, method, seed, *, task_fn=task, out=OUT):
    data = json.loads((out/f'runs/{name}_{seed}_{method}.json').read_bytes())
    assert (name, method, seed, 'ok') == tuple(data[k] for k in ('dataset','method','seed','status'))
    assert data.get('parameter', 0) == METHODS[method]
    indices = data['history']
    assert len(set(indices)) == len(indices) == BUDGET
    assert data['initial'] == indices[:START] == np.random.default_rng(seed).choice(
        np.prod(SHAPE), START, replace=False).tolist()
    shape, _, score, test, optimal, split = task_fn(name)
    assert shape == tuple(data['shape']) and split == data['split'] and optimal == data['optimum']
    assert min(indices) >= 0 and max(indices) < np.prod(shape)
    values = score(indices)
    np.testing.assert_allclose(values, data['values'], rtol=1e-10)
    path = np.minimum.accumulate(values)[START-1:] - (optimal or 0.)
    np.testing.assert_allclose(path, [data['curve'][str(i)]['error'] for i in range(START, BUDGET+1)], atol=1e-10)
    endpoint = path[-1]
    if test:
        endpoint = test(indices[int(np.argmin(values))])
        np.testing.assert_allclose(endpoint, data['test_error'], rtol=1e-10)
    return endpoint, path, data['search_cpu']


def main():
    rng = np.random.default_rng(128)
    effects, curves, summary, shots = [], [], [], []
    fig, axes = plt.subplots(1, 2, layout='constrained', figsize=(11, 4.7))
    colors = ('#00695c','#265fbe','#b96512','#a84489','#6b4abc','#666666','#b73333')
    for name, ax in zip(TASKS, axes):
        baseline = read('validation_reference.json')['optimum'] if name=='indian-pines' else 0.
        samples = [read(f'snapshots/{name}_{seed}.json') for seed in SEEDS]
        for seed, row in zip(SEEDS, samples):
            assert row['seed']==seed and row['name']==name and row['exact']['calls']==np.prod(SHAPE)-BUDGET
            assert row['exact']['index'] not in row['observations'] and len(set(row['observations']))==BUDGET
        for method in ('tt-ucb','pool-ucb','random-prefix-ucb'):
            gaps = np.array([s['gaps'][method] for s in samples])
            shots.append(dict(dataset=name, method=method, hits=int((gaps<=1e-10).sum()), n=len(gaps),
                              gap=np.median(gaps), cross_cpu=np.median([s['cross_cpu'] for s in samples]),
                              full_cpu=np.median([s['exact_cpu'] for s in samples])))
        ends = {}
        for (m, color) in zip(METHODS, colors):
            endpoint, trajectories, seconds = map(np.array, zip(*(audit(name, m, seed) for seed in SEEDS)))
            regret = trajectories[:,-1]-baseline
            assert min(regret) >= -1e-8
            ends[m] = endpoint
            q1, median, q3 = np.quantile(endpoint,[.25,.5,.75])
            summary.append(dict(dataset=name, method=m, n=len(endpoint), q1=q1, median=median, q3=q3,
                                median_search_cpu=np.median(seconds),
                                search_gap=np.median(regret), hits=int((regret<=1e-10).sum())))
            lo, med, hi = np.quantile(trajectories,[.25,.5,.75],axis=0)
            steps = np.arange(START, BUDGET+1)
            curves.extend(dict(dataset=name,method=m,step=i,q1=a,median=b,q3=c,median_gap=b-baseline)
                          for i,a,b,c in zip(steps,lo,med,hi))
            ax.step(steps, med-baseline, where='post', label=LABELS[m], lw=2.3 if m==TARGET else 1.5, color=color)
            if m==TARGET:
                ax.fill_between(steps,lo-baseline,hi-baseline,step='post',color=color,alpha=.12)
        ax.set(title=NAMES[name], xlabel='Запросы', xticks=(32,48,64,80,96,112,128),
               ylabel='MSE сверх оптимума' if name=='carphone' else 'Ошибка сверх оптимума валидации')
        ax.grid(axis='y', alpha=.2)
        for m in METHODS:
            if m==TARGET:
                continue
            delta = ends[TARGET] - ends[m]
            w,l = int((delta < -1e-10).sum()),int((delta > 1e-10).sum())
            bootstrap = rng.choice(delta, (10000, len(delta)),replace=True)
            a,b = np.quantile(np.median(bootstrap,axis=1),[.025,.975])
            effects.append(dict(dataset=name, comparator=m, wins=w, losses=l, ties=len(delta)-w-l,
                                median_difference=np.median(delta), lo=a, hi=b,
                                p=binomtest(w,w+l).pvalue if w+l else 1.))
    prev = 0.
    for i, effect in enumerate(sorted(effects,key=lambda x:x['p'])):
        prev = max(prev,min(1.,effect['p']*(len(effects)-i)))
        effect['p_holm'] = prev
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center',ncols=4,frameon=False)
    fig.suptitle('Выбор шести кадров или каналов на сетке 16⁶')
    fig.savefig(OUT/'curves.png',dpi=150)
    plt.close(fig)
    for filename, rows in [('endpoints.csv',summary),('curves.csv',curves),('pairs.csv',effects),('snapshots.csv',shots)]:
        write_table(filename,rows)
    with ZipFile(OUT/'trials.zip','w',compression=ZIP_DEFLATED) as z:
        for directory in ('runs','snapshots'):
            for path in sorted((OUT/directory).glob('*.json')):
                z.write(path,path.relative_to(OUT).as_posix())
    print('Checked', len(summary)*len(SEEDS), 'trajectories and', len(TASKS)*len(SEEDS), 'snapshots')


if __name__ == '__main__':
    main()
