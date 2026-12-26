"""Report only matched trajectories, and show denominators even during the run."""
import csv
from collections import defaultdict
import json
import math
from statistics import median
import os
for k in ('MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[k] = '1'
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'
from run_structure_day import OUT, SEEDS, BUDGETS, jobs, methods, path_for


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def observations():
    rows = defaultdict(dict)
    for stage, name, seed in jobs():
        arms = methods(stage, name)
        files = {m: path_for(stage, name, seed, m) for m in arms}
        if stage == 'transfer':
            for m, ref in [('tt', 'tt'), ('gp', 'gp-update')]:
                files[m] = OUT.parent/'completion_scaling'/f'{name}_{seed}_{ref}.json'
        if not all(p.exists() for p in files.values()):
            continue
        data = {m: read(p) for m, p in files.items()}
        assert len({r['mask'] for r in data.values()}) == 1
        if stage == 'bo':
            for r in data.values():
                assert r['history'][:32] == list(range(32))
                assert len(set(r['history'])) == len(r['history']) == len(r['regret']) == 128
                assert all(0 <= b <= a for a, b in zip(r['regret'], r['regret'][1:]))
            sizes = range(32, 129, 4)
        else:
            sizes = BUDGETS if stage == 'fit' else [2**i for i in range(5, 15)]
        for n in sizes:
            if stage != 'bo' and not all(str(n) in r['checkpoints'] for r in data.values()):
                continue
            block = {}
            for m, r in data.items():
                if stage == 'bo':
                    rec = dict(error=r['regret'][n-1])
                    if n == 128:
                        rec['mean_regret'] = sum(r['regret'][31::4])/25
                        if 'test_mse' in r:
                            rec['test_mse'] = r['test_mse']
                else:
                    c = r['checkpoints'][str(n)]
                    rec = dict(error=c.get('error', c.get('relative')))
                    for metric in ('test_rmse', 'train_rmse', 'coverage90'):
                        if metric in c:
                            rec[metric] = c[metric]
                    if r.get('parameters') is not None and m != 'gp':
                        rec['parameters'] = r['parameters']
                assert math.isfinite(rec['error'])
                block[m] = rec
            rows[stage, name, n][seed] = block
    return rows


def write_csv(out, name, records):
    if not records:
        return
    path = out/name
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in records for k in r)))
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)


def contrast(runs, a, b):
    delta = [r[a]['error'] - r[b]['error'] for r in runs.values()]
    w, l = sum(d<0 for d in delta), sum(d>0 for d in delta)
    p = min(1., sum(math.comb(w+l, i) for i in range(min(w,l)+1))*2/2**(w+l))
    return dict(pairs=len(delta), wins=w, ties=len(delta)-w-l, losses=l,
                median_delta=median(delta), p=p)


def plot(out, records, stage):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator
    names = list(dict.fromkeys(r['task'] for r in records if r['stage']==stage))
    if not names:
        return
    ncols = min(3, len(names)+1)
    nrows = math.ceil((len(names)+1)/ncols)
    fig, grid = plt.subplots(nrows, ncols, figsize=(4.5*ncols, 3.2*nrows), squeeze=False,
                             layout='constrained')
    focus = ('tt', 'qtt', 'qtt-level', 'spline', 'tucker', 'hybrid', 'gp', 'trees', 'random')
    legends = ('TT', 'QTT', 'QTT по разрядам', 'Сплайны', 'Tucker–TT', 'Гибрид',
               'GP Матерна', 'Деревья', 'Случайный поиск')
    handles = {}
    for ax, name in zip(grid.flat, names):
        part = [r for r in records if r['stage']==stage and r['task']==name]
        for j, (m, label) in enumerate(zip(focus, legends)):
            line = sorted((r for r in part if r['method']==m), key=lambda r:r['budget'])
            if not line:
                continue
            handles[label], = ax.plot([r['budget'] for r in line], [r['error'] for r in line],
                                      color=f'C{j}', linestyle='-' if m in ('tt','gp','tucker') else '--',
                                      linewidth=2.2 if m in ('tucker','gp') else 1.2)
        ax.set_title(f"{name}  ·  n = {min(r['pairs'] for r in part)}", loc='left')
        if stage != 'bo':
            ax.set_xscale('log', base=2)
            ax.set_yscale('log')
            ticks = BUDGETS if stage == 'fit' else (32,128,512,2048,8192,16384)
            ax.set_xticks(ticks, [str(k) for k in ticks], fontsize=8)
        else:
            ax.set_ylim(bottom=0)
            ax.xaxis.set_major_locator(FixedLocator([32, 64, 96, 128]))
        ax.grid(alpha=.21, which='both')
    for ax in list(grid.flat)[len(names):]:
        ax.axis('off')
    grid.flat[len(names)].legend(handles.values(), handles.keys(), frameon=False, loc='center left')
    fig.supxlabel('Число наблюдений')
    fig.suptitle({'fit':'Ошибка на скрытых точках относительно разброса значений',
                  'bo':'Разрыв до максимума в наборе кандидатов, доля размаха',
                  'transfer':'Относительная ошибка восстановления тензора'}[stage]+' · медианы')
    fig.savefig(out/f'{stage}.png', dpi=140)
    plt.close(fig)


def main():
    out = OUT/'report'
    out.mkdir(exist_ok=True, parents=True)
    records, contrasts, primary, ends, search_checks = [], [], [], [], []
    for (stage, name, n), runs in observations().items():
        header = dict(stage=stage, task=name, budget=n)
        end = n == {'fit':1024, 'bo':128, 'transfer':16384}[stage]
        first = next(iter(runs.values()))
        for m in first:
            rows = [r[m] for r in runs.values()]
            stats = {k:median(r[k] for r in rows) for k in first[m]}
            row = dict(**header, method=m, pairs=len(runs), **stats)
            records.append(row)
            if end:
                ends.append(row)
        if not end:
            continue
        for a,b in [('tucker','gp'), ('qtt','tt'), ('qtt-level','qtt'), ('tucker','spline'),
                    ('hybrid','tucker'), ('tucker','matched'), ('tt','gp'), ('tt','tt-greedy'),
                    ('tucker','tucker-greedy'), ('hybrid','hybrid-greedy'), ('tucker','trees'),
                    ('tucker','gp-ei'), ('tucker','random')]:
            if a in first and b in first:
                c = contrast(runs, a, b)
                c.pop('p')
                contrasts.append(dict(**header, a=a, b=b, **c))
                if stage == 'bo':
                    for metric in ('mean_regret', 'test_mse'):
                        if metric not in first[a]:
                            continue
                        gaps = [r[a][metric]-r[b][metric] for r in runs.values()]
                        search_checks.append(dict(**header, a=a, b=b, metric=metric,
                            pairs=len(gaps), wins=sum(d<0 for d in gaps), ties=sum(d==0 for d in gaps),
                            median_delta=median(gaps)))
        clean = {s:r for s, r in runs.items() if s != SEEDS.start}
        if len(clean) == (16 if stage == 'transfer' else 15):
            primary.append(dict(**header, **contrast(clean, 'tucker', 'gp')))
    prev = 0.
    for i, r in enumerate(sorted(primary, key=lambda a:a['p'])):
        prev = min(1., max(prev, r['p']*(25-i)))
        r['holm'] = prev
    for name, items in [('curves.csv', records), ('endpoints.csv', ends),
                        ('comparisons.csv', contrasts), ('primary.csv', primary),
                        ('search_checks.csv', search_checks)]:
        write_csv(out, name, items)
    for stage in ['fit', 'bo', 'transfer']:
        plot(out, records, stage)
    print('Matched panels', sum(r['pairs'] for r in ends if r['method']=='tt'), 'of 400.',
          'Complete primary comparisons', len(primary), 'of 25.', flush=True)


if __name__ == '__main__':
    main()
