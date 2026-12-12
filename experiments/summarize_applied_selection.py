"""Verify every paid call, then rebuild the exploratory three-task comparison."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from scipy.stats import binomtest
from summarize_real_selection import LABELS, TARGET, audit, plt, write_table
from run_applied_selection import (BUDGET, START, SEEDS, OUT, SHAPE, TASKS, METHODS, task, jpeg_score,
                                   prepare, network)

NAMES = {'grid33':'Сеть 33 узла', 'har':'UCI HAR', 'jpeg':'JPEG'}
UNITS = {'grid33':'Потери, кВт', 'har':'Log loss', 'jpeg':'Бит/пиксель + 0,01 × MSE'}
COLORS = ('#00695c','#265fbe','#b96512','#a84489','#6b4abc','#666666','#b73333')
save = partial(write_table, out=OUT)


def read(path):
    return json.loads((OUT/path).read_bytes())


def check(job):
    name, method, seed = job
    test, trajectory, cpu = audit(name,method,seed,task_fn=task,out=OUT)
    row = read(f'runs/{name}_{seed}_{method}.json')
    index = row['history'][int(np.argmin(row['values']))]
    assert cpu <= 1800 and len(row['curve']) == BUDGET-START+1 and np.isfinite(test)
    return dict(test=test, path=trajectory, cpu=cpu, oracle=row['oracle_cpu'], index=index)


def controls():
    refs = {}
    for name in ('grid33','har'):
        row = read(name+'_reference.json')
        assert row['task']==name and row['count']==np.prod(SHAPE)
        assert np.ravel_multi_index(tuple(row['point']),SHAPE)==row['index']
        value = task(name)[2]([row['index']])[0]
        np.testing.assert_allclose(value,row['validation'],rtol=0.,atol=1e-7)
        refs[name] = value
    jpeg = jpeg_score('china.jpg')
    test = jpeg_score('flower.jpg')
    shared = [np.full(6,i) for i in range(16)]
    chosen = min(shared,key=jpeg)
    bpp, mse = test(chosen,True)
    loss = network()
    zero = np.zeros(6)
    controls = dict(validation_minimum=refs, jpeg_common_scale=dict(level=int(chosen[0]),
                    validation=jpeg(chosen),test=test(chosen),test_bpp=bpp,test_mse=mse),
                    grid33_no_compensation=dict(validation=loss(zero,[.6,.8,1.]),test=loss(zero,[.7,.9,1.05])))
    (OUT/'controls.json').write_text(json.dumps(controls,indent=2)+'\n',encoding='utf8')
    return refs


def compare(rows):
    fig, grid = plt.subplots(2,3,figsize=(15,8.2),layout='constrained',height_ratios=[1,1.05])
    rng = np.random.default_rng(128)
    effects, curves, summary, shots, selected = [], [], [], [], []
    refs = controls()
    jpeg = jpeg_score('flower.jpg')
    steps = np.arange(START,BUDGET+1)
    for col,name in enumerate(TASKS):
        ax, box = grid[:,col]
        samples = [read(f'snapshots/{name}_{seed}.json') for seed in SEEDS]
        for seed, row in zip(SEEDS, samples):
            obs = np.random.default_rng(seed).choice(np.prod(SHAPE),BUDGET+128,replace=False)[:BUDGET]
            assert row['seed']==seed and row['name']==name and row['exact']['calls']==np.prod(SHAPE)-BUDGET
            assert np.array_equal(obs,row['observations'])
            assert all(row[field]['index'] not in obs for field in ('exact','cross','prefix'))
            assert min(row['gaps'].values()) >= -1e-10
        for method in ('tt-ucb','pool-ucb','random-prefix-ucb'):
            gaps = np.array([s['gaps'][method] for s in samples])
            shots.append(dict(dataset=name,method=method,hits=int((gaps<=1e-10).sum()),n=len(gaps),
                              gap=np.median(gaps),maximum_gap=gaps.max(),
                              cross_cpu=np.median([s['cross_cpu'] for s in samples]),
                              full_cpu=np.median([s['exact_cpu'] for s in samples])))
        ends = {}
        for j,(m,color) in enumerate(zip(METHODS,COLORS)):
            group = [rows[name,m,seed] for seed in SEEDS]
            values = np.array([r['test'] for r in group])
            paths = np.array([r['path'] for r in group])
            if name in refs:
                gap = paths[:,-1]-refs[name]
                assert gap.min()>=-1e-10
            ends[m] = values
            q1, median, q3 = np.quantile(values,[.25,.5,.75])
            cpu = np.array([r['cpu'] for r in group])
            oracle = np.array([r['oracle'] for r in group])
            details = []
            for seed,r in zip(SEEDS,group):
                point = np.array(np.unravel_index(r['index'],SHAPE))
                bpp, mse = jpeg(point,True) if name=='jpeg' else ('','')
                if name=='jpeg':
                    np.testing.assert_allclose(bpp+.01*mse,r['test'],atol=1e-12)
                    details.append((bpp,mse))
                selected.append(dict(dataset=name,method=m,seed=seed,index=r['index'],
                                     levels=' '.join(map(str,point)),validation=r['path'][-1],test=r['test'],
                                     bpp=bpp,mse=mse,search_cpu=r['cpu'],oracle_cpu=r['oracle']))
            bpp, mse = np.median(details,axis=0) if details else ('','')
            summary.append(dict(dataset=name,method=m,n=len(values),test_q1=q1,test_median=median,
                                test_q3=q3,validation=np.median(paths[:,-1]),median_search_cpu=np.median(cpu),
                                median_total_cpu=np.median(cpu+oracle),median_bpp=bpp,median_mse=mse,
                                validation_gap=np.median(gap) if name in refs else '',
                                hits=int((gap<=1e-10).sum()) if name in refs else ''))
            lo, med, hi = np.quantile(paths,[.25,.5,.75],axis=0)
            curves.extend(dict(dataset=name,method=m,step=i,q1=a,median=b,q3=c,
                               median_gap=b-refs[name] if name in refs else '')
                          for i,a,b,c in zip(steps,lo,med,hi))
            ax.step(steps,med,where='post',label=LABELS[m],lw=2.3 if m==TARGET else 1.5,color=color)
            if m==TARGET:
                ax.fill_between(steps,lo,hi,step='post',color=color,alpha=.12)
            box.scatter(values,j+np.linspace(-.20,.20,len(values)),color=color,s=12,alpha=.38)
            box.plot([q1,q3],[j,j],lw=3,color=color)
            box.plot(median,j,'D',mec='white',ms=6,color=color)
        if name in refs:
            ax.axhline(refs[name],ls=':',lw=1,color='#4c4c4c')
        ax.set(title=NAMES[name],xlabel='Запросы',xticks=(32,48,64,80,96,112,128),ylabel=UNITS[name])
        ax.grid(axis='y',alpha=.2)
        box.set(yticks=np.arange(len(METHODS)),yticklabels=[LABELS[m] for m in METHODS] if col==0 else [],
                xlabel=UNITS[name],title='Тест после 128 запросов')
        box.invert_yaxis()
        box.grid(axis='x',alpha=.2)
        for m in METHODS:
            if m==TARGET:
                continue
            delta = ends[TARGET] - ends[m]
            w,l = int((delta < -1e-10).sum()),int((delta > 1e-10).sum())
            bootstrap = rng.choice(delta,(10000,len(delta)),replace=True)
            a,b = np.quantile(np.median(bootstrap,axis=1),[.025,.975])
            effects.append(dict(dataset=name,comparator=m,wins=w,losses=l,ties=len(delta)-w-l,
                                median_difference=np.median(delta),lo=a,hi=b,
                                p=binomtest(w,w+l).pvalue if w+l else 1.))
    prev = 0.
    for i, effect in enumerate(sorted(effects,key=lambda x:x['p'])):
        prev = max(prev,min(1.,effect['p']*(len(effects)-i)))
        effect['p_holm'] = prev
    fig.legend(*grid[0,0].get_legend_handles_labels(),loc='outside lower center',ncols=4,frameon=False)
    fig.suptitle('Сетка 16⁶    ·    20 общих стартов    ·    Меньше — лучше')
    fig.savefig(OUT/'curves.png',dpi=150)
    plt.close(fig)
    for filename, records in [('endpoints.csv',summary),('curves.csv',curves),('pairs.csv',effects),
                              ('snapshots.csv',shots),('selected.csv',selected)]:
        save(filename,records)
    with ZipFile(OUT/'trials.zip','w',compression=ZIP_DEFLATED) as z:
        for directory in ('runs','snapshots'):
            for path in sorted((OUT/directory).glob('*.json')):
                z.write(path,path.relative_to(OUT).as_posix())
    print('Checked', len(rows),'trajectories and',len(TASKS)*len(SEEDS),'snapshots')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-controls',action='store_true')
    args = parser.parse_args()
    prepare()
    if args.check_controls:
        print(controls())
    else:
        jobs = [(name,m,seed) for seed in SEEDS for name in TASKS for m in METHODS]
        with ProcessPoolExecutor(max_workers=5) as pool:
            checked = dict(zip(jobs,pool.map(check,jobs)))
        compare(checked)
