"""Rebuild paired summaries of the independently scheduled axis experiments."""
from collections import Counter, defaultdict
from pathlib import Path
import math
import csv
import json
import os
import time
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '1'
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'
import numpy as np
from run_axis_study import (OUT, SIZES, SCENARIOS, REAL, HIGH, ONE, FOUR, BO,
                            jobs, methods, path_for, diagnostics)
from axis_cases import dataset
from scipy.spatial import cKDTree

REPORT = OUT/'report'


def read(path):
    return json.loads(path.read_bytes())


def write_csv(name, rows):
    if not rows:
        return
    path = REPORT/(name+'.csv')
    temp = path.with_suffix('.tmp')
    with temp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                                lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def predictions(name, seed, method, n):
    stage = 'models' if method == 'tucker' else 'uncertainty'
    f = path_for(stage,name,seed,method)
    with np.load(f.with_name(f.stem+f'_{n}.npz')) as z:
        return z['mu'],z['sd'],z['truth']


def regional_intervals(mu,truth,m,scale,distance):
    """Keep the original calibration quantile fixed across both test regions."""
    if distance is None:
        return {}
    scale=np.maximum(scale,1e-10)
    err=abs(mu-truth)/(truth[m:].std()+1e-12)
    k=min(m,int(np.ceil(.9*(m+1))))-1
    q=np.partition(err[:m]/scale[:m],k)[k]
    radius=q*scale[m:]
    near=abs(distance)<.075
    out={}
    for label,idx in [('near',near),('far',~near)]:
        if idx.any():
            out[label+'_coverage']=float(np.mean(err[m:][idx]<=radius[idx]))
            out[label+'_width']=float(2*radius[idx].mean())
            out[label+'_count']=int(idx.sum())
    return out


def uncertainty(name, seed, key):
    cache = OUT/'risk_regions'/f'{name}_{seed}.json'
    if cache.exists():
        r = read(cache)
        assert r['mask']==key
        return r['data']
    shape, axes, x, raw, dist, _, mask = dataset(name,seed)
    assert key==mask
    from run_axis_study import gp_features
    features=gp_features(x,shape,axes)
    out={}
    for n in SIZES:
        m=min(256,n//4)
        ix=np.r_[4096:4096+m,4352:5376]
        dtest=None if dist is None else dist[4352:]
        mu,sd,z=predictions(name,seed,'tucker',n)
        det,_,_=predictions(name,seed,'tucker-mean',n)
        _,ens,_=predictions(name,seed,'ensemble',n)
        np.testing.assert_allclose(z,(raw[ix]-raw[:64].mean())/max(raw[:64].std(),1e-10))
        gap=float(np.max(abs(mu-det)))
        near=cKDTree(features[:n]).query(features[ix],k=1)[0]
        rng=np.random.default_rng([seed, n, 435])
        scales={'learned':sd,'constant':np.ones_like(sd),'distance':near,
                'permuted':np.r_[rng.permutation(sd[:m]),rng.permutation(sd[m:])],
                'ensemble':ens}
        result={label:diagnostics(mu,z,m,risk,dtest) for label,risk in scales.items()}
        for label,scale in scales.items():
            result[label].update(regional_intervals(mu,z,m,scale,dtest))
        loss=(mu[m:]-z[m:])**2/(z[m:].std()+1e-12)**2
        k=len(loss)//10
        errors=np.array([loss[rng.choice(len(loss),k,replace=False)].sum() for _ in range(200)])
        result['random']={'retained_rmse':float(np.sqrt(np.maximum(0,(loss.sum()-errors)/
                                                    (len(loss)-k))).mean()),
                          'captured':float(errors.mean()/(loss.sum()+1e-20))}
        result['learned']['mean_only_max_diff']=gap
        out[str(n)]=result
    cache.parent.mkdir(parents=True,exist_ok=True)
    tmp=cache.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(mask=mask,data=out),allow_nan=False))
    tmp.replace(cache)
    return out


def describe(ident, entries):
    result=dict(**ident,pairs=len(entries))
    for k in entries[0]:
        if all(isinstance(r.get(k),(float,int)) for r in entries):
            values=[r[k] for r in entries]
            result[k]=float(np.median(values))
            if k in ('error','score','regret','retained_rmse'):
                result[k+'_q25'],result[k+'_q75']=map(float,np.quantile(values,[.25,.75]))
            if k=='mean_only_max_diff':
                result[k]=float(max(values))
    return result


def primary(values, risks):
    contrasts=defaultdict(list)
    for seed in range(7300,7324):
        def error(name, model):
            return values[name,seed,1024,model]['error']
        def add(key, difference, base, coverage=None):
            contrasts[key].append((difference,base,coverage))
        if all((t,seed,1024,a) in values for t in ('jump4','tilt45') for a in ('tucker','gp')):
            gap0=error('jump4','gp')-error('jump4','tucker')
            gap45=error('tilt45','gp')-error('tilt45','tucker')
            add('geometry',gap0-gap45,1.)
        if all(('mixed4',seed,1024,a) in values for a in ('shared','axis')):
            old=error('mixed4','shared')
            add('axis_selection',old-error('mixed4','axis'),old)
        if ('jump4',seed,1024) in risks:
            q=risks['jump4',seed,1024]
            old=q['constant']['score']
            add('interval_score',old-q['learned']['score'],old,
                q['learned']['coverage']-q['constant']['coverage'])
            old=q['random']['retained_rmse']
            add('error_triage',old-q['learned']['retained_rmse'],old)
    tests=[]
    for label, rows in contrasts.items():
        d=np.array([r[0] for r in rows])
        wins=int(sum(d>0))
        losses=int(sum(d<0))
        n=wins+losses
        p=min(1.,sum(math.comb(n,i) for i in range(min(wins,losses)+1))*2/2**n)
        delta=float(np.median(d))
        effect=float(np.median(d/np.maximum([r[1] for r in rows],1e-15)))
        cover=float(np.mean([r[2] for r in rows])) if label=='interval_score' else None
        row=dict(contrast=label,pairs=len(rows),wins=wins,losses=losses,ties=len(rows)-n,
                 median_difference=delta,scaled_effect=effect,mean_coverage_diff=cover)
        if len(rows)==24:
            rng=np.random.default_rng(349)
            ci=np.quantile(np.median(rng.choice(d,(10000,len(d))),axis=1),[.025,.975])
            row.update(p=p,low=float(ci[0]),high=float(ci[1]))
        tests.append(row)
    if len(tests)==4 and all('p' in row for row in tests):
        prev=0
        for i,row in enumerate(sorted(tests,key=lambda r:r['p'])):
            prev=min(1,max(prev,(4-i)*row['p']))
            row['holm']=prev
            row['supported']=bool(prev < .05 and row['scaled_effect']>=.05 and
                                   abs(row['mean_coverage_diff'] or 0.)<=.02)
    return tests


def charts(aggregate, stage, names):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    methods_=('tt','qtt','tucker','axis','shared','axis-learn','gp','gp-split','sptt','trees')
    names=[name for name in names if any(s==stage and t==name for s,t,_,_ in aggregate)]
    if not names:
        return
    ncols=min(3,len(names)+1)
    nrows=math.ceil((len(names)+1)/ncols)
    fig,axes=plt.subplots(nrows,ncols,figsize=(4.8*ncols,3.55*nrows),squeeze=False,
                          layout='constrained')
    handles={}
    for ax,name in zip(axes.flat,names):
        for i,method in enumerate(methods_):
            pts=sorted((n,stats) for (s,k,n,m),stats in aggregate.items()
                       if s==stage and name==k and m==method)
            if not pts:
                continue
            xx=[n for n,_ in pts]
            yy=[r['error'] for _,r in pts]
            key=method+' (по осям)' if method=='axis' else method
            handles[key],=ax.plot(xx,yy,'o-' if method in ('axis','gp','tucker') else '.--',
                                  ms=3,lw=2 if method in ('axis','gp','tucker') else 1.1,color=f'C{i}')
        if stage=='fit':
            ax.set(xscale='log',yscale='log')
            ax.set_xticks(SIZES,[str(n) for n in SIZES])
        else:
            ax.set_ylim(bottom=0)
        ax.set_title(name)
        ax.grid(alpha=.22)
    for ax in list(axes.flat)[len(names):]:
        ax.axis('off')
    axes.flat[len(names)].legend(handles.values(),handles.keys(),frameon=False,loc='center left')
    fig.supxlabel('Число наблюдений')
    fig.suptitle('Медианная нормированная ошибка на скрытых точках' if stage=='fit'
                 else 'Медианный разрыв до лучшего кандидата, доля размаха')
    fig.savefig(REPORT/f'{stage}_{names[0]}.png',dpi=125)
    plt.close(fig)


def profiles():
    """Illustrate only the first replication, independently of observed performance."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(13,7),layout='constrained')
    labels=('Скачок посередине','Сдвинутый скачок','Излом без скачка','Гладкая функция')
    for ax,name,label in zip(axes.flat,ONE,labels):
        _,_,x,y,_,_,_=dataset(name,7300)
        t=x[4352:,0]/8191.
        order=np.argsort(t)
        ax.scatter(x[:256,0]/8191.,y[:256],s=7,color='#8c909b',alpha=.5,label='Наблюдения')
        ax.plot(t[order],y[4352:][order],lw=2.2,color='black',label='Истина')
        for m,title,color in [('tucker','Tucker–TT','#007873'),('axis','Выбор базиса','#ca5700'),
                              ('gp','GP','#5454c8'),('gp-split','Два GP','#ae3574')]:
            p=path_for('models',name,7300,m)
            with np.load(p.with_name(p.stem+'_256.npz')) as z:
                pred=z['mu'][-1024:]*max(y[:64].std(),1e-10)+y[:64].mean()
            ax.plot(t[order],pred[order],lw=1.35,label=title,color=color)
        ax.set_title(label,loc='left')
        ax.grid(alpha=.21)
        ax.spines[['right','top']].set_visible(False)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='outside lower center',ncols=6)
    fig.suptitle('Одномерные примеры при 256 наблюдениях · повтор 7300')
    fig.savefig(REPORT/'profiles.png',dpi=145)
    plt.close(fig)


def main():
    REPORT.mkdir(exist_ok=True,parents=True)
    stats=defaultdict(list)
    values,risks,masks={},{},{}
    picks,sv=[],[]
    completed,trajectories=0,0
    stages=defaultdict(set)
    for stage,name,seed in jobs():
        arms=methods(stage,name)
        files=[path_for(stage,name,seed,m) for m in arms]
        if not all(p.exists() for p in files):
            continue
        # Windows can refuse an atomic replacement while another process has the
        # old file open. Never inspect a live panel before its final arrays exist.
        if stage!='bo' and not all(p.with_name(p.stem+'_4096.npz').exists() for p in files):
            continue
        if max(p.stat().st_mtime for p in files) > time.time()-2:
            continue
        data=[read(p) for p in files]
        if stage!='bo' and not all(str(SIZES[-1]) in r['checkpoints'] for r in data):
            continue
        paired=(stage=='bo',name,seed)
        masks.setdefault(paired,data[0]['mask'])
        completed+=1
        trajectories+=len(data)
        stages[name,seed].add(stage)
        for method,r in zip(arms,data):
            assert (r['method'],r['mask'],r['seed'],r['name'])==(method,masks[paired],seed,name)
            if stage=='bo':
                a=r['history']
                assert len(a)==len(set(a))==len(r['regret'])==128 and a[:32]==list(range(32))
                assert all(0<=v<=u for u,v in zip(r['regret'],r['regret'][1:]))
                for n in range(32,129,4):
                    stats['bo',name,n,method].append(dict(error=r['regret'][n-1],
                        mean_regret=float(np.mean(r['regret'][31:n:4]))))
                continue
            if r.get('spectrum'):
                sv.append(dict(task=name,seed=seed,rank99=r['spectrum']['rank99'],
                               rank999=r['spectrum']['rank999']))
            for n in SIZES:
                v=r['checkpoints'][str(n)]
                assert np.isfinite(v['error']) and np.isfinite(v['relative'])
                item={k:val for k,val in v.items() if isinstance(val,(float,int))}
                item.update(v['interval'])
                if 'stationarity' in v:
                    item['stationarity_median'],item['stationarity_mean']=v['stationarity']
                values[name,seed,n,method]=item
                if method=='axis':
                    for axis,family in enumerate(v['families']):
                        truth=r['axis_types']
                        picks.append(dict(task=name,seed=seed,budget=n,axis=axis,
                            generating=truth[axis] if truth else '',selected=family,
                            threshold=v['cuts'].get(str(axis),'') if family=='step' else ''))
    for (name,seed),done in stages.items():
        if {'models','uncertainty'}<=done:
            risk=uncertainty(name,seed,masks[False,name,seed])
            for n in SIZES:
                risks[name,seed,n]=risk[str(n)]
                for rule,entry in risk[str(n)].items():
                    stats['risk',name,n,rule].append(entry)
        # Compare completed pairs only. The first table is available before deep QTTs finish.
        for table,required in [('core',{'models'}),('fit',{'models','uncertainty','ablations','bits'})]:
            if required<=done:
                for stage in required:
                    for m in methods(stage,name):
                        for n in SIZES:
                            stats[table,name,n,m].append(values[name,seed,n,m])
    contrasts=defaultdict(list)
    for (name,seed),done in stages.items():
        for n in SIZES:
            for a,b in [('tucker','gp'),('tucker','gp-split'),('axis','shared'),('axis','gp'),
                        ('axis','tucker'),('axis-learn','tucker'),('axis','axis-nosm'),
                        ('tucker','tucker-nosm'),('tt','tt-nosm'),('spline','spline-nosm'),
                        ('tucker','tucker-nomap'),('tucker','tucker-joint'),('tucker','sptt'),
                        ('qtt','tt'),('qtt-level','qtt'),('tucker','tt')]:
                if all((name,seed,n,m) in values for m in (a,b)):
                    contrasts[name,n,a,b].append(values[name,seed,n,a]['error']-values[name,seed,n,b]['error'])
    comparisons=[]
    for (name,n,a,b),d in contrasts.items():
        comparisons.append(dict(task=name,budget=n,a=a,b=b,pairs=len(d),wins=sum(v<0 for v in d),
                                ties=sum(v==0 for v in d),losses=sum(v>0 for v in d),median_delta=float(np.median(d))))
    aggregate={k:describe(dict(task=k[1],budget=k[2],method=k[3]),items) for k,items in sorted(stats.items())}
    for table in ('fit','core','bo','risk'):
        write_csv(table,[r for k,r in aggregate.items() if k[0]==table])
    write_csv('paired',comparisons)
    write_csv('basis',picks)
    write_csv('ranks',sv)
    write_csv('primary',primary(values,risks))
    for names in (ONE,FOUR,HIGH,REAL):
        charts(aggregate,'fit',names)
    charts(aggregate,'bo',BO)
    if all('models' in stages[name,7300] for name in ONE):
        profiles()
    total=sum(1 for _ in jobs())
    max_gap=max((q['learned']['mean_only_max_diff'] for q in risks.values()),default=None)
    progress=dict(completed=completed,total=total,trajectories=trajectories,
                  risk_checks=len(risks),mean_max_diff=max_gap)
    (REPORT/'status.json').write_text(json.dumps(progress,indent=2))
    lines=['# Проверка выбора базиса по осям','',
           f'В основной серии завершено {completed} из {total} групп. '
           f'В полные группы вошло {trajectories} траекторий. '
           'Первые повторы служат иллюстрациями, сравнение гипотез проводится по всем запланированным парам.',
           '', 'Меньше ошибка — точнее восстановление. В каждой строке указано число пар. '
           'В таблице первичных проверок положительная разность означает эффект в ожидаемом направлении. '
           'Столбец holm появится после завершения всех четырёх проверок.', '']
    for f,title in [('primary','Четыре основные проверки'),('fit','Все варианты восстановления'),
                    ('core','Основные модели'),('paired','Парные разности ошибок'),
                    ('basis','Выбранные базисы по осям'),('ranks','Ранги развёрток'),
                    ('risk','Проверка интервалов и отбора точек'),('bo','Поиск максимума')]:
        if (REPORT/(f+'.csv')).exists():
            lines.append(f'- [{title}]({f}.csv)')
    lines.extend(['','Дополнительная серия с 16 384 наблюдениями сохраняется отдельно в large.csv.'])
    for file in sorted(REPORT.glob('*.png')):
        lines.extend(['',f'![{file.stem}]({file.name})'])
    (REPORT/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(progress,flush=True)


if __name__=='__main__':
    main()
