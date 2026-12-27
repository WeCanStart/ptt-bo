"""Only report complete 16-way comparisons. Work in progress is counted separately."""
import run_regime as r
import queue_regime as q
import regime_controls as c
import regime_search as bo
import json,time,os
from pathlib import Path
import numpy as np
import pandas as pd

OUT=r.OUT/'report'


def load(p):
    return json.loads(p.read_bytes()) if p.is_file() else None


def write(name,rows):
    if not rows:return
    OUT.mkdir(exist_ok=True,parents=True)
    file=OUT/(name+'.csv')
    tmp=file.with_suffix(f'.{os.getpid()}.tmp')
    pd.DataFrame(rows).to_csv(tmp,index=False,float_format='%.9g')
    tmp.replace(file)


def compare(rows,task,n,values,base,**fields):
    vals=np.asarray(values)
    assert np.isfinite(vals).all() and len(vals)==len(r.SEEDS)
    lo,med,hi=np.percentile(vals,[25,50,75])
    row=dict(task=task,n=n,seeds=len(vals),median=med,q25=lo,q75=hi,**fields)
    for name,y in base.items():
        diff=vals-y
        row[name+'_wins']=int(np.sum(diff<0))
        row[name+'_ties']=int(np.sum(diff==0))
        row[name+'_delta']=np.median(diff)
    rows.append(row)


def recovery(status):
    summary,segments,contrasts,overlaps,training,log_rows=[],[],[],[],[],[]
    for task in c.TASKS:
        main=(*q.methods(task),*c.controls(task))
        models=(*main,*c.RANKS) if task in c.RANK_TASKS else main
        logs=tuple('log-'+m for m in c.LOG)
        if task.startswith('vp9'):models=(*models,*logs)
        data={}
        for seed in r.SEEDS:
            panel={m:load(r.path(task,seed,m)) for m in models}
            for m,row in panel.items():
                if row:assert (row['method'],row['seed'],row['task'])==(m,seed,task)
            assert len({v['mask'] for v in panel.values() if v})<=1
            data[seed]=panel
        for n in q.sizes(task):
            def ck(m,s):
                return (data[s][m] or {}).get('checkpoints',{}).get(str(n))
            def full(methods):
                return [s for s in r.SEEDS if all(ck(m,s) for m in methods)]
            complete=full(main)
            status.append(dict(study='recovery',task=task,n=n,methods=len(main),
                               pairs=len(complete),expected=len(main)*len(r.SEEDS),
                               ready=sum(bool(ck(m,s)) for m in main for s in r.SEEDS)))
            if task not in r.CODECS:
                overlap=[load(r.OUT/'overlap'/f'{task}_{s}.json') for s in r.SEEDS]
                if all(overlap):
                    overlaps.append(dict(task=task,n=n,**{k:np.median([a['counts'][str(n)][k] for a in overlap])
                                                        for k in ('unique','overlap')}))
            if task in c.RANK_TASKS and n>=1024:
                arms=['tt-nosm',*c.RANKS]
                status.append(dict(study='rank',task=task,n=n,methods=len(arms),pairs=len(full(arms)),
                                   expected=16*len(arms),ready=sum(bool(ck(m,s)) for m in arms for s in r.SEEDS)))
                if len(full(arms))==16:
                    orig=np.array([ck('tt-nosm',s)['error'] for s in r.SEEDS])
                    for m in arms:
                        compare(training,task,n,[ck(m,s)['error'] for s in r.SEEDS],
                                {'original':orig},method=m)
            if len(complete)!=16:continue
            if task.startswith('vp9') and n in (1024,4096):
                status.append(dict(study='log',task=task,n=n,methods=len(logs),pairs=len(full(logs)),
                                   expected=16*len(logs),ready=sum(bool(ck(m,s)) for m in logs for s in r.SEEDS)))
                if len(full(logs))==16:
                    for m in logs:
                        orig=np.array([ck(m[4:],s)['error'] for s in complete])
                        recs=[ck(m,s) for s in complete]
                        assert not sum(d['nonpositive'] for d in recs)
                        compare(log_rows,task,n,[d['error'] for d in recs],{'raw':orig},method=m,
                                speed_mae=np.median([d['speed_mae'] for d in recs]))
                        actual=np.array([d['actual'] for d in recs])
                        pred=np.array([d['transitions'] for d in recs])
                        for j in range(6):
                            contrasts.append(dict(task=task,n=n,method=m,transition=j+1,
                                true=np.median(actual[:,j]),estimated=np.median(pred[:,j]),
                                abs_error=np.median(abs(actual[:,j]-pred[:,j]))))
            base={m:np.array([ck(m,s)['error'] for s in complete]) for m in ('gp','additive','trees')}
            for m in main:
                records=[ck(m,s) for s in complete]
                fields=dict(method=m,mae=np.median([d['mae'] for d in records]),
                            cpu=np.median([d['cpu']+d.get('selection_cpu',0.) for d in records]))
                if task.startswith('vp9'):
                    fields.update(speed_mae=np.median([d['speed_mae'] for d in records]),
                                  nonpositive=sum(d['nonpositive'] for d in records))
                    if n in (1024,4096) and m in (*c.REPLAY,*c.controls(task)):
                        aug=[d if 'transitions' in d else load(r.OUT/'transitions'/f'{task}_{s}_{m}_{n}.json')
                             for s,d in zip(complete,records)]
                        if all(aug):
                            for s,d in zip(complete,aug):
                                if 'mask' in d:assert d['mask']==data[s][m]['mask']
                            actual=np.array([d['actual'] for d in aug])
                            pred=np.array([d['transitions'] for d in aug])
                            for j in range(6):
                                contrasts.append(dict(task=task,n=n,method=m,transition=j+1,
                                    true=np.median(actual[:,j]),estimated=np.median(pred[:,j]),
                                    abs_error=np.median(abs(actual[:,j]-pred[:,j]))))
                compare(summary,task,n,[d['error'] for d in records],base,**fields)
                for k in records[0]['segments']:
                    segments.append(dict(task=task,n=n,method=m,segment=k,
                                         median=np.median([d['segments'][k] for d in records])))
    for name,rows in zip(['recovery','groups','transitions','overlap','rank','log_time'],
                         [summary,segments,contrasts,overlaps,training,log_rows]):write(name,rows)


def search(status):
    rows=[]
    for t in bo.TASKS:
        groups=[]
        ready=0
        for seed in r.SEEDS:
            runs={m:load(bo.path(t,seed,m)) for m in bo.ARMS}
            ready+=sum(v is not None for v in runs.values())
            if not all(runs.values()):continue
            assert len({v['mask'] for v in runs.values()})==1
            assert len({tuple(v['rows'][:32]) for v in runs.values()})==1
            for m,v in runs.items():
                assert (v['task'],v['seed'],v['method'])==(t,seed,m)
                loss=np.asarray(v['regret'])
                assert len(loss)==len(set(v['rows']))==128 and np.all(np.diff(loss)<=0) and loss.min()>=0
            groups.append(runs)
        status.append(dict(study='search',task=t,n=128,methods=len(bo.ARMS),pairs=len(groups),
                           expected=len(bo.ARMS)*len(r.SEEDS),ready=ready))
        if len(groups)<16:continue
        for n in range(32,129,4):
            scores={m:np.array([a[m]['regret'][n-1] for a in groups]) for m in bo.ARMS}
            base={m:scores[m] for m in ('gp','gp-ei','additive','trees','random')}
            for m in bo.ARMS:
                compare(rows,t,n,scores[m],base,method=m,hits=sum(scores[m]==0))
    write('search',rows)


def report():
    status=[]
    recovery(status)
    search(status)
    write('status',status)
    print(time.ctime(),pd.DataFrame(status).groupby('study')[['ready','expected']].sum(),flush=True)
    return all(z['ready']==z['expected'] for z in status)


if __name__=='__main__':
    import sys
    if '--watch' in sys.argv:
        with q.lock('summary'):
            while True:
                if report():break
                busy=False
                for name in ('vp9','extra','metro','lrzip','search','linear','log'):
                    try:
                        with q.lock(name):pass
                    except OSError:busy=True
                if not busy:
                    report()
                    break
                time.sleep(1800)
    else:report()
