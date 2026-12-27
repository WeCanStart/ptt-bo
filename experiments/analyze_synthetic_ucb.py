"""Audit all histories, not just summary metrics; report paired results and uncertainty."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest
import synthetic_ucb as s
from confirm_synthetic_ucb import SETS,ARMS


DEST=Path(__file__).resolve().parents[1]/'results'/'synthetic_ucb'
TARGET='tt@10'


def holm(p):
    order=np.argsort(p)
    ans=np.ones(len(p))
    ans[order]=np.minimum(1,np.maximum.accumulate(np.array(p)[order]*np.arange(len(p),0,-1)))
    return ans


def history(task,seed,arm,archive,first=None,arms=ARMS):
    x,y,shape,axes,key=s.data(task,seed)
    if archive is None:
        rec=json.loads(s.path(task,seed,arm).read_bytes())
        assert (rec['task'],rec['seed'],rec['method'],rec['mask'])==(task,seed,arm,key)
        ids=np.asarray(rec['history'])
    else:
        ids=archive[task][seed-first,arms.index(arm)].astype(int)
    assert ids.shape==(128,) and np.all((ids>=0)&(ids<len(y))) and len(set(ids))==128
    np.testing.assert_array_equal(ids[:32],np.arange(32))
    loss=(y.max()-np.maximum.accumulate(y[ids]))/np.ptp(y)
    if archive is None:np.testing.assert_array_equal(loss,rec['regret'])
    # For a separable cascade, fixing the two inverting modes exposes a row of 16 high values.
    if task in ('invert-3','fixed-3'):
        opt=x[y.argmax()]
        pair=(x[ids,:2]==opt[:2]).all(axis=1)
    else:pair=np.zeros(128,bool)
    return ids,loss,pair


def evaluate(task,first,count,archive,arms=ARMS):
    ids=np.empty((count,len(arms),128),dtype=np.int16)
    loss=np.empty(ids.shape,dtype=float)
    pairs=np.zeros_like(ids,dtype=bool)
    for i,seed in enumerate(range(first,first+count)):
        for j,m in enumerate(arms):
            ids[i,j],loss[i,j],pairs[i,j]=history(task,seed,m,archive,first,arms)
    assert np.all(loss[:,:,:32]==loss[:,0:1,:32])
    return ids,loss,pairs


def paired(task,loss,pairs,arms=ARMS):
    n=len(loss)
    rng=np.random.default_rng([n,9473])
    boot=rng.integers(n,size=(20000,n))
    end=loss[:,:,-1]
    area=loss[:,:,35::4].mean(2)
    hit=end==0
    j=arms.index(TARGET)
    rows=[]
    for i,m in enumerate(arms):
        gains=int((hit[:,j]&~hit[:,i]).sum())
        losses=int((hit[:,i]&~hit[:,j]).sum())
        p=binomtest(gains,gains+losses,.5).pvalue if gains+losses else 1.
        row=dict(task=task,method=m,repeats=n,hits=int(hit[:,i].sum()),success=hit[:,i].mean(),
                 regret=end[:,i].mean(),mean_curve=area[:,i].mean(),
                 only_tt=gains,only_other=losses,p_exact=p)
        for key,z in [('regret',end),('area',area),('success',hit.astype(float))]:
            diff=z[:,j]-z[:,i]
            row[key+'_delta']=diff.mean()
            row[key+'_lo'],row[key+'_hi']=np.percentile(diff[boot].mean(1),[2.5,97.5])
        if task in ('invert-3','fixed-3'):
            no_pair=~pairs[:,i,:32].any(1)
            row['unseen_pair_starts']=int(no_pair.sum())
            row['found_pair']=int(pairs[no_pair,i].any(1).sum())
            row['found_max_when_unseen']=int(hit[no_pair,i].sum())
        rows.append(row)
    other=[u for u in rows if u['method']!=TARGET]
    for u,p in zip(other,holm([z['p_exact'] for z in other])):u['p_holm']=p
    return rows


def summarize(archive=None,replication=False):
    from replicate_synthetic_ucb import SEEDS,TASK,ARMS as repeat_arms
    arms=repeat_arms if replication else ARMS
    sets={TASK:(SEEDS.start,len(SEEDS))} if replication else SETS
    prefix='replication_' if replication else ''
    DEST.mkdir(exist_ok=True,parents=True)
    records,curves,runs,mechanism=[],[],[],[]
    packed={}
    for task,(first,count) in sets.items():
        ids,loss,pairs=evaluate(task,first,count,archive,arms)
        packed[task]=ids
        records.extend(paired(task,loss,pairs,arms))
        for j,m in enumerate(arms):
            for i in range(count):
                runs.append(dict(task=task,seed=first+i,method=m,regret=loss[i,j,-1],
                                 mean_curve=loss[i,j,35::4].mean(),hit=int(loss[i,j,-1]==0)))
            for n in range(32,129,4):
                z=loss[:,j,n-1]
                curves.append(dict(task=task,method=m,n=n,mean_regret=z.mean(),success=(z==0).mean()))
                if task in ('fixed-3','invert-3'):
                    unseen=~pairs[:,j,:32].any(1)
                    mechanism.append(dict(task=task,method=m,n=n,unseen_starts=unseen.sum(),
                                          found_pair=pairs[unseen,j,:n].any(1).sum(),
                                          found_optimum=(z[unseen]==0).sum()))
    if archive is None:np.savez_compressed(DEST/(prefix+'histories.npz'),**packed)
    pd.DataFrame(records).to_csv(DEST/(prefix+'summary.csv'),index=False,float_format='%.10g')
    pd.DataFrame(curves).to_csv(DEST/(prefix+'curves.csv'),index=False,float_format='%.10g')
    pd.DataFrame(mechanism).to_csv(DEST/(prefix+'discovery.csv'),index=False)
    pd.DataFrame(runs).to_csv(DEST/(prefix+'runs.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
    return pd.DataFrame(records)


def pilots():
    rows=[]
    for f in s.OUT.glob('*/*.json'):
        if not 9000<=int(f.name.split('_')[0])<9032:continue
        task=f.parent.name
        seed,arm=f.stem.split('_',1)
        ids,z,_=history(task,int(seed),arm,None)
        rows.append(dict(task=task,seed=int(seed),method=arm,regret=z[-1],hit=int(z[-1]==0),
                         mean_curve=z[35::4].mean()))
    frame=pd.DataFrame(rows).sort_values(['task','seed','method'])
    assert len(frame)==560+672+576+144
    frame.to_csv(DEST/'pilots.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    for base in ('tt','gp','hamming','trees','additive','ensemble','sptt','frozen'):
        choices=[base+'@0' if base!='frozen' else 'tt@0',base,base+'@4',base+'@10',base+'@20']
        df=frame[frame.task.eq('invert-3')&frame.method.isin(choices)].groupby('method')
        assert len(df)==5 and df.size().eq(12).all()
        best=df[['regret','mean_curve']].mean().sort_values(['regret','mean_curve']).index[0]
        print('Pilot choice',base,best)
        assert best in ARMS


if __name__=='__main__':
    import sys
    repeat='--replication' in sys.argv
    if '--archive' in sys.argv:
        with np.load(DEST/('replication_histories.npz' if repeat else 'histories.npz'),allow_pickle=False) as archive:
            df=summarize({t:archive[t] for t in archive.files},repeat)
    else:
        DEST.mkdir(exist_ok=True,parents=True)
        if not repeat:pilots()
        df=summarize(replication=repeat)
    print(df.pivot(index='method',columns='task',values='hits'))
    print(df[df.task=='invert-3'][['method','regret','mean_curve','regret_lo','regret_hi','p_holm']].round(5))
