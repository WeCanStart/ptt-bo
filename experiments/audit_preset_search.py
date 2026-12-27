"""Audit selections, archive compact histories, and replay with no model fits."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from analyze_synthetic_ucb import holm
import preset_search as p

DEST=Path(__file__).resolve().parents[1]/'results'/'preset_search'
WEIGHTS=(1,2,4,6,10,16,25)
TUNE=('tt@0',)+tuple(m+(f'@{b}' if b>1 else '') for m in ['tt','frozen','gp'] for b in WEIGHTS)+('gp-ei',)
FINAL=('tt@10','tt@0','frozen@10','gp@6','gp-ei','shuffled@10','gp@4')
SEEDS=range(34000,34256)

def audit(prefix,tasks,seeds,arms,replay):
    DEST.mkdir(parents=True,exist_ok=True)
    pack=DEST/(prefix+'.npz')
    size=(len(tasks),len(seeds),len(arms))
    if replay:
        with np.load(pack,allow_pickle=False) as z:
            assert tuple(z['tasks'])==tasks and tuple(z['arms'])==arms
            np.testing.assert_array_equal(z['seeds'],list(seeds))
            history,keys,seconds=z['history'],z['keys'],z['cpu']
    else:
        history=np.zeros((*size,128),dtype=np.int16)
        seconds=np.zeros(size)
        keys=np.empty(size[:2],dtype='U64')
    rows,tests,curves=[],[],[]
    for k,t in enumerate(tasks):
        loss=np.zeros((*size[1:],128))
        pair=np.zeros_like(loss,dtype=bool)
        for i,seed in enumerate(seeds):
            x,y,shape,axes,key=p.inputs(t,seed)
            assert len(np.unique(x,axis=0))==len(x)==4096 and np.ptp(y)>0
            if not replay:keys[k,i]=key
            assert keys[k,i]==key
            for j,m in enumerate(arms):
                if not replay:
                    rec=json.loads(p.path(t,seed,m).read_bytes())
                    assert (rec['task'],rec['seed'],rec['method'],rec['mask'])==(t,seed,m,key)
                    assert max(rec['history'])<4096 and min(rec['history'])>=0
                    history[k,i,j]=rec['history']
                    seconds[k,i,j]=rec['cpu']
                ids=history[k,i,j].astype(int)
                assert len(set(ids))==128 and ids.min()>=0 and ids.max()<len(y)
                np.testing.assert_array_equal(ids[:32],np.arange(32))
                loss[i,j]=(y.max()-np.maximum.accumulate(y[ids]))/np.ptp(y)
                pair[i,j]=np.maximum.accumulate((x[ids,:2]==x[y.argmax(),:2]).all(1))
                if not replay:np.testing.assert_allclose(loss[i,j],rec['regret'],atol=1e-14)
        end=loss[:,:,-1]
        hit=end==0
        hidden=~pair[:,0,31]
        for j,m in enumerate(arms):
            rows.append(dict(task=t,method=m,n=len(seeds),hits=hit[:,j].sum(),
                regret=end[:,j].mean(),auc=loss[:,j,35::4].mean(),cpu_median=np.median(seconds[k,:,j]),
                unseen=hidden.sum(),found_pair=pair[hidden,j,-1].sum(),hit_unseen=hit[hidden,j].sum()))
            for n in range(32,129,4):
                curves.append(dict(task=t,method=m,n=n,hits=(loss[:,j,n-1]==0).sum(),
                    regret=loss[:,j,n-1].mean(),pairs=pair[:,j,n-1].sum()))
            if prefix in ('screen','tune') or j==0:continue
            tests.append(compare(hit[:,0],hit[:,j],m))
    if not replay:
        np.savez_compressed(pack,history=history,keys=keys,cpu=seconds,tasks=tasks,arms=arms,seeds=list(seeds))
    def save(name,items):
        frame=pd.DataFrame(items)
        frame.to_csv(DEST/(name+'.csv'),index=False,float_format='%.12g',lineterminator='\n')
        return frame
    frame=save(prefix,rows)
    if prefix=='tune':
        for name,want in [('tt','tt@10'),('gp','gp@6'),('frozen','frozen@10')]:
            opts=frame[frame.method.map(lambda m:m.split('@')[0]==name and m!='tt@0')]
            assert opts.sort_values(['hits','regret'],ascending=[False,True],kind='stable').iloc[0].method==want
    if tests:
        for d,h in zip(tests,holm([d['p'] for d in tests])):d['holm']=h
        save(prefix+'_tests',tests)
        save(prefix+'_curves',curves)
        print(frame.to_string(index=False))
        print(pd.DataFrame(tests).to_string(index=False))

def compare(a,b,name):
    wins=int((a&~b).sum())
    losses=int((~a&b).sum())
    delta=a.astype(float)-b
    rng=np.random.default_rng(90041)
    lo,hi=np.quantile(delta[rng.integers(len(a),size=(20000,len(a)))].mean(1),[.025,.975])
    return dict(vs=name,wins=wins,losses=losses,diff=delta.mean(),low=lo,high=hi,
                p=binomtest(wins,wins+losses).pvalue if wins+losses else 1.)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--replay',action='store_true')
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--gain',action='store_true')
    args=parser.parse_args()
    audit('screen',p.TASKS,range(33000,33012),p.EARLY,args.replay)
    audit('tune',('combiner',),range(33000,33032),TUNE,args.replay)
    if not args.pilot:
        audit('holdout',('combiner',),SEEDS,FINAL,args.replay)
        if args.gain:
            audit('gain',('gain',),range(35000,35128),FINAL,args.replay)
