"""Audit paired searches, archive selections, or replay without fitting."""
import argparse,json
import numpy as np
import pandas as pd
from scipy.stats import binomtest
import ordered_search as o
import ordered_uncertainty as u
import phase_holdout as ph
from analyze_synthetic_ucb import holm


def build(tasks,seeds,arms,prefix,replay=False):
    base=o.DEST
    base.mkdir(exist_ok=True,parents=True)
    pack=base/(prefix+'paths.npz')
    size=(len(tasks),len(seeds),len(arms))
    if replay:
        with np.load(pack,allow_pickle=False) as z:
            assert tuple(z['tasks'])==tasks and tuple(z['methods'])==arms
            np.testing.assert_array_equal(z['seeds'],list(seeds))
            history,seconds,keys=z['history'],z['cpu'],z['keys']
    else:
        history=np.zeros((*size,128),dtype=np.int16)
        seconds=np.zeros(size)
        keys=np.empty(size[:2],dtype='U64')
    rows,tests,curves=[],[],[]
    for k,t in enumerate(tasks):
        loss=np.zeros((*size[1:],128))
        for i,seed in enumerate(seeds):
            x,y,_,_,key=o.inputs(t,seed)
            assert len(np.unique(x,axis=0))==len(x)==4096 and np.ptp(y)>0
            if not replay:keys[k,i]=key
            assert keys[k,i]==key
            for j,m in enumerate(arms):
                if not replay:
                    rec=json.loads(o.path(t,seed,m).read_bytes())
                    assert (rec['task'],rec['seed'],rec['method'],rec['mask'])==(t,seed,m,key)
                    assert max(rec['history'])<4096 and min(rec['history'])>=0
                    history[k,i,j]=rec['history']
                    seconds[k,i,j]=rec['cpu']
                ids=history[k,i,j].astype(int)
                assert len(set(ids))==128 and ids.min()>=0 and ids.max()<len(y)
                np.testing.assert_array_equal(ids[:32],np.arange(32))
                loss[i,j]=(y.max()-np.maximum.accumulate(y[ids]))/np.ptp(y)
                if not replay:np.testing.assert_allclose(loss[i,j],rec['regret'],atol=1e-14)
        end=loss[:,:,-1]
        area=loss[:,:,35::4].mean(2)
        hit=end==0
        is_phase=prefix=='phase_'
        target='tt' if is_phase else 'tucker'
        a=arms.index(target)
        rng=np.random.default_rng([911,k,len(seeds)])
        boot=rng.integers(len(seeds),size=(20000,len(seeds)))
        for j,m in enumerate(arms):
            rows.append(dict(task=t,method=m,repeats=len(seeds),hits=hit[:,j].sum(),
                             regret=end[:,j].mean(),mean_curve=area[:,j].mean(),
                             cpu_median=np.median(seconds[k,:,j])))
            for n in range(32,129,4):
                z=loss[:,j,n-1]
                curves.append(dict(task=t,method=m,n=n,regret=z.mean(),hits=(z==0).sum()))
            if j==a or (not prefix and m not in ('gp','tucker@0')):continue
            delta=(hit[:,a].astype(int)-hit[:,j]) if is_phase else end[:,j]-end[:,a]
            w,l=int((delta>0).sum()),int((delta<0).sum())
            stat=dict(task=t,target=target,control=m,wins=w,losses=l,ties=len(seeds)-w-l,
                      p=binomtest(w,w+l).pvalue if w+l else 1.)
            for label,v in [('regret',end),('area',area),('success',hit.astype(float))]:
                diff=v[:,a]-v[:,j]
                stat[label+'_diff']=diff.mean()
                stat[label+'_lo'],stat[label+'_hi']=np.percentile(diff[boot].mean(1),[2.5,97.5])
            tests.append(stat)
    if not replay:
        np.savez_compressed(pack,history=history,cpu=seconds,keys=keys,tasks=tasks,
                            methods=arms,seeds=list(seeds))
    for row,p in zip(tests,holm([d['p'] for d in tests])):row['p_holm']=p
    for records,name in ((rows,'summary'),(tests,'tests'),(curves,'curves')):
        pd.DataFrame(records).to_csv(base/(prefix+name+'.csv'),index=False,float_format='%.11g')
    print(pd.DataFrame(rows).round(5).to_string(index=False))
    print(pd.DataFrame(tests)[['task','control','wins','losses','p_holm']].to_string(index=False))


def spread(replay):
    file=o.DEST/'spread_runs.csv'
    if replay:
        df=pd.read_csv(file,float_precision='round_trip')
    else:
        rows=[]
        for t in o.TASKS:
            for i in o.SEEDS:
                key=o.inputs(t,i)[-1]
                for m in u.MODELS:
                    records=json.loads(u.path(t,i,m).read_bytes())
                    assert all((d['task'],d['seed'],d['model'],d['mask'])==(t,i,m,key) for d in records)
                    rows.extend(records)
        df=pd.DataFrame(rows)
        df.to_csv(file,index=False)
    assert (df.groupby(['task','model','n']).size()==len(o.SEEDS)).all()
    assert len(df)==len(o.TASKS)*len(u.MODELS)*len(o.SEEDS)*2
    df.groupby(['task','model','n'])[['nrmse','rho','coverage','scale_ratio','risk_ratio']].median().to_csv(
        o.DEST/'spread.csv',float_format='%.9g')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--archive',action='store_true')
    parser.add_argument('--phase',action='store_true')
    parser.add_argument('--rotors',action='store_true')
    args=parser.parse_args()
    if args.rotors:
        build(('rotors',),o.SEEDS,('tucker',*ph.ROTOR_CONTROLS),'rotors_',args.archive)
    elif args.phase:
        build(('phase',),ph.SEEDS,ph.ARMS,'phase_',args.archive)
    else:
        build(o.TASKS+o.EXTRA,o.SEEDS,o.ARMS,'',args.archive)
        spread(args.archive)
