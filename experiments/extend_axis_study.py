"""Large-N continuation. No overlap with test/calibration; no repeated GP tuning."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
from dataclasses import replace
import run_axis_study as a
import numpy as np
from axis_cases import ONE, REAL, FOUR, HIGH, dataset, surface
from structure_tasks import points

OUT = a.OUT/'large'
N = 16384
ARMS = ('tt','tucker','shared','axis','axis-learn','spline','fourier','legendre',
        'sptt','qtt','gp')


def extended(name,seed):
    shape,axes,x,raw,_,_,key=dataset(name,seed)
    assert name not in ONE
    count=N-4096
    if name in REAL:
        from run_completion_transfer import read_dataset, ROOT
        if name=='flower':
            from sklearn.datasets import load_sample_image
            data=load_sample_image('flower.jpg')
        else:
            data,_,_=read_dataset(name,ROOT.parent,seed)
        occupied=np.sort(np.ravel_multi_index(x.T,shape))-np.arange(len(x))
        ranks=np.random.default_rng([seed,12012]).choice(data.size-len(x),count,replace=False)
        idx=ranks+np.searchsorted(occupied,ranks,side='right')
        extra=np.column_stack(np.unravel_index(idx,shape))
        values=data.ravel()[idx]
    else:
        used={row.tobytes() for row in x}
        pool=points(shape,seed,count+len(x),12012)
        extra=np.array([v for v in pool if v.tobytes() not in used][:count])
        values=surface(name,seed,extra)[0]
    train=np.vstack([x[:4096],extra])
    assert len({v.tobytes() for v in np.vstack([train,x[4096:]])})==N+1280
    target=np.r_[raw[:4096],values]
    y0,ys=raw[:64].mean(),max(raw[:64].std(),1e-10)
    larger=hashlib.sha256(train.astype('<i8').tobytes()+target.astype('<f8').tobytes()).hexdigest()
    return shape,axes,train,(target-y0)/ys,x[4352:],raw[4352:],y0,ys,key,larger


def target_path(name,seed,method):
    return OUT/f'{name}_{seed}_{method}.json'


def run(name,seed,subset=ARMS,recover_sptt=False):
    from scaling_gp import dense,predict
    from run_completion_transfer import write_json
    from queue_structure_day import resource_sample
    shape,axes,x,y,test,truth,y0,ys,key,larger=extended(name,seed)
    rank=5 if len(shape)<=4 else 3
    sel=a.choose_bases(shape,axes,x,y,seed)
    for m in subset:
        path=target_path(name,seed,m)
        if path.exists():
            continue
        r=dict(name=name,seed=seed,method=m,mask=key,extended=larger,budget=N)
        start=time.process_time()
        if m=='gp':
            saved=json.loads(a.path_for('models',name,seed,'gp').read_bytes())
            assert saved['mask']==key
            p=np.array(saved['checkpoints']['1024']['fits'][0]['parameters'])
            while resource_sample()[3] < 2.85:
                time.sleep(20)
            state=dense(a.gp_features(x,shape,axes),y,p)
            mu=predict(state,a.gp_features(test,shape,axes))
            del state
        elif m=='sptt':
            model=a.prepare_model('sptt',rank,shape,axes,seed)
            if recover_sptt and len(shape)==64:
                from types import MethodType
                from repair_axis_sptt import stable_fit
                model._fit=MethodType(stable_fit,model)
                r['second_moments']='qr-recovery'
            model.config=replace(model.config,steps=30,update_steps=12)
            for b in (*a.SIZES,N):
                model.fit(x[:b],y[:b])
            mu=model.predict(test)[0]
            del model
        else:
            families=sel[int(m=='shared')]
            unique={families[j] for j in axes}
            if m in ('axis','shared','axis-learn') and len(unique)==1:
                fam=next(iter(unique))
                other=({'spline':'tucker','free':'tt'}.get(fam) if m=='axis-learn' else
                       {'free':'tt','step':'shared'}.get(fam,fam))
                if other and target_path(name,seed,other).exists():
                    v=json.loads(target_path(name,seed,other).read_bytes())
                    assert v['extended']==larger
                    write_json(path,dict(v,method=m,reused=other,cpu=0.))
                    continue
            model=a.make_tt(m,shape,axes,seed,sel,rank)
            model.fit(x,y)
            mu=model.predict(test)[0]
            r.update(families=model.families,parameters=model.count)
            del model
        error=mu*ys+y0-truth
        r.update(error=float(np.sqrt((error*error).mean())/max(1e-12,truth.std())),
                 relative=float(np.linalg.norm(error)/max(1e-12,np.linalg.norm(truth))),
                 cpu=time.process_time()-start)
        write_json(path,r)


def summarize():
    rows=[]
    for name in FOUR+HIGH+REAL:
        pairs=[]
        for seed in range(7300,7300+a.repeats(name,'models')):
            files=[target_path(name,seed,m) for m in ARMS]
            if not all(p.exists() for p in files):
                continue
            records=[json.loads(p.read_bytes()) for p in files]
            assert len({r['extended'] for r in records})==1
            pairs.append(records)
        if not pairs:
            continue
        for j,m in enumerate(ARMS):
            v=np.array([p[j]['error'] for p in pairs])
            rows.append(dict(task=name,method=m,budget=N,pairs=len(pairs),
                error=float(np.median(v)),q25=float(np.quantile(v,.25)),q75=float(np.quantile(v,.75)),
                relative=float(np.median([p[j]['relative'] for p in pairs])),
                wins_vs_gp=sum(int(p[j]['error']<p[-1]['error']) for p in pairs)))
    if rows:
        dest=a.OUT/'report'/'large.csv'
        dest.parent.mkdir(exist_ok=True,parents=True)
        with dest.open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


def run_queue(args):
    from queue_structure_day import resource_sample
    if args.after_pid:
        import ctypes
        print('Waiting for main queue',args.after_pid,flush=True)
        api=ctypes.windll.kernel32
        api.OpenProcess.restype=ctypes.c_void_p
        handle=ctypes.c_void_p(api.OpenProcess(0x00100000,False,args.after_pid))
        if handle:
            if api.WaitForSingleObject(handle,0xffffffff)!=0:
                raise OSError('Could not wait for the primary series')
            api.CloseHandle(handle)
    schedule=[(name,7300+i) for i in range(24) for name in FOUR+HIGH+REAL
              if i<a.repeats(name,'models')]
    todo=[k for k in schedule if any(not target_path(*k,m).exists() for m in ARMS)]
    print('Pending',len(todo),flush=True)
    total=len(todo)
    pending={}
    with ProcessPoolExecutor(max_workers=args.workers,initializer=a.setup) as pool:
        while todo or pending:
            if time.time()>args.deadline and todo:
                print('Time window ended, remaining',len(todo),flush=True)
                todo.clear()
            while todo and len(pending)<args.workers and resource_sample()[3]>3.6+2.6*len(pending):
                key=todo.pop(0)
                pending[pool.submit(run,*key,recover_sptt=args.recover_sptt)]=key
            if pending:
                done,_=wait(pending,return_when=FIRST_COMPLETED)
                for f in done:
                    k=pending.pop(f)
                    try:
                        f.result()
                        print(total-len(todo)-len(pending),'/',total,*k,flush=True)
                    except Exception:
                        traceback.print_exc()
                if (total-len(todo)-len(pending))%10==0:
                    summarize()
            elif todo:
                time.sleep(20)
    summarize()
    absent=[(name,seed,m) for name,seed in schedule for m in ARMS
            if not target_path(name,seed,m).exists()]
    (a.OUT/'large_missing.json').write_text(json.dumps(absent))
    print('Missing trajectories',len(absent),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--after-pid',type=int)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--deadline',type=float,default=float('inf'))
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--recover-sptt',action='store_true',
                        help='Use QR propagation for missing 64-dimensional SPTT runs')
    args=parser.parse_args()
    if args.pilot:
        a.setup()
        run('jump4',7200,('axis','sptt'))
    else:
        run_queue(args)
