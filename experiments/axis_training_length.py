"""Longer fits to check whether the main TT comparison was step-limited."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import time
import traceback
import run_axis_study as a
import numpy as np
from queue_structure_day import resource_sample
from axis_cases import ONE, FOUR

OUT = a.OUT / 'training_length'
STEPS = (80, 240, 480, 720, 960)
TASKS = ('jump1','smooth1','jump4','smooth4','tilt45','mixed4',
         'jump12','smooth12','jump32','smooth32','jump64','smooth64')
MODELS = ('tt','tucker','axis-learn','qtt','qtt-level')


def jobs():
    for i in range(24):
        for name in TASKS:
            if i>=a.repeats(name,'models'):
                continue
            for m in MODELS:
                if name in ONE and m=='qtt-level':
                    continue
                yield name,7300+i,m


def path(name,seed,m):
    return OUT/f'{name}_{seed}_{m}.json'


def run(name,seed,m,steps=STEPS):
    shape,axes,x,raw,_,_,key=a.dataset(name,seed)
    y=(raw-raw[:64].mean())/max(raw[:64].std(),1e-10)
    train=x[:1024]
    target=y[:1024]
    selection=a.choose_bases(shape,axes,train,target,seed)
    # The split model does not propagate any scale gradients to the mean.
    model=a.make_tt(m+'-mean',shape,axes,seed,selection,5 if len(shape)<=4 else 3)
    test=x[4352:]
    truth=y[4352:]
    norm=max(float(truth.std()),1e-12)
    start=time.process_time()
    series=[]
    prev=0
    for end in steps:
        model.fit(train,target,steps=end-prev)
        prev=end
        fit=model.predict(train)[0]
        pred=model.predict(test)[0]
        series.append(dict(steps=end,cpu=time.process_time()-start,
            train=float(np.sqrt(np.mean((fit-target)**2))/norm),
            test=float(np.sqrt(np.mean((pred-truth)**2))/norm)))
    # Report stability of the *training* curve. No early stopping on hidden data.
    last=[row['train'] for row in series[-3:]]
    stable=len(last)==3 and max(last)-min(last)<=max(1e-4,.01*np.mean(last))
    rec=dict(name=name,seed=seed,mask=key,method=m,mode='mean',
             budget=len(train),stable=bool(stable),curve=series)
    a.write_json(path(name,seed,m),rec)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--deadline',type=float,default=float('inf'))
    args=parser.parse_args()
    todo=[j for j in jobs() if not path(*j).exists()]
    print('Pending',len(todo),flush=True)
    total=len(todo)
    pending={}
    idle,all_time,_,_=resource_sample()
    with ProcessPoolExecutor(max_workers=args.workers,initializer=a.setup) as pool:
        while todo or pending:
            if time.time()>args.deadline:
                todo.clear()
            now,t,_,free=resource_sample()
            cpu=100*(1-(now-idle)/max(1,t-all_time))
            idle,all_time=now,t
            if (todo and len(pending)<args.workers and free>3.7
                    and (cpu<72 or not pending)):
                job=todo.pop(0)
                pending[pool.submit(run,*job)]=job
            if not pending:
                if todo:
                    time.sleep(8)
                continue
            done,_=wait(pending,timeout=2,return_when=FIRST_COMPLETED)
            for future in done:
                k=pending.pop(future)
                try:
                    future.result()
                except Exception:
                    print('Failed',k,flush=True)
                    traceback.print_exc()
            if done and (total-len(todo)-len(pending))%20==0:
                print(total-len(todo)-len(pending),'/',total,flush=True)
    absent=[j for j in jobs() if not path(*j).exists()]
    from run_completion_transfer import write_json
    write_json(a.OUT/'training_missing.json',absent)
    print('Missing',len(absent),flush=True)


if __name__=='__main__':
    main()
