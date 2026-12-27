"""Second cohort of phase-alignment problems. See docs/phase_holdout_ru.md."""
from ordered_search import s,r,inputs,path
from concurrent.futures import ProcessPoolExecutor
import argparse

ARMS=('tt','tt@0','gp','gp-ei','periodic-gp','periodic-gp-ei','sptt','tucker','additive','trees','tt-nosm')
SEEDS=range(32000,32128)
ROTOR_CONTROLS=('periodic-gp','periodic-gp-ei','periodic-additive')


def run(job):
    task,i,m=job
    target=path(task,i,m)
    if target.exists():
        return
    rec=s.simulate(task,i,m.removeprefix('periodic-'),inputs=inputs,model_seed=i,
                   periodic=m.startswith('periodic-'))
    rec['method']=m
    r.write(target,rec)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=10)
    p.add_argument('--rotors',action='store_true',help='Post hoc circular controls on the original 24 sets')
    args=p.parse_args()
    from ordered_search import SEEDS as first
    task,seeds,arms=('rotors',first,ROTOR_CONTROLS) if args.rotors else ('phase',SEEDS,ARMS)
    jobs=[(task,i,m) for i in seeds for m in arms if not path(task,i,m).exists()]
    print('Pending',len(jobs),flush=True)
    with ProcessPoolExecutor(args.workers,initializer=r.setup) as pool:
        list(pool.map(run,jobs))
    print('Done',flush=True)
