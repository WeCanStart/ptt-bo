"""Only fill incomplete SPTT trajectories once their main fitting stage is idle."""
import queue_regime as q
import regime_controls as c
import run_regime as r


def main():
    with q.lock('recover-sptt'):
        jobs=[(t,s,('sptt',),q.max_budget(t)) for t in c.TEMPORAL for s in r.SEEDS]
        pending=[j for j in jobs if q.missing(j)]
        print('Incomplete trajectories',pending,flush=True)
        q.run_stage(pending,3,False)
        missing=[j for j in pending if q.missing(j)]
        if missing:raise RuntimeError(missing)
        print('SPTT complete',flush=True)


if __name__=='__main__':main()
