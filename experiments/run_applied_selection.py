"""Three fixed 16^6 black-box tasks, with disjoint optimization and evaluation conditions."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, features, __version__ as pillow_version
from sklearn.datasets import load_sample_image

from run_real_selection import METHODS, SHAPE, SOURCE, coordinate
from run_common_search import START, BUDGET, search_trajectory
from run_common_completion import seal
from check_real_selection import snapshot

OUT = Path(__file__).resolve().parents[1] / 'results/applied_selection'
SEEDS = range(2200, 2220)
TASKS = ('har', 'jpeg', 'grid33')
CACHE = SOURCE/'tmp'/'har_features_128.npz'
INPUTS = {'uci_har.zip':'c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031',
          'case33bw.m':'b40831eeb444669ae876e2996f0dda9f05cd83e81b314b8dfca51e4890cca95d'}
BUSES = [6, 12, 18, 22, 25, 30]


def prepare_har():
    arrays = {}
    with ZipFile(SOURCE/'tmp/uci_har.zip') as archive, ZipFile(BytesIO(archive.read('UCI HAR Dataset.zip'))) as inner:
        for part in ('train','test'):
            def read(stem):
                with inner.open(f'UCI HAR Dataset/{part}/{stem}_{part}.txt') as f:
                    return np.loadtxt(f)
            blocks = []
            for sensor in ('total_acc','body_gyro'):
                for axis in 'xyz':
                    data = read(f'Inertial Signals/{sensor}_{axis}')
                    # First 64 bins including DC, 4 adjacent bins per candidate feature.
                    fft = np.fft.rfft(data,axis=1)[:,:64]/128
                    power = (np.abs(fft)**2).reshape(-1,16,4).sum(axis=-1)
                    blocks.append(np.log(power+1e-12))
            arrays[part] = np.hstack(blocks)
            arrays[part+'_y'] = read('y').astype(int)-1
            arrays[part+'_subject'] = read('subject').astype(int)
    np.savez(CACHE, **arrays)


def lda(train, labels, evaluate, target):
    means = np.stack([train[labels==i].mean(0) for i in range(6)])
    centered = train-means[labels]
    cov = centered.T@centered/(len(train)-6) + .1*np.diag(train.var(axis=0))
    log_prior = np.log(np.bincount(labels)/len(labels))
    rows = np.arange(len(target))

    def loss(point):
        pick = np.arange(6)*16+point
        mu = means[:,pick]
        w = np.linalg.solve(cov[np.ix_(pick,pick)], mu.T)
        logits = np.ascontiguousarray(evaluate[:,pick])@w + (log_prior-.5*(mu*w.T).sum(1))
        logits -= logits.max(axis=1,keepdims=True)
        return float(np.mean(np.log(np.exp(logits).sum(axis=1))-logits[rows,target]))
    return loss


def har():
    with np.load(CACHE) as data:
        x,y,s = (data[key] for key in ('train','train_y','train_subject'))
        assert x.shape==(7352,96) and data['test'].shape==(2947,96)
        assert not np.intersect1d(s,data['test_subject']).size
        val = np.isin(s,np.unique(s)[-5:])
        return (lda(x[~val], y[~val], x[val], y[val]), lda(x,y,data['test'],data['test_y']),
                dict(train=np.unique(s[~val]).tolist(), validation=np.unique(s[val]).tolist(),
                     test=np.unique(data['test_subject']).tolist()))


def jpeg_score(image):
    src = Image.fromarray(load_sample_image(image)).convert('L')
    pixels = np.array(src,dtype=np.float64)
    default = BytesIO()
    src.save(default,format='JPEG',quality=50)
    base = np.array(Image.open(default).quantization[0])
    band = np.digitize(np.indices((8,8)).sum(0).ravel(),[2,4,6,8,11])
    steps = np.geomspace(.25,4,16)

    def evaluate(point, details=False):
        table = np.clip(np.rint(base*steps[point[band]]),1,255).astype(int).tolist()
        encoded = BytesIO()
        src.save(encoded,format='JPEG',qtables=[table])
        bpp = 8*encoded.tell()/pixels.size
        decoded = Image.open(encoded)
        assert decoded.quantization[0] == table
        mse = float(np.mean((pixels-np.asarray(decoded))**2))
        return (bpp,mse) if details else bpp+.01*mse
    return evaluate


def network():
    # Balanced radial load flow in per unit, with constant reactive power injections.
    text = (SOURCE/'tmp/case33bw.m').read_text(encoding='ascii')
    def matrix(name):
        lines = text.split('mpc.'+name+' = [',1)[1].split('];',1)[0].splitlines()[1:]
        return np.array([[float(x) for x in line.split(';')[0].split()] for line in lines if ';' in line])
    bus, branches = matrix('bus'), matrix('branch')
    branches = branches[branches[:,10]==1]
    assert len(bus)==33 and len(branches)==32
    tree = np.zeros((33,32))
    for k,(u,v) in enumerate(branches[:,:2].astype(int)):
        assert u==1 or tree[u-1].any()
        tree[v-1]=tree[u-1]
        tree[v-1,k]=1
    tree = tree[1:]
    z = (branches[:,2]+1j*branches[:,3]) * 10 / 12.66**2
    zbus = (tree*z)@tree.T
    demand = (bus[1:,2]+1j*bus[1:,3])/10000
    positions = np.array(BUSES)-2

    def simulate(point, levels, details=False):
        s = np.array(levels)[:,None]*demand
        s[:,positions] -= 1j*50*point/10000
        v = np.ones_like(s)
        for _ in range(50):
            current = (s/v).conj()
            new = 1-current@zbus
            if np.max(np.abs(new-v)) < 1e-11:
                break
            v = new
        else:
            raise ValueError('Load flow did not converge')
        losses = (np.abs(current@tree)**2) @ z.real * 10000
        np.testing.assert_allclose((current.sum(1).real-s.sum(1).real)*10000,losses,atol=1e-6)
        return (losses,np.abs(new)) if details else float(losses.mean())
    return simulate


@lru_cache(maxsize=3)
def task(name):
    if name=='har':
        valid, test, split = har()
    elif name=='jpeg':
        split = dict(validation='china.jpg',test='flower.jpg')
        valid, test = map(jpeg_score,split.values())
    elif name=='grid33':
        split = dict(validation=[.6,.8,1.],test=[.7,.9,1.05],buses=BUSES)
        sim = network()
        def valid(p):
            return sim(p,split['validation'])
        def test(p):
            return sim(p,split['test'])
    else:
        raise ValueError(name)
    def objective(indices):
        return np.array([valid(np.array(np.unravel_index(i,SHAPE))) for i in indices])
    def heldout(i):
        return test(np.array(np.unravel_index(i,SHAPE)))
    return SHAPE,tuple(range(6)),objective,heldout,None,split


def factory(name,seed,root):
    return task(name)


def run(job):
    name,seed,method = job
    if method=='snapshot':
        return snapshot((name,seed),task_fn=task,out=OUT)
    p = OUT/'runs'/f'{name}_{seed}_{method}.json'
    if p.exists() and json.loads(p.read_bytes())['status']=='ok':
        return
    if method=='coordinate':
        coordinate(p,name,seed,task_fn=task)
    elif search_trajectory(p,name,seed,method,METHODS[method],None,case_factory=factory)!='ok':
        raise ValueError((job,json.loads(p.read_bytes()).get('message','timeout')))


def prepare():
    for filename,digest in INPUTS.items():
        assert hashlib.sha256((SOURCE/'tmp'/filename).read_bytes()).hexdigest()==digest
    prepare_har()
    split = {}
    for name in TASKS:
        _,_,score,_,_,split[name] = task(name)
        assert np.isfinite(score([0,16**6-1])).all()
    loss,v = network()(np.zeros(6),[1.],True)
    print('Base case kW, Vmin',loss,v.min(),flush=True)
    np.testing.assert_allclose([loss[0],v.min()],[202.68,.9131],atol=.01,rtol=0.)
    seal(OUT/'protocol.json',dict(tasks=TASKS,seeds=list(SEEDS),methods=METHODS,budget=BUDGET,start=START,
        shape=SHAPE,split=split,inputs=INPUTS,pillow=pillow_version,libjpeg=features.version('jpg'),
        jpeg_hashes={image: hashlib.sha256(load_sample_image(image).tobytes()).hexdigest()
                     for image in ('china.jpg','flower.jpg')},
        har_features=hashlib.sha256(np.load(CACHE)['train'].tobytes()).hexdigest(),
        endpoint='heldout loss after 128',test='two-sided sign, Holm over all 18 comparisons',
        reference='no global optimum assumed, exact UCB over unseen points on snapshots'))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--prepare-only',action='store_true')
    args = parser.parse_args()
    prepare()
    if not args.prepare_only:
        jobs = [(name,seed,m) for seed in SEEDS for name in TASKS
                for m in ('bt-logei','tt-ucb','random-prefix-ucb','snapshot','tt-mean','pool-ucb','random','coordinate')]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run,job): job for job in jobs}
            for i,future in enumerate(as_completed(futures),1):
                future.result()
                if i%48==0:
                    print(i,'/',len(jobs),flush=True)
