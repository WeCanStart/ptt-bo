"""Independent float64 enumeration of validation grids. Never read by the optimizers."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
REPORT = Path(__file__).resolve().parents[1]/'results/applied_selection'
D = 'cuda'
N = 16**6


def grid33():
    text = (ROOT/'tmp/case33bw.m').read_text(encoding='ascii')

    def numeric(key):
        rows = text.split('mpc.'+key+' = [',1)[1].split('];',1)[0].splitlines()[1:]
        return np.array([np.fromstring(line.split(';')[0],sep=' ') for line in rows if ';' in line])

    lines = numeric('branch')
    lines = lines[lines[:,10]==1]
    incidence = np.eye(33)[lines[:,1].astype(int)-1]-np.eye(33)[lines[:,0].astype(int)-1]
    admittance = 12.66**2/10/(lines[:,2]+1j*lines[:,3])
    y = (incidence[:,1:].T*admittance)@incidence[:,1:]
    z = torch.tensor(np.linalg.inv(y),device=D)
    bus = numeric('bus')[1:]
    loads = torch.tensor((bus[:,2]+1j*bus[:,3])/10000,device=D)
    pos = torch.tensor([4,10,16,20,23,28],device=D)

    def evaluate(points):
        power = loads[None,:].expand(len(points),-1)
        adjustment = torch.zeros_like(power)
        adjustment[:,pos] = points.to(torch.float64)*.005j
        results = 0.
        for ratio in (.6,.8,1.):
            s = ratio*power-adjustment
            v = torch.ones_like(s)
            for _ in range(16):
                current = (s/v).conj()
                v = 1-current@z
            results += ((s/v).real-s.real).sum(1)*(10000/3)
        return results
    return evaluate


def har():
    data = np.load(ROOT/'tmp/har_features_128.npz')
    validation = data['train_subject']>=26
    train, labels = data['train'][~validation],data['train_y'][~validation]
    mu = np.stack([train[labels==i].mean(0) for i in range(6)])
    centered = train-mu[labels]
    cov = centered.T@centered/(len(train)-6)+.1*np.diag(train.var(0))
    cov = torch.tensor(cov,device=D)
    means = torch.tensor(mu.T.copy(),device=D)
    val = torch.tensor(data['train'][validation].T.copy(),device=D)
    target = torch.tensor(data['train_y'][validation],device=D)
    prior = torch.tensor(np.log(np.bincount(labels)/len(labels)),device=D)
    offset = 16*torch.arange(6,device=D)

    def evaluate(points):
        cols = points+offset
        local = cov[cols[:,:,None],cols[:,None,:]]
        centers = means[cols]
        weights, _ = torch.linalg.solve_ex(local, centers)
        bias = prior-.5*(weights*centers).sum(1)
        logits = torch.bmm(weights.transpose(1,2), val[cols]).transpose(1,2)
        logits += bias[:,None,:]
        true = torch.gather(logits,2,target[None,:,None].expand(len(points),-1,1)).squeeze(2)
        return (torch.logsumexp(logits,dim=2)-true).mean(1)
    return evaluate


def search(name, batch, score):
    start = perf_counter()
    tasks = torch.arange(5,-1,-1,device=D)*4
    minima, winners = [], []
    for i in range(0,N,batch):
        ids = torch.arange(i,i+batch,device=D)
        points = (ids[:,None]>>tasks)&15
        values = score(points)
        value, j = torch.min(values,0)
        minima.append(value)
        winners.append(i+j)
        if i==0:
            print(name,'first block',float(value),'time',perf_counter()-start,flush=True)
        if (i+batch)%(N//4)==0:
            print(name,i+batch,'best',float(torch.stack(minima).min()),'time',perf_counter()-start,flush=True)
    low, location = torch.stack(minima).min(0)
    assert torch.isfinite(low)
    idx = int(torch.stack(winners)[location])
    report = dict(task=name,validation=float(low),index=idx,point=[int(v) for v in np.unravel_index(idx,(16,)*6)],
                  count=N,torch=str(torch.__version__),device=torch.cuda.get_device_name(),seconds=perf_counter()-start)
    (REPORT/f'{name}_reference.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(report,flush=True)


if __name__=='__main__':
    with torch.inference_mode():
        search('grid33',65536,grid33())
        search('har',4096,har())
