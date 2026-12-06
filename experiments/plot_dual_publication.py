"""Generate the paired timing and sample-size figure from stored measurements."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bbob-csv',type=Path,required=True)
    p.add_argument('--scaling',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    with a.bbob_csv.open(encoding='utf-8',newline='') as f: pairs=list(csv.DictReader(f))
    if len(pairs)!=64: raise ValueError('Expected 64 pairs')
    fig,(ax,bx)=plt.subplots(1,2,figsize=(8.4,3.0),gridspec_kw={'width_ratios':[1.15,1.]})
    ids=sorted({int(r['fid']) for r in pairs})
    offsets=(-.12,-.04,.04,.12)
    for i,fid in enumerate(ids):
        for d,color in ((10,'#2860b0'),(20,'#d37a18')):
            subset=sorted([r for r in pairs if int(r['fid'])==fid and int(r['dimension'])==d],
                          key=lambda r:(int(r['instance']),int(r['seed'])))
            if len(subset)!=4: raise ValueError('Unexpected BBOB design')
            ax.scatter([i+x for x in offsets],[float(r['ratio']) for r in subset],
                       s=17,color=color,alpha=.65,zorder=2,
                       label=(f'd={d}, rank={4 if d==10 else 2}' if i==0 else None))
        v=[float(r['ratio']) for r in pairs if int(r['fid'])==fid]
        ax.scatter([i],[math.exp(statistics.mean(map(math.log,v)))],marker='D',s=24,
                   color='#222222',zorder=3,label='Function geometric mean' if i==0 else None)
    ax.axhline(1.,color='#666666',linewidth=.8,linestyle='--')
    ax.set_xticks(range(len(ids)),[f'f{i}' for i in ids]); ax.set_ylim(.76,1.03)
    ax.set_ylabel('BO step time: dual / primal'); ax.set_xlabel('BBOB function')
    ax.set_title('(a) 64 paired full-BO runs',fontsize=10)
    ax.grid(axis='y',alpha=.2)
    ax.text(.02,.98,'● d=10, rank=4',transform=ax.transAxes,va='top',fontsize=7,color='#2860b0')
    ax.text(.32,.98,'● d=20, rank=2',transform=ax.transAxes,va='top',fontsize=7,color='#d37a18')
    ax.text(.63,.98,'◆ function mean',transform=ax.transAxes,va='top',fontsize=7,color='#222222')
    sizes=(20,150,800,1600)
    for solver,color in (('primal','#2860b0'),('dual','#d37a18')):
        raw=[]
        for n in sizes:
            records=[json.loads((a.scaling/f'd10_n{n}_s{s}_{solver}.json').read_text(encoding='utf-8'))
                     for s in (310,311,312)]
            if any(r['status']!='ok' for r in records): raise ValueError('Failed scaling run')
            raw.append([r['predict2000_seconds'] for r in records])
        med=np.array([statistics.median(v) for v in raw])
        lo=np.array([min(v) for v in raw]); hi=np.array([max(v) for v in raw])
        bx.errorbar(sizes,med,yerr=[med-lo,hi-med],marker='o',capsize=3,
                    color=color,linewidth=1.3,label=solver.capitalize())
    bx.set_xscale('log'); bx.set_xticks(sizes,[str(n) for n in sizes]); bx.set_ylim(bottom=0)
    bx.set_xlabel('Training observations n'); bx.set_ylabel('Prediction time for 2000 points (s)')
    bx.set_title('(b) d=10, rank=4, P=1496',fontsize=10)
    bx.grid(axis='y',alpha=.2); bx.legend(fontsize=8,frameon=False,loc='upper left')
    fig.tight_layout(pad=1.0)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(a.output,dpi=220,bbox_inches='tight'); plt.close(fig)


if __name__=='__main__':
    main()
