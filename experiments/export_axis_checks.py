"""Validate raw histories and extend the axis summary with three paired tables."""
import json
import run_axis_study as a
import numpy as np
import pandas as pd

p=a.OUT

import axis_training_length as t
import extend_axis_study as l
out=p/'report'
out.mkdir(exist_ok=True,parents=True)
read=lambda f: json.loads(f.read_bytes())
def diff(x,y):return int(sum(x<y)),int(sum(x==y)),int(sum(x>y))
bo=[]
for task in a.BO:
 data=[]
 for i in range(7300,7316):
  r={m:read(a.path_for('bo',task,i,m)) for m in a.methods('bo',task)}
  y=a.dataset(task,i,True)[3]
  for m in r:
   z=r[m]
   loss=(y.max()-np.maximum.accumulate(y[z['history']]))/np.ptp(y)
   np.testing.assert_allclose(loss,z['regret'],atol=1e-10)
  data.append({m:v['regret'][-1] for m,v in r.items()})
 df=pd.DataFrame(data)
 for m in ['tucker','axis','tt']:
  for b in ['gp','gp-ei','trees']+([m+'-greedy'] if m!='tt' else []):
   bo.append((task,m,b,df[m].median(),df[b].median(),*diff(df[m],df[b]),sum(df[m]==0),sum(df[b]==0)))
bo=pd.DataFrame(bo,columns='task method control median other wins ties losses hits control_hits'.split())
bo.to_csv(out/'search_pairs.csv',index=False)
data=[]
for name,seed,m in t.jobs():
 r=read(t.path(name,seed,m))
 b=read(a.path_for("bits" if m.startswith("qtt") else "models",name,seed,m))
 assert b['mask']==r['mask'] and tuple(v['steps'] for v in r['curve'])==t.STEPS
 assert np.isclose(r['curve'][0]['test'],b['checkpoints']['1024']['error'],rtol=1e-8)
 for v in r['curve']:
  data.append(dict(task=name,method=m,seed=seed,stable=r['stable'],**v))
df=pd.DataFrame(data)
assert np.isfinite(df[['train','test']]).all().all()
long=df.groupby(['task','method','steps'])[['train','test','cpu']].median()
long['pairs']=df.groupby(['task','method','steps']).size()
long['stable_count']=df.groupby(['task','method','steps']).stable.sum()
long.to_csv(out/'training_length.csv')
large=[]
for task in a.FOUR+a.HIGH+a.REAL:
 for i in range(7300,7300+a.repeats(task,'models')):
  rows=[read(l.target_path(task,i,m)) for m in l.ARMS]
  assert len({r['extended'] for r in rows})==1 and all(r['mask']==read(a.path_for('models',task,i,'gp'))['mask'] for r in rows)
  assert all(np.isfinite(v['error']) for v in rows)
  large.append(dict(task=task,seed=i,**{v['method']:v['error'] for v in rows}))
df=pd.DataFrame(large)
assert len(df)==408
df.to_csv(out/'large_runs.csv',index=False)
