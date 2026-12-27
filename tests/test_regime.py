import sys
from pathlib import Path
import numpy as np
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from regime_gp import Additive
from regime_inputs import BASE,inputs
from run_regime import diagnostics,code
from queue_regime import sizes
from regime_search import ARMS
from unittest.mock import patch
from tempfile import TemporaryDirectory
import run_regime as r
import json


class RegimeTests(unittest.TestCase):
    def test_sptt_qr_prediction(self):
        from types import SimpleNamespace
        from repair_axis_sptt import stable_predict
        rng=np.random.default_rng(59)
        shapes=[(3,1,3),(3,3,2),(3,2,1)]
        model=SimpleNamespace(means=[rng.normal(size=s) for s in shapes],
                              variances=[rng.uniform(size=s) for s in shapes])
        points=np.indices((3,3,3)).reshape(3,-1).T
        mu,var=stable_predict(model,points)
        for i,row in enumerate(points):
            m=np.ones(1)
            second=np.ones((1,1))
            for j,k in enumerate(row):
                a=model.means[j][k]
                second=a.T@second@a+np.diag(np.diag(second)@model.variances[j][k])
                m=m@a
            np.testing.assert_allclose(mu[i],m[0],atol=1e-12)
            np.testing.assert_allclose(var[i],second[0,0]-m[0]**2,atol=1e-12)
        # An extremely small variance is lost by direct subtraction of raw moments.
        model=SimpleNamespace(means=[np.ones((1,1,1))]*128,
                              variances=[np.full((1,1,1),1e-25)]*128)
        mu,var=stable_predict(model,np.zeros((1,128),dtype=int))
        np.testing.assert_allclose(var,[128e-25],rtol=1e-12,atol=0)

    def test_als_contractions_and_descent(self):
        from regime_als import predict,fit
        rng=np.random.default_rng(59)
        x=np.indices((4,5,3)).reshape(3,-1).T
        cores=[rng.normal(size=s) for s in ((4,1,3),(5,3,3),(3,3,1))]
        expected=np.array([(cores[0][i]@cores[1][j]@cores[2][k]).item() for i,j,k in x])
        np.testing.assert_allclose(predict(cores,x),expected,atol=1e-12)
        y=np.sin(x[:,0])+x[:,2]*x[:,1]
        before=np.sqrt(np.mean((expected-y)**2))
        values=[loss for step,loss in fit(cores,x,y)]
        self.assertEqual(len(values),3)
        self.assertLess(values[-1],before*.01)
        np.testing.assert_allclose(values[-1],np.sqrt(np.mean((predict(cores,x)-y)**2)),atol=1e-12)
        self.assertTrue(np.all(np.diff(values)<=0))

    def test_additive_moments_and_gradients(self):
        rng=np.random.default_rng(42)
        model=Additive((5,3,4),[0,2])
        X=rng.integers([5,3,4],size=(40,3))
        y=rng.normal(size=len(X))
        z=X[-6:]
        for n in (7,30):
            x,v=X[:n],y[:n]
            p=model.init+.15
            obj=lambda th:model.objective(th,x,v,model.design(x))
            h=1e-4
            numeric=[(obj(p+w)[0]-obj(p-w)[0])/(2*h) for w in h*np.eye(len(p))]
            np.testing.assert_allclose(obj(p)[1],numeric,rtol=2e-5,atol=1e-5)
            mu,var=model.moments(x,v,z,p)
            np.testing.assert_allclose(mu,model.predict(x,v,z,p),atol=1e-9)
            assert np.all(var>=0)
            A=np.vstack([x,z])
            K=sum(t[A[:,j,None],A[:,j]] for j,t in enumerate(model.tables(p)[0]))
            h=K[:n,:n]+np.eye(n)*(np.exp(p[-1])+1e-8)
            expected=K[n:,n:]-K[n:,:n]@np.linalg.solve(h,K[:n,n:])
            np.testing.assert_allclose(var,np.diag(expected)*v.var(),atol=1e-9)


    def test_unbalanced_transitions(self):
        key=np.repeat(np.arange(14),[6,2]*7)
        threads=np.tile([0,3],len(key)//2)
        group=np.tile(np.repeat(np.arange(4),2),7)
        effect=(key//2)*(key%2)
        y=np.exp(np.where(threads==0,effect,0))
        data=dict(truth=y,segment=key,threads=threads,group=group)
        ck=diagnostics('vp9',data,y)
        np.testing.assert_allclose(ck['transitions'],np.ones(6))
        assert ck['error']==ck['speed_mae']==0
        assert diagnostics('vp9',data,np.zeros_like(y))['nonpositive']==len(y)


    def test_design(self):
        assert len(ARMS)==len(set(ARMS))
        assert set(r.TT)<=set(ARMS)
        assert sizes('hsqldb')==sizes('ff-banks')==(64,256,1024,4096,8192)
        assert sizes('metro')[-1]==16384

    def test_log_scale_and_resume(self):
        x=np.arange(128).reshape(-1,1)%4
        d=dict(x=x,y=np.exp(x[:,0]),z=x[:8],truth=np.exp(x[:8,0]),
               segment=np.zeros(8,int),shape=(4,),ordered=[0],cols=['revision'],
               train=np.arange(128),test=np.arange(128,136))
        with TemporaryDirectory() as tmp, patch.object(r,'OUT',Path(tmp)), \
                patch.object(r,'inputs',return_value=d), \
                patch.object(r.a,'choose_bases',return_value=None,create=True):
            r.run('opus',8500,['ridge'],(64,),log_time=True)
            path=r.path('opus',8500,'log-ridge')
            old=path.read_bytes()
            self.assertLess(json.loads(old)['checkpoints']['64']['error'],.15)
            r.run('opus',8500,['ridge'],(64,),log_time=True)
            self.assertEqual(old,path.read_bytes())
            self.assertFalse(r.path('opus',8500,'ridge').exists())

    @unittest.skipUnless((BASE/'lrzip.csv').exists(), 'needs software measurements')
    def test_supplementary_software(self):
        from regime_search import pool
        for task in ('lrzip','hsqldb'):
            d=inputs(task,8500)
            self.assertEqual(len(d['x']),sizes(task)[-1])
            self.assertFalse(set(map(tuple,d['x'][:,1:])) & set(map(tuple,d['z'][:,1:])))
            x,cost,shape,axes,key,rows=pool(task,8500)
            self.assertEqual(len(np.unique(x,axis=0)),4096)
            self.assertEqual(len(set(rows)),4096)
            self.assertTrue(np.all(cost>0))


    @unittest.skipIf(not (BASE/'VP9.csv').exists(),'needs real data')
    def test_identical_holdouts(self):
        a,b,c=[inputs(t,8500) for t in ('vp9','vp9-adjacent','vp9-pair')]
        assert code(a)==code(b)
        np.testing.assert_array_equal(a['test'],c['test'])
        no_thread=[j for j,k in enumerate(a['cols']) if k not in ('revision','threads')]
        assert not set(map(tuple,a['x'][:,no_thread])) & set(map(tuple,a['z'][:,no_thread]))
        assert not set(map(tuple,c['x'])) & set(map(tuple,c['z']))


    @unittest.skipIf(not (BASE/'metro.npz').exists(),'needs prepared time series')
    def test_time_masks(self):
        a,b=[inputs(t,8500) for t in ('metro','metro-no-comp')]
        assert code(a)==code(b)
        assert 'COMP' not in b['cols']
        d=inputs('metro-shift',8500)
        z=d['z'][d['segment']==2]
        assert len(z)==len(np.unique(z,axis=0))
        assert not set(map(tuple,z)) & set(map(tuple,d['x']))
        for t in ('metro','ff-banks','care-A-68','care-B-transfer','care-C-8'):
            d=inputs(t,8500)
            assert len(d['x'])==sizes(t)[-1]
            assert not np.intersect1d(d['train'],d['test']).size
            assert np.isfinite(d['rawx']).all() and np.isfinite(d['rawz']).all()
