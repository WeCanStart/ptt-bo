import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from axis_cases import ONE, FOUR, HIGH, dataset, surface
import run_axis_study as study
try:
    import torch
except ImportError:
    torch=None


class Designs(unittest.TestCase):
    def test_schedule(self):
        import axis_training_length as long
        self.assertEqual(len(list(study.jobs())),2224)
        self.assertEqual(sum(study.repeats(s,'models') for s in FOUR+HIGH+study.REAL),408)
        jobs=list(long.jobs())
        self.assertEqual(len(jobs),1152)
        self.assertEqual(len(jobs),len(set(jobs)))
        self.assertFalse(any(m=='qtt-level' and name in ONE for name,_,m in jobs))

    def test_large_extension(self):
        from extend_axis_study import extended
        for name in ('jump4','mixed64'):
            shape,axes,x,raw,_,_,key=dataset(name,7203)
            sh,ax,xx,yy,test,target,mu,scale,k,_=extended(name,7203)
            self.assertEqual((shape,axes,key),(sh,ax,k))
            self.assertEqual(len(xx),16384)
            np.testing.assert_array_equal(xx[:4096],x[:4096])
            np.testing.assert_allclose(yy*scale+mu,surface(name,7203,xx)[0],atol=1e-12)
            np.testing.assert_array_equal(test,x[4352:])
            np.testing.assert_array_equal(target,raw[4352:])

    def test_paired_statistics(self):
        from summarize_axis_study import primary
        vals,risks={},{}
        for seed in range(7300,7324):
            for name,m,e in [('jump4','tucker',.1),('jump4','gp',.2),
                             ('tilt45','tucker',.3),('tilt45','gp',.2),
                             ('mixed4','axis',.1),('mixed4','shared',.2)]:
                vals[name,seed,1024,m]={'error':e}
            risks['jump4',seed,1024]={'learned':dict(score=.4,coverage=.8,retained_rmse=.2),
                'constant':dict(score=.5,coverage=.9),'random':dict(retained_rmse=.2)}
        rows={r['contrast']:r for r in primary(vals,risks)}
        self.assertAlmostEqual(rows['geometry']['median_difference'],.2)
        self.assertTrue(rows['axis_selection']['supported'])
        self.assertFalse(rows['interval_score']['supported'])
        self.assertEqual(rows['error_triage']['holm'],1.)

    def test_matched_geometries(self):
        for names in [ONE, FOUR, HIGH[:3], HIGH[3:6], HIGH[6:]]:
            ref=dataset(names[0],7202)[2]
            self.assertEqual(len(np.unique(ref,axis=0)),len(ref))
            for name in names[1:]:
                np.testing.assert_array_equal(dataset(name,7202)[2],ref)
        grid=np.indices((64,64)).reshape(2,-1).T
        x=np.column_stack([grid,grid])
        for name in ('jump4','tilt15','tilt30','tilt45'):
            self.assertEqual((surface(name,7331,x)[1]>=0).sum(),2048)

    def test_independent_menu(self):
        x=dataset('smooth1',7300,True)[2]
        self.assertEqual(len(np.unique(x,axis=0)),4096)
        self.assertFalse(np.array_equal(x,dataset('smooth1',7300)[2][:4096]))

    def test_calibration(self):
        x=study.interval_score(np.arange(16.),np.array([12.,16.]),np.ones(16),np.ones(2))
        self.assertEqual(x,dict(score=40.,coverage=.5,width=30.))

    def test_regional_calibration(self):
        from summarize_axis_study import regional_intervals
        z=np.r_[np.arange(16.),12.,16.]
        mu=np.zeros_like(z)
        loc=regional_intervals(mu,z,16,np.ones_like(z),np.array([.03,-.08]))
        self.assertEqual((loc['near_coverage'],loc['far_coverage']),(1.,0.))
        self.assertAlmostEqual(loc['near_width'],loc['far_width'])
        self.assertAlmostEqual(loc['near_width'],15.)


@unittest.skipIf(torch is None,'needs torch')
class Inference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        study.setup()

    def test_streaming_qr(self):
        from types import MethodType
        from repair_axis_sptt import stable_fit
        shape,axes,x,y,*_=dataset('jump4',7201)
        a,b=[study.prepare_model('sptt',3,shape,axes,7201) for _ in range(2)]
        for model in (a,b):
            model.config=study.replace(model.config,steps=4,update_steps=3)
        b._fit=MethodType(stable_fit,b)
        for n in (32,64):
            for model in (a,b):
                model.fit(x[:n],y[:n])
            np.testing.assert_allclose(a.predict(x[-50:]),b.predict(x[-50:]),
                                       rtol=1e-6,atol=1e-8)
            self.assertAlmostEqual(a.rate,b.rate,places=7)

    def test_streaming_qr_large_dimension(self):
        from types import MethodType
        from repair_axis_sptt import stable_fit
        shape,axes,x,y,*_=dataset('jump64',7300,True)
        model=study.prepare_model('sptt',3,shape,axes,7300)
        model.config=study.replace(model.config,steps=30,update_steps=12)
        model._fit=MethodType(stable_fit,model)
        model.fit(x[:32],(y[:32]-y[:32].mean())/y[:32].std())
        mu,var=model.predict(x[32:96])
        self.assertTrue(np.all(np.isfinite(mu+var)) and np.all(var>=0))

    def test_different_axes(self):
        from pttbo.axis_tt import choose_bases
        rng=np.random.default_rng(42)
        x=rng.integers(64,size=(4096,3))
        y=np.sin(4*np.pi*x[:,0]/64)+(x[:,1]>18)+3*(x[:,2]/63-.5)**2
        per,common,cuts,costs=choose_bases((64,)*3,range(3),x,y,41)
        self.assertEqual(per[:2],['fourier','step'])
        self.assertEqual(cuts[1],19)
        self.assertEqual(len(set(common)),1)
        self.assertTrue(np.all(np.isfinite(costs)))

    def test_continuation(self):
        import axis_training_length as long
        shape,axes,x,y,*_=dataset('mixed4',7201)
        x,y=x[:600],y[:600]
        sel=study.choose_bases(shape,axes,x,y,7201)
        for kind in long.MODELS:
            with self.subTest(kind=kind):
                original=study.make_tt(kind,shape,axes,7201,sel,5)
                mean=study.make_tt(kind+'-mean',shape,axes,7201,sel,5)
                original.fit(x,y,steps=6)
                mean.fit(x,y,steps=3)
                mean.fit(x,y,steps=3)
                np.testing.assert_allclose(original.predict(x)[0],mean.predict(x)[0],
                                           atol=1e-12,rtol=1e-12)

    def test_decoupling(self):
        shape,axes,x,y,*_=dataset('jump4',7301)
        sel=study.choose_bases(shape,axes,x[:128],y[:128],83)
        preds=[]
        for kind in ('tucker','tucker-mean','tucker-joint'):
            net=study.make_tt(kind,shape,axes,83,sel,3)
            net.fit(x[:128],y[:128],steps=12)
            preds.append(net.predict(x[-100:])[0])
        np.testing.assert_allclose(preds[0],preds[1],atol=1e-12)
        self.assertGreater(np.linalg.norm(preds[0]-preds[2]),1e-6)

    def test_stump_gp(self):
        shape,axes,x,y,*_=dataset('jump4',7301)
        for split in (True,False):
            model=study.LocalGP(shape,axes,split)
            model.fit(x[:128],y[:128])
            m,v=model.predict(x[-80:])
            self.assertTrue(np.all(np.isfinite(m+v)) and np.all(v>=0))

    def test_basis_and_stationarity(self):
        from pttbo.axis_tt import basis
        for kind in ('legendre','fourier','step','spline'):
            np.testing.assert_allclose(basis(kind,64).sum(1),1.,atol=1e-12)
        net=study.make_tt('tt',(8,),(0,),42,(['free'],['free'],{},None),3)
        idx=np.arange(8).reshape(-1,1)
        with torch.no_grad():
            s=net.model.scales[0]
            s.copy_((net.prior_scales[0]**(-2)+1/net.noise_variance)**(-.5))
        self.assertLess(study.stationary_check(net,idx)[1],1e-12)
