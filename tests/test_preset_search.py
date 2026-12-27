import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
import preset_search as p
from audit_preset_search import compare,SEEDS

class PresetTests(unittest.TestCase):
    def test_ports(self):
        rng=np.random.default_rng(900)
        a,b,d=rng.normal(size=(3,120))
        plus=abs(a*np.exp(1j*d)+b)**2/2
        minus=abs(a*np.exp(1j*d)-b)**2/2
        np.testing.assert_allclose(plus+minus,a*a+b*b,atol=1e-14)
        np.testing.assert_allclose(p.combine(a,b,d),.45*plus-1.55*minus,atol=1e-14)
        self.assertGreater(p.combine(4,4,0),p.combine(1,1,0))
        self.assertLess(p.combine(4,1,0),p.combine(1,1,0))
        self.assertLess(p.combine(4,4,1.5),0)

    def test_inputs(self):
        self.assertFalse(set(SEEDS)&set(range(33000,33032)))
        self.assertFalse(set(SEEDS)&set(range(35000,35128)))
        for task in p.TASKS+('gain',):
            x,y,shape,axes,key=p.inputs(task,33003)
            self.assertEqual(len(np.unique(x,axis=0)),4096)
            self.assertEqual(axes,())
            np.testing.assert_array_equal(y[:32],p.objective(task,33003,x[:32]))
            self.assertNotEqual(p.inputs(task,33004)[-1],key)

    def test_not_separable(self):
        x,y,shape,*_=p.inputs('combiner',33003)
        z=np.empty(shape)
        z[tuple(x.T)]=y
        self.assertGreater(np.linalg.matrix_rank(z.reshape(16,-1)),1)
        self.assertGreater(np.unique(z.argmax(axis=-1)).size,1)

    def test_pairs(self):
        a=np.array([True,True,False,True])
        b=np.array([False,False,False,True])
        d=compare(a,b,'b')
        self.assertEqual((d['wins'],d['losses'],d['p']),(2,0,.5))
        self.assertEqual(compare(a,a,'a')['p'],1.)

    def test_zero_beta_control(self):
        p.r.setup()
        arms=['tt@0','tt-mean','frozen@0']
        trials=[p.bo.simulate('combiner',33003,m,inputs=p.inputs,model_seed=33003) for m in arms]
        for t in trials[1:]:
            self.assertEqual(trials[0]['history'],t['history'])
            self.assertEqual(trials[0]['mask'],t['mask'])

if __name__=='__main__':
    unittest.main()
