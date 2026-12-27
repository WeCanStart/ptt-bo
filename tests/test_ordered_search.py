import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
import ordered_search as o
import phase_holdout as ph


class Ordered(unittest.TestCase):
    def test_domains(self):
        for task in o.TASKS+o.EXTRA:
            x,y,shape,axes,key=o.inputs(task,31000)
            self.assertEqual(len(np.unique(x,axis=0)),4096)
            self.assertTrue(((x>=0)&(x<shape)).all())
            self.assertEqual(len(shape),len(axes))
            np.testing.assert_array_equal(y,o.objective(task,x/(shape[0]-1),31000))
            self.assertNotEqual(key,o.inputs(task,31001)[-1])
        self.assertFalse(set(o.SEEDS).intersection(ph.SEEDS))

    def test_arm(self):
        self.assertAlmostEqual(o.endpoint(np.zeros(4),np.ones(4)),4)
        self.assertAlmostEqual(abs(o.endpoint(np.full(4,np.pi/2),np.ones(4))),0)
        self.assertLessEqual(o.inputs('arm',31000)[1].max(),0)

    def test_phase_periodic(self):
        x,y,*_=o.inputs('phase',32000)
        u=x/7.
        u[:,0]+=8/7
        np.testing.assert_allclose(y,o.objective('phase',u,32000),atol=1e-12)
        self.assertTrue(((y>=0)&(y<=25)).all())
        self.assertEqual(np.count_nonzero(y==y.max()),1)

    def test_rotor_coupling(self):
        y=o.objective('rotors',np.zeros((1,24)),31000)
        z=np.zeros((1,24))
        z[0,2]=16/15
        np.testing.assert_allclose(o.objective('rotors',z,31000),y)
        # Discrete mixed difference is zero for non-neighbours, nonzero for neighbours.
        for j in (3,5):
            u=np.zeros((4,24))
            u[[1,3],2]=.25
            u[[2,3],j]=.25
            a,b,c,d=o.objective('rotors',u,31000)
            self.assertEqual(bool(abs(d-b-c+a)>1e-8),j==3)

    def test_same_start_and_seed(self):
        o.r.setup()
        one=o.s.simulate('phase',32000,'tt',inputs=o.inputs,model_seed=32000)
        two=o.s.simulate('phase',32000,'gp',inputs=o.inputs,model_seed=32000,periodic=True)
        self.assertEqual(one['mask'],two['mask'])
        self.assertEqual(one['regret'][:32],two['regret'][:32])
        for r in one,two:
            self.assertEqual(len(set(r['history'])),128)
            self.assertTrue((np.diff(r['regret'])<=0).all())
