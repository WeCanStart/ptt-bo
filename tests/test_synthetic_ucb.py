import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
import synthetic_ucb as s
import analyze_synthetic_ucb as a
from confirm_synthetic_ucb import SETS,ARMS


class Cascades(unittest.TestCase):
    def test_fixed(self):
        from example_cascade import cascade
        x,y,shape,axes=s.function('fixed-3',1)
        np.testing.assert_array_equal(cascade(*x.T),y)
        self.assertEqual(cascade(0,0,15),9*1.35)
        with self.assertRaises(ValueError):cascade(0,-1,15)
        self.assertEqual(shape,(16,16,16))
        self.assertEqual(axes,())
        self.assertEqual(y.max(),9*1.35)
        self.assertEqual(y.argmax(),15)
        self.assertTrue(np.all(y[(x[:,0]==0)^(x[:,1]==0)]<0))
        np.testing.assert_array_equal(y,s.function('fixed-3',2)[1])
        self.assertNotEqual(s.data('fixed-3',1)[-1],s.data('fixed-3',2)[-1])

    def test_inversions(self):
        for seed in range(40):
            x,y,shape,_=s.function('invert-3',seed)
            grid=y.reshape(shape)
            self.assertEqual(np.linalg.matrix_rank(grid.reshape(16,-1)),1)
            self.assertEqual(np.linalg.matrix_rank(grid.reshape(-1,16)),1)
            i,j,k=x[y.argmax()]
            self.assertEqual((grid[i,:,k]<0).sum(),15)
            self.assertEqual((grid[:,j,k]<0).sum(),15)
            self.assertGreater(y.max(),1.35**3)
            np.testing.assert_array_equal(np.sort(y),np.sort(s.function('permute-3',seed)[1]))
            self.assertGreater(np.linalg.matrix_rank(s.function('perturb-3',seed)[1].reshape(16,-1)),1)

    def test_holdout(self):
        from replicate_synthetic_ucb import SEEDS
        seeds=[n for first,count in SETS.values() for n in range(first,first+count)]
        self.assertEqual(len(seeds),len(set(seeds)))
        self.assertFalse(set(seeds)&set(SEEDS))
        self.assertEqual(len(SEEDS),512)
        self.assertGreater(min(seeds),9031)
        self.assertEqual(len(set(ARMS)),18)
        np.testing.assert_allclose(a.holm([.05,.001,.04,.5]),[.12,.004,.12,.5])

    def test_zero_effect(self):
        loss=np.ones((4,len(ARMS),128))
        rows=a.paired('fixed-3',loss,np.zeros_like(loss,dtype=bool))
        for row in rows:
            self.assertEqual(row['p_exact'],1.)
            self.assertEqual(row['regret_delta'],0.)
            self.assertEqual(row['found_pair'],0)

    def test_training_is_separate_from_bonus(self):
        # A fixed starting variance changes only the acquisition term.
        s.r.setup()
        one=s.simulate('fixed-3',777,'tt@0')
        two=s.simulate('fixed-3',777,'frozen@0')
        self.assertEqual(one['history'],two['history'])
        self.assertEqual(one['mask'],two['mask'])
        self.assertEqual(len(set(one['history'])),128)

    def test_archive_replay(self):
        seed=999
        x,y,shape,_,_=s.data('fixed-3',seed)
        ids=np.arange(128,dtype=np.int16)
        z={'fixed-3':ids[None,None,:]}
        _,loss,pair=a.history('fixed-3',seed,'random',z,first=seed,arms=['random'])
        self.assertAlmostEqual(loss[-1],(y.max()-y[:128].max())/np.ptp(y))
        np.testing.assert_array_equal(pair,(x[:128,:2]==0).all(axis=1))
        ids[-1]=0
        with self.assertRaises(AssertionError):
            a.history('fixed-3',seed,'random',z,first=seed,arms=['random'])
