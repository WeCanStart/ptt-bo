import unittest
import numpy as np
from pttbo.applied import UCIRegressionProblem


class FreshUCITests(unittest.TestCase):
    def test_grouped_splits_and_targets(self):
        for name in ('forest_fires', 'energy', 'power_plant'):
            for seed in (1000, 1007):
                p = UCIRegressionProblem(name, seed)
                self.assertFalse(set(p.groups[p.train]) & set(p.groups[p.val]))
                self.assertFalse(set(p.groups[p.trainval]) & set(p.groups[p.test]))
                self.assertTrue(np.isfinite(p.X).all())
                self.assertTrue(np.isfinite(p.y).all())
                self.assertGreater(np.var(p.y[p.train]), 0)
            self.assertTrue(np.isfinite(p(np.full((1, 6), .5))).all())
        self.assertEqual(UCIRegressionProblem('energy', 1000).split_info['n_groups'], 12)


if __name__ == '__main__':
    unittest.main()
