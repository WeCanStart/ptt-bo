"""Regression checks for the uncertainty ablation and grouped data."""
import unittest
import numpy as np

from pttbo.applied import UCIRegressionProblem
from pttbo.bo import run_bo


class Quadratic:
    d = 2

    def __call__(self, x):
        return np.sum((np.asarray(x) - .3) ** 2, axis=1)


class AblationTests(unittest.TestCase):
    def test_default_matches_explicit_one(self):
        options = dict(prob=Quadratic(), method='tt_eilf', budget=5, n_init=4,
                       seed=4, rank=2, tr=True)
        original = run_bo(**options)
        explicit = run_bo(**options, tr_sd_scale=1.)
        np.testing.assert_array_equal(original['X'], explicit['X'])
        np.testing.assert_array_equal(original['y'], explicit['y'])

    def test_group_partitions_and_missing_values(self):
        for name in ('auto_mpg', 'real_estate', 'yacht'):
            p = UCIRegressionProblem(name, 700)
            self.assertFalse(set(p.groups[p.train]) & set(p.groups[p.val]))
            self.assertFalse(set(p.groups[p.trainval]) & set(p.groups[p.test]))
            self.assertTrue(np.isfinite(p(np.full((1, 6), .5))).all())
        self.assertEqual(UCIRegressionProblem('yacht', 700).split_info['n_groups'], 22)


if __name__ == '__main__':
    unittest.main()
