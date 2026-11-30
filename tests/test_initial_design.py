"""Checks that different optimizers really evaluate the same supplied points."""
import unittest

import numpy as np
from scipy.stats import qmc

from pttbo.bo import run_bo, validate_initial_design
from pttbo.bo_botorch import run_botorch
from pttbo.functions import get_problem


class InitialDesignTests(unittest.TestCase):
    def setUp(self):
        self.problem = get_problem('branin')
        self.design = qmc.Sobol(2, scramble=True, seed=42).random_base2(3)

    def test_same_points_and_observations_for_each_surrogate(self):
        results = [
            run_bo(self.problem, 'tt_eilf', 9, 8, 7, tr=True, initial_X=self.design),
            run_botorch(self.problem, 'bt_logei', 9, 8, 7, initial_X=self.design),
            run_botorch(self.problem, 'bt_turbo', 9, 8, 7, initial_X=self.design),
        ]
        for result in results:
            np.testing.assert_array_equal(result['X'][:8], self.design)
            np.testing.assert_allclose(result['y'][:8], self.problem(self.design))
            self.assertEqual(len(result['y']), 9)

    def test_validation_rejects_invalid_designs(self):
        for invalid in (np.zeros((7, 2)), np.full((8, 2), np.nan), np.full((8, 2), 1.1)):
            with self.subTest(shape=invalid.shape), self.assertRaises(ValueError):
                validate_initial_design(invalid, 8, 2, 9)
        with self.assertRaises(ValueError):
            run_bo(self.problem, 'random', 8, 8, 7, initial_X=self.design)

    def test_no_design_preserves_scipy_initialization(self):
        result = run_bo(self.problem, 'tt_eilf', 8, 8, 7)
        expected = qmc.Sobol(2, scramble=True, seed=7).random(8)
        np.testing.assert_array_equal(result['X'], expected)


if __name__ == '__main__':
    unittest.main()
