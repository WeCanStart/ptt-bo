import unittest
from unittest.mock import patch

import numpy as np

from pttbo.infer import PTTRegressor
from pttbo.tt import FourierBasis


class LaFullTriangularTest(unittest.TestCase):
    def test_predictions_and_samples_match_general_solve(self):
        rng = np.random.default_rng(24)
        x = rng.random((16, 3))
        model = PTTRegressor([FourierBasis(nf=2) for _ in range(3)], rank=2,
                             method='lafull', beta=100., maxiter=20, seed=11)
        model.fit(x, np.sin(x).sum(axis=1))
        query = rng.random((530, 3))  # exercises both prediction chunks
        actual = model.predict(query)
        sampled = model.sample_cores(np.random.default_rng(15))

        def general_solve(a, b, lower, trans='N'):
            self.assertTrue(lower)
            return np.linalg.solve(a.T if trans == 'T' else a, b)

        with patch('pttbo.infer.solve_triangular', side_effect=general_solve):
            expected = model.predict(query)
            expected_sample = model.sample_cores(np.random.default_rng(15))
        for got, want in zip(actual, expected):
            np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-12)
        for got, want in zip(sampled, expected_sample):
            np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
