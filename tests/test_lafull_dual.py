import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from scipy.linalg import cho_solve

from pttbo.infer import PTTRegressor
from pttbo.tt import FourierBasis


class LaFullDualTest(unittest.TestCase):
    def test_dual_variance_avoids_catastrophic_cancellation(self):
        model = PTTRegressor([FourierBasis(nf=1)], method='lafull', beta=1.,
                             lafull_solver='dual')
        model.ptt = SimpleNamespace(means=None, mean=lambda Phis: np.zeros(3))
        model._jacobians = lambda cores, phis: ([np.eye(3)], None)
        model._dual_sqrt_d = np.ones(3)
        model._dual_A = np.eye(3) * 1e8
        model._dual_L = np.linalg.cholesky(np.eye(3) + model._dual_A @ model._dual_A.T)
        _, sd = model.predict_std(np.zeros((3, 1)))
        np.testing.assert_allclose(sd, np.full(3, 1e-8), rtol=1e-12, atol=0.)

    def test_dual_and_primal_predictions_with_duplicate_observations(self):
        rng = np.random.default_rng(42)
        x = rng.random((19, 3))
        x[-1] = x[0]
        y = np.sin(x).sum(axis=1)
        query = np.vstack((x, rng.random((520, 3))))
        for beta in (1., 100., 1000.):
            opts = dict(rank=2, method='lafull', beta=beta, maxiter=30, seed=3)
            primal = PTTRegressor([FourierBasis(nf=2) for _ in range(3)], **opts).fit(x, y)
            dual = PTTRegressor([FourierBasis(nf=2) for _ in range(3)],
                                lafull_solver='dual', **opts).fit(x, y)
            for got, expected in zip(dual.predict(query), primal.predict(query)):
                np.testing.assert_allclose(got, expected, rtol=3e-9, atol=1e-11)

    def test_dual_samples_have_correct_covariance(self):
        rng = np.random.default_rng(7)
        x = rng.random((10, 2))
        model = PTTRegressor([FourierBasis(nf=1) for _ in range(2)], rank=2,
                             method='lafull', beta=30., maxiter=15, seed=1,
                             lafull_solver='dual').fit(x, np.sum(x, axis=1))
        means = np.concatenate([w.ravel() for w in model.ptt.means])
        samples = np.array([np.concatenate([w.ravel() for w in model.sample_cores(rng)]) - means
                            for _ in range(6000)])
        a, d = model._dual_A, model._dual_sqrt_d
        cov = np.diag(d * d) - (d[:, None] * a.T) @ cho_solve((model._dual_L, True), a * d)
        relative_error = np.linalg.norm(np.cov(samples, rowvar=False) - cov) / np.linalg.norm(cov)
        self.assertLess(relative_error, 0.1)

    def test_primal_supports_nontriangular_factor_fallback(self):
        rng = np.random.default_rng(42)
        x = rng.random((12, 2))
        y = x.sum(axis=1)
        opts = dict(rank=2, method='lafull', beta=10., maxiter=20, seed=4)
        original = PTTRegressor([FourierBasis(nf=1) for _ in range(2)], **opts).fit(x, y)
        def rotated_factor(matrix):
            factor = np.linalg.cholesky(matrix + 1e-12 * np.trace(matrix) / len(matrix) * np.eye(len(matrix)))
            return factor[:, ::-1]  # same factor product, no longer triangular
        with patch('pttbo.infer._safe_chol', side_effect=rotated_factor):
            fallback = PTTRegressor([FourierBasis(nf=1) for _ in range(2)], **opts).fit(x, y)
        self.assertFalse(fallback._Lfull_triangular)
        for got, expected in zip(fallback.predict(x), original.predict(x)):
            np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
