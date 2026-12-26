"""Numerical checks for the memory-bounded GP and the continued sampling design."""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.optimize import check_grad

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
from scaling_gp import dense, fitc, kernel, objective, predict
from pttbo.gp import ARDGP


class ScalingChecks(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.x = rng.random((153, 5))
        self.y = rng.normal(size=len(self.x))
        self.test = rng.random((11, 5))
        self.p = np.log([1., 2., .7, .3, 1.8, 1.5, .03])

    def test_exact_objective_and_gradient(self):
        x, y = self.x, self.y
        z = (y-y.mean())/(y.std()+1e-12)
        expected = ARDGP()._obj(self.p, [(a[:, None]-a[None, :])**2 for a in x.T], z)
        got = objective(self.p, x, z, len(x))
        for a, b in zip(expected, got):
            np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-9)
        error = check_grad(lambda v: objective(v, x, z, 32)[0],
                           lambda v: objective(v, x, z, 32)[1], self.p)
        self.assertLess(error, .005)

    def test_blocked_conditioning_and_full_inducing(self):
        m = ARDGP()
        m.p = self.p.copy()
        m.fit(self.x, self.y, optimize=False)
        expected = m.predict(self.test)[0]
        for state in [dense(self.x, self.y, self.p), fitc(self.x, self.y, self.p, m=len(self.x))]:
            np.testing.assert_allclose(predict(state, self.test), expected, atol=1e-6)

    def test_fitc_against_explicit_covariance(self):
        lengths, signal, noise = np.exp(self.p[:-2]), np.exp(self.p[-2]), np.exp(self.p[-1])
        x, test = self.x/lengths, self.test/lengths
        u = x[:16]
        k = kernel(u, u, signal) + 1e-10*np.eye(len(u))
        proj = np.linalg.solve(k, kernel(u, x, signal))
        q = kernel(x, u, signal) @ proj
        np.fill_diagonal(q, signal+noise+1e-8)
        y = self.y
        pred = y.mean() + kernel(test, u, signal) @ proj @ np.linalg.solve(q, y-y.mean())
        np.testing.assert_allclose(predict(fitc(self.x, y, self.p, m=len(u)), self.test), pred,
                                   rtol=1e-7, atol=1e-8)

    def test_nested_sampling(self):
        try:
            from run_completion_scaling import extend
        except ModuleNotFoundError as e:
            if e.name == 'torch':
                self.skipTest('PyTorch not installed')
            raise
        rng = np.random.default_rng(11)
        idx = rng.choice(17408, 2024, replace=False)
        row = dict(history=idx[:1000].tolist(), test=idx[1000:].tolist(), seed=640, shape=[17408])
        result = extend(row)
        np.testing.assert_array_equal(result[:1000], idx[:1000])
        np.testing.assert_array_equal(result, extend(row))
        np.testing.assert_array_equal(np.sort(np.r_[result, row['test']]), np.arange(17408))


if __name__ == '__main__':
    unittest.main()
