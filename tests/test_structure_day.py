"""Small numerical and split checks for the multiscale representation study."""
import unittest
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'experiments'))
from structure_tasks import Ridge, SHAPES, points, surface
from queue_structure_day import worker_limit
try:
    import torch
except ImportError:
    torch = None
if torch is not None:
    from pttbo.multiscale_tt import MultiTT, layout, encode
    from pttbo.tensor_completion import GradientTT


class StructureTasks(unittest.TestCase):
    def test_worker_limit(self):
        self.assertEqual(worker_limit(1, 13, 5, 7.3), 3)
        self.assertEqual(worker_limit(13, 13, 60, 6), 13)
        self.assertEqual(worker_limit(9, 13, 70, 5), 9)
        self.assertEqual(worker_limit(9, 13, 78, 5), 8)
        self.assertEqual(worker_limit(9, 13, 60, 2.5), 8)
        self.assertEqual(worker_limit(9, 13, 60, 1.5), 0)
        self.assertEqual(worker_limit(9, 13, 95, 4), 0)
        self.assertGreater(worker_limit(0, 13, 20, 6), 0)

    def test_paired_switch(self):
        x = points(SHAPES['mid'], 16, 2048, 201)
        self.assertEqual(len(np.unique(x, axis=0)), 2048)
        m = surface('mid', 16, x)
        s = surface('shift', 16, x)
        np.testing.assert_array_equal(m != s, (x[:, 0] >= 23) & (x[:, 0] < 32))
        self.assertFalse(np.array_equal(x, points(SHAPES['mid'], 16, 2048, 202)))

    def test_ridge_matches_direct_fit(self):
        problem = Ridge('diabetes', 41)
        x = points(problem.shape, 7, 260, 201)
        self.assertFalse(set(problem.rest) & set(problem.test))
        self.assertFalse(set(problem.train) & set(problem.val))
        y = problem.score(x)
        t = problem.train
        z = (problem.x-problem.x[t].mean(0))/problem.x[t].std(0)
        yc = problem.y-problem.y[t].mean()
        penalty = 10**(-4+5*x[-1]/7)
        beta = np.linalg.solve(z[t].T@z[t]+len(t)*np.diag(penalty), z[t].T@yc[t])
        self.assertAlmostEqual(y[-1], -np.mean((z[problem.val]@beta-yc[problem.val])**2))


@unittest.skipIf(torch is None, 'needs torch')
class MultiChecks(unittest.TestCase):
    def test_modes_unique_with_odd_grid(self):
        shape = (5, 9, 3)
        x = np.indices(shape).reshape(3, -1).T
        for kind in ('qtt', 'qtt-level', 'hybrid'):
            plan = layout(shape, (0, 1), kind)
            xx = encode(x, plan)
            self.assertEqual(len(np.unique(xx, axis=0)), len(x))
            self.assertTrue(np.all(xx < [p[2] for p in plan]))
            self.assertEqual(sum(p[0] == 2 for p in plan), 1)

    def test_direct_moments_and_gradients(self):
        m = MultiTT((5, 8, 4), (0, 1, 2), 8, 'tt', steps=4)
        legacy = GradientTT((5, 8, 4), (0, 1, 2), 8, m.config)
        x = points((5, 8, 4), 4, 40, 201)
        y = np.sin(x.sum(1))
        m.fit(x, y)
        legacy.fit(x, y)
        np.testing.assert_allclose(m.predict(x), legacy.predict(x), atol=1e-10)

    def test_tucker_moments_by_enumeration(self):
        m = MultiTT((4, 4), (0, 1), 8, 'tucker', rank=2, steps=3)
        x = np.array([[1, 2]])
        m.fit(np.array([[0, 0], [1, 2], [3, 3]]), np.array([-.8, .5, 1.7]))
        self.assertGreater(float(m.tuning['0'].detach().abs().sum()), 0)
        # Integrate each of the eight independent latent weights over +/-1 std.
        signs = 2*np.indices((2,)*8).reshape(8, -1).T-1
        values = []
        for i in range(2):
            b = m.bases[i].numpy()
            delta = m.tuning[str(i)].detach().numpy()
            b = (b+delta-delta.mean(1, keepdims=True))[x[0, i]]
            mu = m.model.means[i].detach().numpy().reshape(2, 2)
            sd = m.model.scales[i].detach().numpy().reshape(2, 2)
            samples = mu+sd*signs[:, 4*i:4*i+4].reshape(-1, 2, 2)
            values.append(b @ samples)
        pred = (values[0]*values[1]).sum(1)
        np.testing.assert_allclose(np.ravel(m.predict(x)), [pred.mean(), pred.var()], atol=1e-10)


if __name__ == '__main__':
    unittest.main()
