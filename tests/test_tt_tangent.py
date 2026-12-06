import unittest

import numpy as np

from pttbo.tangent import WeightedTangent
from pttbo.tt import FourierBasis


class TangentTests(unittest.TestCase):
    def test_inactive_rank_does_not_change_covariance_under_gauge(self):
        rng = np.random.default_rng(152713)
        bases = [FourierBasis(1, .25) for _ in range(3)]
        compact = [rng.normal(size=s) for s in ((1, 3, 2), (2, 3, 2), (2, 3, 1))]
        redundant = [np.pad(c, pad) for c, pad in zip(
            compact,
            (((0, 0), (0, 0), (0, 1)),
             ((0, 1), (0, 0), (0, 1)),
             ((0, 1), (0, 0), (0, 0))),
        )]
        for i in range(2):
            Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            G = Q @ np.diag([.5, 1., 2.])
            redundant[i] = redundant[i] @ G
            redundant[i + 1] = np.einsum('ab,bjc->ajc', np.linalg.inv(G), redundant[i + 1])
        points = rng.uniform(size=(25, 3))
        phis = [b(points[:, i]) for i, b in enumerate(bases)]
        expected = WeightedTangent(compact, bases).features(phis)
        actual = WeightedTangent(redundant, bases).features(phis)
        self.assertEqual(actual.shape, expected.shape)
        np.testing.assert_allclose(actual @ actual.T, expected @ expected.T, rtol=0., atol=1e-12)
