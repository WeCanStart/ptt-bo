import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from pttbo.grid_uncertainty import mean_squared_grid_covariance


@unittest.skipIf(torch is None, 'optional PyTorch dependency is not installed')
class GridUncertaintyTests(unittest.TestCase):
    def test_exact_integral_matches_enumeration(self):
        from pttbo.torch_discrete import IndependentDiscreteTT

        for shape, rank, std in [((3,), 1, .2), ((2, 3, 5), 3, .6), ((2, 2, 2), 2, 0.)]:
            with self.subTest(shape=shape, rank=rank, std=std):
                model = IndependentDiscreteTT(shape, rank, seed=70, initial_std=std)
                grid = np.indices(shape).reshape(len(shape), -1).T
                candidates = grid[::2]
                with torch.no_grad():
                    covariance = model.cross_covariance(torch.from_numpy(candidates),
                                                        torch.from_numpy(grid))
                np.testing.assert_allclose(mean_squared_grid_covariance(model, candidates),
                                           covariance.square().mean(1).numpy(),
                                           rtol=1e-10, atol=1e-12)
