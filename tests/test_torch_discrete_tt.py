import unittest

import numpy as np

from pttbo.tt import OneHotBasis, PTT

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from pttbo.torch_discrete import IndependentDiscreteTT, expected_squared_error


@unittest.skipIf(torch is None, 'optional PyTorch dependency is not installed')
class DiscreteTTTests(unittest.TestCase):
    def test_intermediate_covariance_contributes_to_final_variance(self):
        model = IndependentDiscreteTT((1, 1, 1), rank=2)
        means = ([[[2., -1.]]], [[[1., 3.], [2., -1.]]], [[[2.], [1.]]])
        variances = ([[[.5, .2]]], [[[.1, .4], [.3, .5]]], [[[.3], [.7]]])
        with torch.no_grad():
            for param, value in zip(model.means, means):
                param.copy_(torch.tensor(value, dtype=param.dtype))
            for param, value in zip(model.scales, variances):
                param.copy_(torch.tensor(value, dtype=param.dtype).sqrt())
        x = torch.zeros((1, 3), dtype=torch.long)
        mean, covariance = model.prefix_moments(x, 2)
        np.testing.assert_allclose(mean.detach(), [[0., 7.]], atol=1e-12)
        np.testing.assert_allclose(covariance.detach(), [[[2.11, 1.1], [1.1, 7.1]]], atol=1e-12)
        mean, variance = model(x)
        np.testing.assert_allclose(mean.detach(), [7.], atol=1e-12)
        np.testing.assert_allclose(variance.detach(), [59.843], atol=1e-12)

    def test_script_forward_and_gradients_match_numpy_moments(self):
        model = IndependentDiscreteTT((3, 4, 2), rank=3, seed=7)
        x = torch.tensor([[2, 0, 0], [1, 3, 1], [0, 2, 0]], dtype=torch.long)
        ref = PTT([p.detach().numpy().transpose(1, 0, 2) for p in model.means],
                  [p.detach().numpy().transpose(1, 0, 2).ravel()**2 for p in model.scales],
                  [OneHotBasis(n) for n in (3, 4, 2)])
        expected = ref.moments(x.numpy())
        scripted = torch.jit.script(model)
        mean, variance = scripted(x)
        torch.testing.assert_close(mean, model(x)[0])
        torch.testing.assert_close(variance, model(x)[1])
        for actual, value in zip((mean, variance), expected):
            np.testing.assert_allclose(actual.detach(), value, atol=1e-12, rtol=1e-12)
        with self.assertRaises((IndexError, RuntimeError)):
            model(torch.tensor([[0, -1, 0]], dtype=torch.long))
        expected_squared_error(mean, variance, torch.ones_like(mean)).backward()
        for p in scripted.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertTrue((p.grad != 0.).any())
