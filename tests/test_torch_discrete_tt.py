import unittest

import numpy as np

from pttbo.tt import OneHotBasis, PTT

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from pttbo.tensor_completion import (BasisMeanTT, CoordinateTT, FitConfig, GradientTT,
                                         StructuredStreamingTT, _tridiagonal_marginals,
                                         ordered_basis)
    from pttbo.torch_discrete import IndependentDiscreteTT, expected_squared_error


@unittest.skipIf(torch is None, 'optional PyTorch dependency is not installed')
class DiscreteTTTests(unittest.TestCase):
    def test_spline_and_lagrange_bases_represent_constants_and_endpoints(self):
        for kind in ('cubic', 'lagrange'):
            basis = ordered_basis(61, 32, kind).numpy()
            self.assertEqual(basis.shape, (61, 32))
            np.testing.assert_allclose(basis.sum(axis=1), 1., atol=1e-14)
            np.testing.assert_allclose(basis[[0, -1]], np.eye(32)[[0, -1]], atol=1e-14)
            np.testing.assert_array_equal(ordered_basis(1, 32, kind).numpy(), [[1.]])
        self.assertLessEqual(np.count_nonzero(ordered_basis(61, 32, 'cubic').numpy(), axis=1).max(), 4)

    def test_structured_streaming_matches_dense_one_core_posterior(self):
        rng = np.random.default_rng(16)
        size = 7
        strength = 3.
        initial = rng.uniform(size=size).mean()
        diff = np.diff(np.eye(size), axis=0)
        base = np.eye(size) + strength * (diff.T @ diff)
        x = np.asarray([[0], [1], [1], [3], [4], [6], [6]])
        y = np.linspace(-1, 1, len(x))
        model = StructuredStreamingTT((size,), (0,), 16, FitConfig(rank=1, steps=1, update_steps=1), strength)
        precision, natural = base.copy(), base @ np.full(size, initial)
        for sl in (slice(0, 3), slice(3, None)):
            noise_precision = model.shape_parameter / model.rate
            coords, values = x[sl, 0], y[sl]
            np.add.at(precision, (coords, coords), noise_precision)
            np.add.at(natural, coords, noise_precision * values)
            model.fit_batch(x[sl], values)
            means, variances = model.predict(np.arange(size)[:, None])
            np.testing.assert_allclose(means, np.linalg.solve(precision, natural))
            np.testing.assert_allclose(variances, np.diag(np.linalg.inv(precision)))
        means, variances = _tridiagonal_marginals(np.diag(precision), np.diag(precision, 1), natural)
        np.testing.assert_allclose(means, np.linalg.solve(precision, natural))
        np.testing.assert_allclose(variances, np.diag(np.linalg.inv(precision)))

    def test_linear_basis_with_full_grid_matches_direct_mean_updates(self):
        x = np.array([[0, 0], [0, 3], [1, 2], [1, 3]])
        y = np.array([-.5, 1., 1.5, 0.])
        config = FitConfig(rank=2, steps=7, smoothness=1., initialization='additive')
        direct = GradientTT((2, 4), (1,), 17, config, 'mean')
        basis = BasisMeanTT((2, 4), (1,), 17, config, 'linear', 4)
        for model in (direct, basis):
            model.fit(x, y)
        np.testing.assert_allclose(direct.predict(x)[0], basis.predict(x)[0], atol=1e-12)

    def test_covariance_between_points_matches_independent_shared_slice_products(self):
        rng = np.random.default_rng(411)
        model = IndependentDiscreteTT((2, 2, 2), rank=2, seed=7, initial_std=0.55)
        x = torch.tensor([[0, 0, 0], [0, 1, 0], [1, 1, 1]], dtype=torch.long)
        with torch.no_grad():
            covariance = model.cross_covariance(x, x).numpy()
            _, variance = model(x)
            samples = [rng.normal(p.numpy(), s.numpy(), size=(300_000, *p.shape))
                       for p, s in zip(model.means, model.scales)]
        np.testing.assert_allclose(np.diag(covariance), variance, rtol=1e-12)
        np.testing.assert_allclose(covariance, covariance.T, atol=1e-12)
        self.assertAlmostEqual(covariance[0, 2], 0.)
        draws = np.einsum('sbia,sbaj,sbjk->sbik', *(a[:, x[:, d]] for d, a in enumerate(samples)))
        np.testing.assert_allclose(covariance, np.cov(draws[:, :, 0, 0], rowvar=False), atol=0.014)

    def test_streaming_coordinates_match_conjugate_single_core_without_double_count(self):
        config = FitConfig(rank=1, steps=4, update_steps=3, prior_std=2., noise_std=1.)
        model = CoordinateTT((2,), (), 7, config, stream=True)
        x = np.asarray([[0], [0], [1]])
        y = np.asarray([2., 4., 7.])
        model.fit(x[:1], y[:1])
        model.fit(x, y)
        expected_mean = [6 / 2.25, 7 / 1.25]
        expected_var = [1 / 2.25, 1 / 1.25]
        for _ in range(2):
            mean, variance = model.predict(x[1:])
            np.testing.assert_allclose(mean, expected_mean)
            np.testing.assert_allclose(variance, expected_var)
            model.fit(x, y)

    def test_matched_objective_coordinate_and_adam_agree_for_one_core(self):
        config = FitConfig(rank=1, steps=450, prior_std=0.7, noise_std=0.5)
        x = np.asarray([[0], [1], [1]])
        y = np.asarray([0.2, 0.6, 0.9])
        methods = (CoordinateTT((2,), (), 81, config, stream=False), GradientTT((2,), (), 81, config))
        for model in methods:
            model.fit(x, y)
        np.testing.assert_allclose(methods[0].predict(x), methods[1].predict(x), atol=1e-7)

    def test_decoupled_fit_follows_mean_only_updates_and_learns_scales(self):
        config = FitConfig(rank=2, steps=12, posterior_std=0.15, decoupled=True)
        x = np.asarray([[0, 0], [1, 0], [0, 1]])
        y = np.asarray([0.2, 0.6, 0.9])
        mean_only = GradientTT((2, 2), (), 81, config, 'mean')
        decoupled = GradientTT((2, 2), (), 81, config)
        for model in (mean_only, decoupled):
            model.fit(x, y)
        np.testing.assert_allclose(mean_only.predict(x)[0], decoupled.predict(x)[0], atol=1e-12)
        self.assertFalse(np.allclose(mean_only.predict(x)[1], decoupled.predict(x)[1]))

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
