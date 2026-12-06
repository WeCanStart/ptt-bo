import unittest

import numpy as np

try:
    import torch  # noqa: F401
except ImportError:
    torch = None

if torch is not None:
    from pttbo.completion_calibration import calibration_metrics, conformal_radius, weighted_conformal_radii
    from pttbo.tensor_completion import acquisition_score, squared_separation


@unittest.skipIf(torch is None, 'optional PyTorch dependency is not installed')
class CompletionCalibrationTests(unittest.TestCase):
    def test_split_conformal_finite_sample_rounding(self):
        error = np.arange(1., 41.)
        self.assertEqual(conformal_radius(error, np.ones_like(error), 0.1), 37.)
        self.assertEqual(conformal_radius(error, np.ones_like(error), 0.05), 39.)
        self.assertTrue(np.isinf(conformal_radius(error[:5], np.ones(5), 0.05)))

    def test_weighted_conformal_uses_test_mass_and_reduces_to_unweighted(self):
        np.testing.assert_array_equal(weighted_conformal_radii(
            [3, 1, 2], [3, 1, 2], [1, 2, 8], 0.6), [2, 3, 3])
        self.assertTrue(np.isinf(weighted_conformal_radii([3, 1, 2], [3, 1, 2], [10], 0.6)[0]))
        scores = np.arange(1., 41.)
        for alpha in (0.05, 0.1, 0.2):
            np.testing.assert_array_equal(weighted_conformal_radii(
                scores, np.ones(40), np.ones(4), alpha),
                np.full(4, conformal_radius(scores, np.ones(40), alpha)))

    def test_scores_use_calibration_residuals_and_keep_test_width_fixed(self):
        cal_error = np.linspace(0.01, 0.5, 40)
        cal_scale = np.linspace(0.1, 0.2, 40)
        test_scale = np.linspace(0.1, 0.2, 30)
        test_error = np.linspace(0.01, 0.5, 30)
        before = calibration_metrics(cal_error, cal_scale, cal_scale,
                                     test_error, test_scale, test_scale, 0.15, 0.15)
        after = calibration_metrics(cal_error, cal_scale, cal_scale,
                                    test_error + 4, test_scale, test_scale, 0.15, 0.15)
        for key in ('constant', 'tt_sd', 'distance', 'combined'):
            self.assertEqual(before['0.9'][key]['width'], after['0.9'][key]['width'])
            self.assertGreater(before['0.9'][key]['coverage'], after['0.9'][key]['coverage'])

    def test_shuffling_keeps_marginal_variance_weights(self):
        x = np.asarray([[0, 0], [1, 1], [1, 2]])
        known = np.asarray([[0, 1]])
        var = np.asarray([1., 5., 8.])

        class Predictor:
            def predict(self, x):
                return np.zeros(len(x)), var

        separation = squared_separation(x, known, (2, 3), (1,))
        rng = np.random.default_rng(42)
        score = acquisition_score('space-shuffled', Predictor(), x, known, (2, 3), None, (1,), rng=rng)
        self.assertFalse(np.allclose(score / separation, 0.25 + var / var.mean()))
        np.testing.assert_allclose(np.sort(score / separation), np.sort(0.25 + var / var.mean()))


if __name__ == '__main__':
    unittest.main()
