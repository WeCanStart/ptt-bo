"""Check scheduling independently from the expensive surrogate fitting."""
import unittest
from unittest.mock import patch
import numpy as np
from pttbo.bo import run_bo


class Problem:
    d = 2
    def __call__(self, x):
        return np.sum(np.asarray(x) ** 2, axis=1)


class FakeModel:
    calls = []
    scales = []
    def __init__(self, *a, **kw):
        self.scales.append(a[0][0].ell)
    def fit(self, x, y, warm=None, reselect_beta=True, warm_cores=True):
        self.calls.append((len(y), warm is None, reselect_beta, warm_cores))
        return self
    def predict(self, x):
        x = np.asarray(x)
        return np.sum(x ** 2, axis=1), np.ones(len(x))


class LocalRefitTests(unittest.TestCase):
    def test_beta_switches_once_at_twelve_and_cold_retains_warm_metadata(self):
        FakeModel.calls = []
        with patch('pttbo.bo.PTTRegressor', FakeModel):
            run_bo(Problem(), 'tt_eilf', 15, 8, 3, tr=True, tr_cold=True, tr_beta_early=True)
        self.assertEqual([n for n, _, selected, _ in FakeModel.calls if selected], [8, 12])
        self.assertTrue(all(not cores for _, _, _, cores in FakeModel.calls))
        self.assertTrue(FakeModel.calls[0][1])
        self.assertTrue(all(not initial for _, initial, _, _ in FakeModel.calls[1:]))

    def test_original_schedule_stays_unchanged(self):
        FakeModel.calls = []
        with patch('pttbo.bo.PTTRegressor', FakeModel):
            run_bo(Problem(), 'tt_eilf', 15, 8, 3, tr=True)
        self.assertEqual([n for n, _, selected, _ in FakeModel.calls if selected], [8])
        self.assertTrue(all(cores for _, _, _, cores in FakeModel.calls))

    def test_multiscale_fits_two_models_and_reuses_each(self):
        FakeModel.calls, FakeModel.scales = [], []
        with patch('pttbo.bo.PTTRegressor', FakeModel):
            run_bo(Problem(), 'tt_eilf', 10, 8, 3, tr=True, tr_multiscale=True)
        self.assertEqual(FakeModel.scales, [.15, .50, .15, .50])
        self.assertEqual([initial for _, initial, _, _ in FakeModel.calls], [True, True, False, False])

    def test_transport_produces_finite_diagnostics_without_extra_objective_calls(self):
        class CountedProblem(Problem):
            calls = 0
            def __call__(self, x):
                self.calls += len(x)
                return super().__call__(x)
        problem = CountedProblem()
        result = run_bo(problem, 'tt_eilf', 10, 8, 3, rank=2, tr=True, tr_transport=True)
        self.assertEqual(problem.calls, 10)
        self.assertEqual(len(result['transport']), 1)
        self.assertTrue(np.isfinite(result['transport'][0]['before']))
        self.assertTrue(np.isfinite(result['transport'][0]['after']))


if __name__ == '__main__':
    unittest.main()
