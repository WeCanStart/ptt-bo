import unittest

import numpy as np

from pttbo.applied import get_applied_problem


class AppliedTests(unittest.TestCase):
    def test_data_splits_are_disjoint_and_test_never_enters_cv(self):
        for name in ('lasso_diabetes', 'lasso_breast', 'hgb_breast', 'hgb_digits'):
            p = get_applied_problem(name)
            self.assertFalse(set(p.train).intersection(p.test))
            if hasattr(p, 'folds'):
                for train, valid in p.folds:
                    self.assertFalse(set(train).intersection(valid))
                    self.assertFalse(set(train).intersection(p.test))
                    self.assertFalse(set(valid).intersection(p.test))
            else:
                self.assertFalse(set(p.train).intersection(p.val))
                self.assertFalse(set(p.val).intersection(p.test))

    def test_objectives_are_finite_and_repeatable(self):
        for name in ('lasso_diabetes', 'lasso_breast', 'hgb_breast', 'hgb_digits', 'lj6_soft', 'pendulum'):
            with self.subTest(name=name):
                p = get_applied_problem(name)
                u = np.random.default_rng(4).random((1, p.d))
                a, b = p(u), p(u)
                self.assertTrue(np.isfinite(a).all())
                np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10)

    def test_lj_is_permutation_invariant(self):
        p = get_applied_problem('lj6_soft')
        u = np.random.default_rng(3).uniform(.2, .8, (5, 3))
        # Permuting the five unfixed atoms leaves the physical geometry unchanged.
        np.testing.assert_allclose(p(u.reshape(1, -1)), p(u[::-1].reshape(1, -1)))

    def test_out_of_domain_rejected(self):
        p = get_applied_problem('lj6_soft')
        with self.assertRaises(ValueError):
            p(np.full((1, p.d), 1.01))


if __name__ == '__main__':
    unittest.main()
