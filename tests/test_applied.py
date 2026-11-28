import os
import unittest

import numpy as np

from pttbo.applied import get_applied_problem


class AppliedTests(unittest.TestCase):
    def test_uci_grouped_splits_are_reproducible_and_disjoint(self):
        for name in ('uci_airfoil', 'uci_wine_red', 'uci_abalone', 'uci_concrete'):
            with self.subTest(name=name):
                p = get_applied_problem(name, split_seed=600)
                same = get_applied_problem(name, split_seed=600)
                np.testing.assert_array_equal(p.test, same.test)
                self.assertFalse(set(p.groups[p.train]) & set(p.groups[p.val]))
                self.assertFalse(set(p.groups[p.trainval]) & set(p.groups[p.test]))
                self.assertTrue(np.isfinite(p(np.full((1, p.d), .5))).all())
                self.assertTrue(np.isfinite(p.score_test(np.full(p.d, .5))))
                self.assertEqual(p.split_info['n_trainval'] + p.split_info['n_test'], len(p.y))
                self.assertEqual(len(p.data_sha256), 64)

    def test_pendulum_split_episodes_are_reproducible_and_disjoint(self):
        first = get_applied_problem('pendulum', split_seed=5000)
        again = get_applied_problem('pendulum', split_seed=5000)
        other = get_applied_problem('pendulum', split_seed=5001)
        self.assertEqual(first.train_seeds, again.train_seeds)
        self.assertEqual(first.test_seeds, again.test_seeds)
        self.assertEqual(len(first.train_seeds), 5)
        self.assertEqual(len(first.test_seeds), 20)
        self.assertFalse(set(first.train_seeds) & set(first.test_seeds))
        self.assertFalse((set(first.train_seeds) | set(first.test_seeds)) &
                         (set(other.train_seeds) | set(other.test_seeds)))

    def test_split_seed_changes_and_reproduces_disjoint_partitions(self):
        for name in ('hgb_digits', 'hgb_breast', 'lasso_diabetes', 'lasso_breast'):
            with self.subTest(name=name):
                first = get_applied_problem(name, split_seed=100)
                same = get_applied_problem(name, split_seed=100)
                other = get_applied_problem(name, split_seed=101)
                np.testing.assert_array_equal(first.test, same.test)
                self.assertFalse(np.array_equal(first.test, other.test))
                self.assertFalse(set(first.train).intersection(first.test))
                if hasattr(first, 'val'):
                    self.assertFalse(set(first.val).intersection(first.test))
                else:
                    for train, valid in first.folds:
                        self.assertFalse(set(train).intersection(first.test))
                        self.assertFalse(set(valid).intersection(first.test))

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

    def test_copper_energy_and_close_contact_penalty(self):
        p = get_applied_problem('cu6_emt')
        xyz = np.array([[2.5, 0, 0], [0, 2.5, 0], [0, 0, 2.5], [-2.5, 0, 0], [0, -2.5, 0]])
        u = (xyz / 6.0 + .5).reshape(1, -1)
        from ase import Atoms
        from ase.calculators.emt import EMT
        atoms = Atoms('Cu6', positions=np.vstack((np.zeros((1, 3)), xyz)), calculator=EMT())
        self.assertAlmostEqual(p(u)[0], atoms.get_potential_energy(), places=10)
        self.assertGreaterEqual(p(np.full((1, 15), .5))[0], 1000.)

    @unittest.skipUnless(os.environ.get('LASSOBENCH_ROOT') and os.environ.get('LIBSVMDATA_HOME'),
                         'official LassoBench environment not configured')
    def test_official_lassobench_adapter(self):
        import sys
        sys.path.insert(0, os.environ['LASSOBENCH_ROOT'])
        from LassoBench import RealBenchmark
        p = get_applied_problem('lassobench_diabetes')
        expected = RealBenchmark(pick_data='Diabetes', seed=42).evaluate(np.zeros(p.d))
        self.assertAlmostEqual(p(np.full((1, p.d), .5))[0], expected, places=10)


if __name__ == '__main__':
    unittest.main()
