import unittest

import numpy as np

from experiments.analyze_bbob_study import sign_test


class BBOBAnalysisTest(unittest.TestCase):
    def test_exact_sign_test_and_ties(self):
        self.assertAlmostEqual(sign_test(np.ones(10)), 2 / 1024)
        self.assertEqual(sign_test(np.zeros(10)), 1.)
        self.assertAlmostEqual(sign_test(np.array([-1., -1., -1.])), 0.25)


if __name__ == '__main__':
    unittest.main()
