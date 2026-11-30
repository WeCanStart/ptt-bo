import unittest
import numpy as np
from pttbo.tt import FourierBasis, IntegerMappedBasis


class IntegerBasisTests(unittest.TestCase):
    def test_equal_decoded_values_have_equal_features_in_local_box(self):
        base = FourierBasis(nf=3, ell=.25)
        basis = IntegerMappedBasis(base, 5, 40, .12, .82)
        x = np.array([.4001, .4002, .401])
        self.assertEqual(len(set(np.rint(5 + 35 * x))), 1)
        z = (x - .12) / .70
        features = basis(z)
        np.testing.assert_allclose(features, np.tile(features[0], (3, 1)), atol=1e-13)

    def test_uses_global_not_local_integer_boundaries(self):
        base = FourierBasis(nf=3, ell=.25)
        basis = IntegerMappedBasis(base, 5, 40, .12, .82)
        x = np.linspace(.12, .82, 101)
        z = (x - .12) / .70
        snapped = (np.rint(5 + 35*x) - 5) / 35
        np.testing.assert_allclose(basis(z), base((snapped-.12)/.70), atol=1e-12)


if __name__ == '__main__':
    unittest.main()
