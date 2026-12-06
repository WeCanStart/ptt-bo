import unittest
from pathlib import Path
import sys

import numpy as np

try:
    import torch  # noqa: F401
except ImportError:
    torch = None

if torch is not None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
    from run_ttc_tv import bond_ranks, initial_tensor, layout, padded_index, split_size


@unittest.skipIf(torch is None, 'optional PyTorch dependency is not installed')
class TTCTVLayoutTests(unittest.TestCase):
    def test_lengths_split_into_two_balanced_factors_with_minimal_padding(self):
        self.assertEqual([split_size(n) for n in (100, 89, 301, 240, 201, 61)],
                         [(10, 10), (9, 10), (7, 43), (15, 16), (3, 67), (2, 31)])

    def test_padded_index_is_column_major_with_ordered_axes_before_the_category(self):
        shape, ordered, order = (5, 7, 6), (1, 2), [1, 2, 0]
        dims, factors = layout(shape, ordered, order)
        self.assertEqual(dims, [2, 4, 2, 3, 5])            # 7 -> 8 = 2 x 4, 6 = 2 x 3
        ids = np.arange(np.prod(shape))
        c0, p, q = np.unravel_index(ids, shape)
        expected = p % 2 + 2 * (p // 2 + 4 * (q % 2 + 2 * (q // 2 + 3 * c0))) + 1
        np.testing.assert_array_equal(padded_index(ids, shape, order, dims, factors), expected)

    def test_large_target_rank_respects_bond_dimensions(self):
        np.testing.assert_array_equal(bond_ranks([3, 67, 2, 31, 5], 6), [3, 6, 6, 5])

    def test_initial_tensor_interpolates_the_revealed_values_and_extends_the_edge(self):
        shape, ordered, order = (3, 12, 7), (1, 2), [1, 2, 0]
        dims, factors = layout(shape, ordered, order)
        x = np.asarray([[p, q, c] for q in range(7) for p in range(12) for c in range(3)])
        y = np.sin(x[:, 0] / 3) + x[:, 1] / 7 + x[:, 2] / 10
        tensor = initial_tensor(x, y, shape, ordered, order, dims, factors)
        self.assertEqual(tensor.shape, tuple(dims))
        physical = tensor.reshape(12, 8, 3, order='F')    # 12 = 3 x 4, 7 padded to 8 = 2 x 4
        np.testing.assert_allclose(physical[:, 7], physical[:, 6])
        observed = physical[x[:, 0], x[:, 1], x[:, 2]]
        self.assertLess(np.abs(observed - y).max(), 0.05)
        original_ids = np.ravel_multi_index((x[:, 2], x[:, 0], x[:, 1]), shape)
        matlab_ids = padded_index(original_ids, shape, order, dims, factors)
        np.testing.assert_array_equal(tensor.ravel(order='F')[matlab_ids - 1], observed)


if __name__ == '__main__':
    unittest.main()
