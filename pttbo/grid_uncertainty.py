"""Integrated prediction covariance on a Cartesian grid of an independent-entry TT."""

import numpy as np


def mean_squared_grid_covariance(model, candidates):
    """Return mean_z Cov(f(x), f(z))**2 for each candidate x over the whole grid.

    The prefix state stores the outer product of the means and the covariance
    of the two prefix contractions. Its Gram matrix sums over all reference
    prefixes. Only the matching reference coordinate adds shared-core noise.
    """
    count = len(candidates)
    gram = np.zeros((count, 2, 1, 1, 2, 1, 1))
    gram[:, 0, 0, 0, 0, 0, 0] = 1.
    grid_size = 1
    for axis, (mean_table, scale_table) in enumerate(zip(model.means, model.scales)):
        table = mean_table.detach().numpy()
        n, left, right = table.shape
        grid_size *= n
        selected = candidates[:, axis]
        mean = table[selected]
        # Sum the no-shared-noise transfer for all reference coordinates.
        reference_gram = np.einsum('ujr,uls->jlrs', table, table)
        next_gram = np.einsum('bcijdkl,bip,bkq,jlrs->bcprdqs', gram, mean, mean,
                              reference_gram, optimize='greedy')

        # Add the covariance correction for the reference coordinate equal to x.
        product = np.einsum('bip,bjr->bijpr', mean, mean).reshape(count, left**2, right**2)
        base = np.zeros((count, 2 * left**2, 2 * right**2))
        base[:, :left**2, :right**2] = product
        base[:, left**2:, right**2:] = product
        correction = np.zeros_like(base)
        x_diag = np.arange(left) * (left + 1)
        y_diag = right**2 + np.arange(right) * (right + 1)
        variance = scale_table.detach().numpy()[selected] ** 2
        correction[:, x_diag[:, None], y_diag] = variance
        correction[:, (left**2 + x_diag)[:, None], y_diag] = variance
        previous = gram.reshape(count, 2 * left**2, 2 * left**2)
        projected = previous @ correction
        cross = base.transpose(0, 2, 1) @ projected
        delta = cross + cross.transpose(0, 2, 1) + correction.transpose(0, 2, 1) @ projected
        gram = next_gram + delta.reshape(next_gram.shape)
    return np.maximum(gram[:, 1, 0, 0, 1, 0, 0] / grid_size, 0.)
