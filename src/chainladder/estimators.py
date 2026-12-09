"""The volume-weighted average (VWA) chain ladder development factors."""

import numpy as np


def vwa_factors(triangle):
    """Volume-weighted average development factors.

    ``f_j = sum_i C_{i,j} * f_{i,j} / sum_i C_{i,j}`` with ``f_{i,j} =
    C_{i,j+1}/C_{i,j}``. An observation with ``C_{i,j} = 0`` has no weight and
    no defined ratio, so it drops out of both sums. When no observation is
    left, ``f_j = 1``.
    """
    factors = []
    for j in range(triangle.n_dev - 1):
        c_j, c_next = triangle.column_pairs(j)
        weights = c_j[c_j != 0]
        if weights.size == 0 or weights.sum() == 0:
            factors.append(1.0)
            continue
        ratios = c_next[c_j != 0] / weights
        factors.append(float(np.sum(weights * ratios) / np.sum(weights)))
    return np.array(factors)
