"""Per-development-period arrays and weights for the supervised objective.

Index convention (paper -> code, 0-based): accident i = row r + 1, development
j = index j + 1, n = I - 1 ratios. The calendar lag of ratio (r, j) is
newest - (r + j), where newest = max(key + len(values) - 2) over observed rows,
so the newest observed ratio diagonal has lag zero - the paper's rho^(I-i-j).
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DevObservations:
    """The observed material at one development period."""

    ratios: np.ndarray   # individual development ratios f_{i,j}
    volumes: np.ndarray  # preceding cumulative amounts C_{i,j}
    lags: np.ndarray     # calendar periods before the valuation diagonal


def dev_observations(triangle):
    """Convert the ragged triangle once into per-development arrays.

    Observations with a zero preceding volume are dropped: they carry no
    weight at any gamma and their ratio is undefined - the same handling as
    chainladder.estimators.vwa_factors.
    """
    rows = [(key, np.asarray(values, dtype=float)) for key, values in triangle.observed]
    n = triangle.n_dev - 1
    if n < 1:
        raise ValueError("triangle has no development ratios")
    newest = max(key + values.size - 2 for key, values in rows if values.size >= 2)
    out = []
    for j in range(n):
        ratios, volumes, lags = [], [], []
        for key, values in rows:
            if values.size > j + 1 and values[j] != 0.0:
                ratios.append(values[j + 1] / values[j])
                volumes.append(values[j])
                lags.append(newest - (key + j))
        out.append(DevObservations(
            ratios=np.array(ratios), volumes=np.array(volumes), lags=np.array(lags)))
    return out


def weight_arrays(observations, rho, gamma):
    """The loss weights w_{i,j} = rho^lag * C_{i,j}^gamma, one array per period."""
    if not 0.0 < rho <= 1.0:
        raise ValueError(f"rho must be in (0, 1], got {rho}")
    return [obs.volumes ** gamma * rho ** obs.lags for obs in observations]


def totals(w_arrays):
    """W_j per development period; the uniqueness precondition W_j > 0 checked."""
    W = np.array([w.sum() for w in w_arrays])
    empty = np.flatnonzero(W <= 0.0)
    if empty.size:
        raise ValueError(
            f"development period {empty[0]} has no weight (W_j = 0); "
            "the normal equations are singular")
    return W


def fbar(observations, w_arrays):
    """The weighted empirical solution of eq:weighted-solution."""
    return np.array([
        (w * obs.ratios).sum() / w.sum()
        for obs, w in zip(observations, w_arrays)
    ])


def second_difference(n):
    """The (n-2) x n matrix with rows (-1, 2, -1): (Df)_t = 2f_{t+1} - f_t - f_{t+2}.

    For n < 3 the smoothness penalty has no interior point and is vacuously
    zero, so the matrix has no rows rather than being an error.
    """
    D = np.zeros((max(n - 2, 0), n))
    for t in range(n - 2):
        D[t, t], D[t, t + 1], D[t, t + 2] = -1.0, 2.0, -1.0
    return D
