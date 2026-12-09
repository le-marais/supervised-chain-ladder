"""Chain-ladder projections and ultimate-loss confirmation (P.1.2)."""

import numpy as np


def _validate_factors(triangle, factors):
    expected = triangle.n_dev - 1
    if len(factors) != expected:
        raise ValueError(
            f"Expected {expected} development factors for a triangle with "
            f"{triangle.n_dev} development periods, got {len(factors)}."
        )


def project(triangle, factors):
    """Project future cumulative values for each accident year.

    For an accident year whose last observation is at development index ``d``,
    the future cumulative values for periods ``d+1 ... J-1`` are produced by
    ``C_{k+1} = C_k * factors[k]`` for ``k = d ... J-2``.

    Returns a list of ``(year, [future values])`` in observed order, matching
    the shape of the JSON ``Future Data`` block; a fully-developed year yields
    ``(year, [])``.
    """
    _validate_factors(triangle, factors)
    factors = np.asarray(factors, dtype=float)
    result = []
    for year, values in triangle.observed:
        current = values[-1]
        future = []
        for k in range(len(values) - 1, triangle.n_dev - 1):
            current = current * factors[k]
            future.append(float(current))
        result.append((year, future))
    return result


def ultimate_losses(triangle, factors):
    """Confirm the ultimate loss (development period J-1) per accident year.

    Returns ``{year: ultimate}`` where ultimate is the last observed value for
    a complete year, otherwise the last projected value.
    """
    _validate_factors(triangle, factors)
    projected = dict(project(triangle, factors))
    ultimates = {}
    for year, values in triangle.observed:
        future = projected[year]
        ultimates[year] = future[-1] if future else float(values[-1])
    return ultimates
