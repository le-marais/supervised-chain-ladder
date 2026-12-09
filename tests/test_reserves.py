import numpy as np
import pytest

from supervisedcl import reserves
from chainladder.triangle import Triangle


def test_reserves_from_a_fitted_pattern(tiny):
    result = reserves.reserves(tiny, np.array([2.0, 1.25, 1.1]))
    assert result[0] == pytest.approx(0.0)
    assert result[1] == pytest.approx(210.0 * 1.1 - 210.0)
    assert result[2] == pytest.approx(216.0 * 1.25 * 1.1 - 216.0)
    assert result[3] == pytest.approx(90.0 * 2.0 * 1.25 * 1.1 - 90.0)


def test_true_reserves(tiny):
    result = reserves.true_reserves(tiny)
    assert result == pytest.approx({0: 0.0, 1: 21.0, 2: 69.12, 3: 145.125})


def test_thirds():
    by_origin = {key: float(key) for key in range(6)}
    assert reserves.thirds(by_origin) == (1.0, 5.0, 9.0, 15.0)


def test_true_ultimates_and_ultimate_error():
    triangle = Triangle(
        observed=[(0, [100.0, 200.0]), (1, [100.0])],
        future=[(0, []), (1, [210.0])],
    )
    ults = reserves.true_ultimates(triangle)
    assert ults == {0: 200.0, 1: 210.0}
    # factors [2.0]: origin 0 already final (200), origin 1 projects to 200
    error = reserves.ultimate_error(triangle, [2.0])
    assert error == pytest.approx(400.0 / 410.0 - 1.0)
