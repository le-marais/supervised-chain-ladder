import numpy as np
import pytest

from chainladder.triangle import Triangle  # importable via conftest's imports
from supervisedcl import weights
from triangledata import companion


@pytest.fixture
def pair():
    """A 4-origin paid/incurred pair with all-positive cells."""
    paid = Triangle(
        observed=[
            (0, [100.0, 200.0, 260.0, 286.0]),
            (1, [80.0, 168.0, 210.0]),
            (2, [120.0, 216.0]),
            (3, [90.0]),
        ],
        future=[],
    )
    incurred = Triangle(
        observed=[
            (0, [250.0, 270.0, 281.0, 285.0]),
            (1, [210.0, 240.0, 246.0]),
            (2, [260.0, 300.0]),
            (3, [220.0]),
        ],
        future=[],
    )
    return paid, incurred


def _vw(triangle):
    obs = weights.dev_observations(triangle)
    return weights.fbar(obs, weights.weight_arrays(obs, 1.0, 1.0))


def test_collapse_raw_incurred_gives_paids_own_ratios(pair):
    paid, incurred = pair
    fdot = companion.companion_reference(paid, incurred, _vw(incurred))
    np.testing.assert_allclose(fdot, _vw(paid), rtol=0, atol=1e-14)


def test_transfer_identity(pair):
    paid, incurred = pair
    fitted = _vw(incurred) * np.array([1.05, 0.97, 1.02])
    fdot = companion.companion_reference(paid, incurred, fitted)
    expected = _vw(paid) * fitted / _vw(incurred)
    np.testing.assert_allclose(fdot, expected, rtol=0, atol=1e-14)


def test_mismatched_row_structure_raises(pair):
    paid, incurred = pair
    lopsided = Triangle(observed=incurred.observed[:-1], future=[])
    with pytest.raises(ValueError):
        companion.companion_reference(paid, lopsided, _vw(incurred))


def test_zero_column_sum_raises(pair):
    paid, incurred = pair
    zeroed = Triangle(
        observed=[(k, [0.0] * len(v)) for k, v in incurred.observed], future=[])
    with pytest.raises(ValueError):
        companion.companion_reference(paid, zeroed, np.ones(3))
