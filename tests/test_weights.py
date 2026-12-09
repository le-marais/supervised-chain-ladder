import numpy as np
import pytest

from chainladder.estimators import vwa_factors
from chainladder.triangle import Triangle
from supervisedcl import weights


def test_dev_observations_ratios_volumes_lags(tiny):
    obs = weights.dev_observations(tiny)
    assert len(obs) == 3
    np.testing.assert_allclose(obs[0].ratios, [2.0, 2.1, 1.8])
    np.testing.assert_allclose(obs[0].volumes, [100.0, 80.0, 120.0])
    np.testing.assert_allclose(obs[0].lags, [2, 1, 0])
    np.testing.assert_allclose(obs[1].ratios, [1.3, 1.25])
    np.testing.assert_allclose(obs[1].volumes, [200.0, 168.0])
    np.testing.assert_allclose(obs[1].lags, [1, 0])
    np.testing.assert_allclose(obs[2].ratios, [1.1])
    np.testing.assert_allclose(obs[2].lags, [0])


def test_zero_volume_observation_is_dropped():
    tri = Triangle(observed=[(0, [0.0, 5.0, 6.0]), (1, [10.0, 20.0])])
    obs = weights.dev_observations(tri)
    np.testing.assert_allclose(obs[0].ratios, [2.0])
    np.testing.assert_allclose(obs[1].ratios, [1.2])


def test_weight_arrays_and_totals(tiny):
    obs = weights.dev_observations(tiny)
    w = weights.weight_arrays(obs, rho=0.5, gamma=1.0)
    np.testing.assert_allclose(w[0], [25.0, 40.0, 120.0])
    np.testing.assert_allclose(w[1], [100.0, 168.0])
    np.testing.assert_allclose(w[2], [260.0])
    np.testing.assert_allclose(weights.totals(w), [185.0, 268.0, 260.0])


def test_fbar_hand_values(tiny):
    obs = weights.dev_observations(tiny)
    w = weights.weight_arrays(obs, rho=0.5, gamma=1.0)
    np.testing.assert_allclose(weights.fbar(obs, w), [350.0 / 185.0, 340.0 / 268.0, 1.1])
    w0 = weights.weight_arrays(obs, rho=1.0, gamma=0.0)
    np.testing.assert_allclose(weights.fbar(obs, w0)[0], (2.0 + 2.1 + 1.8) / 3.0)


def test_fbar_matches_vwa_on_committed_triangle(committed):
    obs = weights.dev_observations(committed)
    w = weights.weight_arrays(obs, rho=1.0, gamma=1.0)
    np.testing.assert_allclose(weights.fbar(obs, w), vwa_factors(committed), rtol=1e-12)


def test_rho_out_of_range_raises(tiny):
    obs = weights.dev_observations(tiny)
    for rho in (0.0, -0.5, 1.0001):
        with pytest.raises(ValueError):
            weights.weight_arrays(obs, rho=rho, gamma=1.0)


def test_empty_development_period_raises():
    tri = Triangle(observed=[(0, [0.0, 0.0, 1.0]), (1, [1.0, 2.0])])
    obs = weights.dev_observations(tri)
    w = weights.weight_arrays(obs, rho=1.0, gamma=1.0)
    with pytest.raises(ValueError, match="development period 1"):
        weights.totals(w)


def test_second_difference():
    D = weights.second_difference(5)
    assert D.shape == (3, 5)
    np.testing.assert_allclose(D[0], [-1.0, 2.0, -1.0, 0.0, 0.0])
    np.testing.assert_allclose(D @ np.arange(1.0, 6.0), np.zeros(3))
    assert weights.second_difference(2).shape == (0, 2)
