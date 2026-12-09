import numpy as np
import pytest

from supervisedcl import penalties, weights

F = np.array([2.0, 1.25, 1.1])


def test_reference_quadratic_form():
    W = np.array([10.0, 20.0, 30.0])
    fdot = np.array([1.9, 1.2, 1.0])
    expected = 10.0 * 0.1**2 + 20.0 * 0.05**2 + 30.0 * 0.1**2
    assert penalties.reference_value(F, fdot, W) == pytest.approx(expected)
    np.testing.assert_allclose(
        penalties.reference_gradient(F, fdot, W),
        [2.0 * 10.0 * 0.1, 2.0 * 20.0 * 0.05, 2.0 * 30.0 * 0.1])


def test_smoothness_quadratic_form():
    f = np.array([1.0, 2.0, 4.0])
    D = weights.second_difference(3)
    W_tilde = np.array([7.0])
    # Df = 2*2 - 1 - 4 = -1
    assert penalties.smoothness_value(f, D, W_tilde) == pytest.approx(7.0)
    np.testing.assert_allclose(
        penalties.smoothness_gradient(f, D, W_tilde),
        2.0 * D.T @ (W_tilde * (D @ f)))


def test_percentage_developed_and_increments():
    g = penalties.percentage_developed(F)
    np.testing.assert_allclose(g, [4.0 / 11.0, 8.0 / 11.0, 10.0 / 11.0, 1.0])
    h = penalties.increments(F)
    np.testing.assert_allclose(h, [4.0 / 11.0, 4.0 / 11.0, 2.0 / 11.0, 1.0 / 11.0])
    assert h.sum() == pytest.approx(1.0)


def test_truncated_slope_hand_value():
    # centred weights (-1.5, -0.5, 0.5, 1.5), S = 3*4*5/12 = 5, all h positive
    assert penalties.truncated_slope(F) == pytest.approx(-0.1, rel=1e-12)


def test_shift_value_is_sigmoid_of_slope():
    assert penalties.shift_value(F) == pytest.approx(1.0 / (1.0 + np.exp(0.1)))


def _fd_gradient(fun, f, eps=1e-7):
    grad = np.empty_like(f)
    for idx in range(f.size):
        up, down = f.copy(), f.copy()
        up[idx] += eps
        down[idx] -= eps
        grad[idx] = (fun(up) - fun(down)) / (2.0 * eps)
    return grad


@pytest.mark.parametrize("point", [
    np.array([2.0, 1.25, 1.1]),
    np.array([1.6, 0.95, 1.2]),                    # h_3 < 0: the truncation is active
    np.array([3.0, 1.4, 1.15, 1.05, 1.01]),        # a longer pattern
])
def test_shift_gradient_matches_finite_differences(point):
    analytic = penalties.shift_gradient(point)
    numeric = _fd_gradient(penalties.shift_value, point)
    np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-10)


def test_one_hand_computed_gradient_component():
    # dbeta/df_0 at F: (1/5) * [(-0.5) * (8/11) / 4 - (1/2) * (-1.5 * 4/11)]
    dbeta0 = ((-0.5) * (8.0 / 11.0) / 4.0 + 0.5 * 1.5 * 4.0 / 11.0) / 5.0
    s = 1.0 / (1.0 + np.exp(0.1))
    assert penalties.shift_gradient(F)[0] == pytest.approx(s * (1.0 - s) * dbeta0)


def test_mean_settlement_time_hand_computed():
    # f = [2, 1]: g = [0.5, 1, 1], h = [0.5, 0.5, 0.0]
    # mean = 1 * 0.5 + 2 * 0.5 + 3 * 0.0 = 1.5
    assert penalties.mean_settlement_time([2.0, 1.0]) == pytest.approx(1.5)


def test_mean_settlement_time_orders_fast_before_slow():
    fast, slow = [1.5, 1.02], [1.2, 1.3]
    assert (penalties.mean_settlement_time(slow)
            > penalties.mean_settlement_time(fast))


def test_log_shift_gradient_matches_numerical():
    f = np.array([1.3, 1.1, 1.04, 1.01, 1.002])
    analytic = penalties.log_shift_gradient(f)
    eps = 1e-7
    for j in range(f.size):
        up, down = f.copy(), f.copy()
        up[j] += eps
        down[j] -= eps
        numeric = (penalties.log_shift_value(up)
                   - penalties.log_shift_value(down)) / (2 * eps)
        assert analytic[j] == pytest.approx(numeric, rel=1e-5)


def test_log_shift_lengthening_direction():
    # Raising an early ratio lowers the log-ratio slope (later development),
    # so its gradient component is negative; a late ratio's is positive.
    f = np.array([1.3, 1.1, 1.04, 1.01, 1.002])
    grad = penalties.log_shift_gradient(f)
    assert grad[0] < 0.0 and grad[-1] > 0.0


def test_weighted_rotation_gradient_matches_numerical():
    rng = np.random.default_rng(3)
    f = 1.0 + np.abs(rng.normal(0.3, 0.1, 8))
    W = np.geomspace(1e3, 1.0, 8)
    analytic = penalties.rotation_gradient(f, "log", W)
    eps = 1e-6
    for j in range(f.size):
        up, down = f.copy(), f.copy()
        up[j] += eps
        down[j] -= eps
        numeric = (penalties.rotation_value(up, "log", W)
                   - penalties.rotation_value(down, "log", W)) / (2 * eps)
        assert abs(analytic[j] - numeric) < 1e-7


def test_weighted_rotation_with_flat_weights_is_unweighted():
    f = np.array([2.0, 1.4, 1.2, 1.1, 1.05, 1.01])
    W = np.full(f.size, 7.0)
    assert np.isclose(penalties.rotation_slope(f, "log", W),
                      penalties.rotation_slope(f, "log"))
    assert np.allclose(penalties.rotation_gradient(f, "log", W),
                       penalties.rotation_gradient(f, "log"))
