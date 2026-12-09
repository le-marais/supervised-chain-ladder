import numpy as np
import pytest

from supervisedcl import drift, penalties

F = np.array([2.0, 1.25, 1.1])


def test_warp_fixes_both_endpoints():
    for p in (0.5, 1.0, 2.0):
        assert drift.warp(0.0, p, 3) == pytest.approx(0.0)
        assert drift.warp(3.0, p, 3) == pytest.approx(3.0)


def test_warp_is_strictly_increasing():
    t = np.linspace(0.0, 5.0, 21)
    for p in (0.5, 1.0, 2.0):
        assert np.all(np.diff(drift.warp(t, p, 5)) > 0.0)


def test_warp_direction_by_p_regime():
    t = np.linspace(0.5, 4.5, 9)  # interior points only
    assert np.all(drift.warp(t, 0.5, 5) > t)   # accelerated: older ages
    assert np.all(drift.warp(t, 2.0, 5) < t)   # decelerated: younger ages
    np.testing.assert_array_equal(drift.warp(t, 1.0, 5), t)


def test_warp_rejects_non_positive_p():
    with pytest.raises(ValueError):
        drift.warp(1.0, 0.0, 3)
    with pytest.raises(ValueError):
        drift.warp(1.0, -0.5, 3)


def test_interp_cumulative_hand_computed():
    # F = [1, 2, 2.5, 2.75] at periods u = 1..4
    assert drift.interp_cumulative(F, 1.0) == pytest.approx(1.0)
    assert drift.interp_cumulative(F, 4.0) == pytest.approx(2.75)
    assert drift.interp_cumulative(F, 1.5) == pytest.approx(2.0 ** 0.5)
    assert drift.interp_cumulative(F, 2.5) == pytest.approx(2.0 * 1.25 ** 0.5)
    assert drift.interp_cumulative(F, 3.25) == pytest.approx(2.5 * 1.1 ** 0.25)


def test_drifted_ratios_identity_at_p_one():
    np.testing.assert_array_equal(drift.drifted_ratios(F, 1.0), F)


def test_drifted_ratios_continuous_near_p_one():
    np.testing.assert_allclose(
        drift.drifted_ratios(F, 1.0 + 1e-9), F, rtol=1e-6)


def test_drifted_ratios_hand_computed():
    # f = [2, 1.5], n = 2: tau_0.5(t) = t^0.5 * 2^0.5, ages [0, sqrt2, 2],
    # periods [1, 1 + sqrt2, 3]; F = [1, 2, 3].
    u = 1.0 + np.sqrt(2.0)
    ftilde = 2.0 * 1.5 ** (u - 2.0)
    expected = np.array([ftilde, 3.0 / ftilde])
    np.testing.assert_allclose(
        drift.drifted_ratios(np.array([2.0, 1.5]), 0.5), expected)


@pytest.mark.parametrize("p", [0.5, 0.8, 1.3, 2.0])
def test_telescoping_product_preserved(p):
    drifted = drift.drifted_ratios(F, p)
    assert np.prod(drifted) == pytest.approx(np.prod(F), rel=1e-12)


@pytest.mark.parametrize("p, side", [(0.5, 1.0), (2.0, -1.0)])
def test_direction_of_percentage_developed(p, side):
    # p < 1 reads the pattern at older ages, so the implied cumulative
    # percentage developed sits at or above the baseline's everywhere;
    # p > 1 at or below.
    baseline = penalties.percentage_developed(F)
    drifted = penalties.percentage_developed(drift.drifted_ratios(F, p))
    assert np.all(side * (drifted - baseline) >= -1e-12)


def test_drifted_ratios_survive_endpoint_rounding():
    # n**p / n**(p-1) can land one ulp above n (e.g. n = 5, p = 2**(1/6)),
    # which must not push the interpolation out of its [1, n + 1] range.
    for n in range(2, 13):
        f = np.linspace(1.8, 1.02, n)
        for p in np.logspace(np.log10(0.5), np.log10(2.0), 13):
            drifted = drift.drifted_ratios(f, float(p))
            assert np.prod(drifted) == pytest.approx(np.prod(f), rel=1e-10)


def test_drifted_ratios_positive():
    incurred_like = np.array([1.8, 0.95, 1.05])  # a downward-running period
    for p in (0.5, 2.0):
        assert np.all(drift.drifted_ratios(incurred_like, p) > 0.0)


def test_logit_warp_fixes_endpoints_and_identity():
    for p in (-2.0, 0.0, 3.0):
        assert drift.logit_warp(0.0, p, 5) == pytest.approx(0.0)
        assert drift.logit_warp(5.0, p, 5) == pytest.approx(5.0)
    t = np.linspace(0.0, 5.0, 11)
    np.testing.assert_array_equal(drift.logit_warp(t, 0.0, 5), t)


def test_logit_warp_direction_and_monotonicity():
    t = np.linspace(0.5, 4.5, 9)
    assert np.all(drift.logit_warp(t, 1.0, 5) > t)    # accelerated
    assert np.all(drift.logit_warp(t, -1.0, 5) < t)   # decelerated
    grid = np.linspace(0.0, 5.0, 21)
    for p in (-2.0, 1.5):
        assert np.all(np.diff(drift.logit_warp(grid, p, 5)) > 0.0)


def test_logit_warp_inverse_is_negated_p():
    # The log-odds shift is a group: warping by p then by -p is the
    # identity, the symmetry the family is chosen for.
    t = np.linspace(0.25, 4.75, 13)
    back = drift.logit_warp(drift.logit_warp(t, 1.3, 5), -1.3, 5)
    np.testing.assert_allclose(back, t, rtol=1e-12)


def test_logit_warp_hand_computed():
    # s = 1/2, p = ln 3: w = 3*(1/2) / (1 + 2*(1/2)) = 3/4.
    assert drift.logit_warp(2.0, np.log(3.0), 4) == pytest.approx(3.0)


def test_drifted_ratios_logit_family():
    np.testing.assert_array_equal(
        drift.drifted_ratios(F, 0.0, family="logit"), F)
    for p in (-1.5, 0.7, 2.0):
        drifted = drift.drifted_ratios(F, p, family="logit")
        assert np.prod(drifted) == pytest.approx(np.prod(F), rel=1e-12)


PAID_LIKE = np.array([1.6, 1.25, 1.1, 1.05, 1.02, 1.01])


@pytest.mark.parametrize("months", [-3.0, 2.0, 4.0])
def test_declared_drift_hits_the_stated_months(months):
    d = drift.declared_drift(PAID_LIKE, months)
    drifted = drift.drifted_ratios(PAID_LIKE, d, family="logit")
    delta = 12.0 * (penalties.mean_settlement_time(drifted)
                    - penalties.mean_settlement_time(PAID_LIKE))
    assert delta == pytest.approx(months, abs=1e-6)
    # Lengthening is deceleration (d < 0), shortening acceleration (d > 0).
    assert np.sign(d) == -np.sign(months)


def test_declared_drift_zero_months_is_identity():
    assert drift.declared_drift(PAID_LIKE, 0.0) == 0.0
    assert drift.declared_drift(PAID_LIKE, 0.0, family="power") == 1.0


def test_declared_drift_unreachable_raises():
    with pytest.raises(ValueError, match="not reachable"):
        drift.declared_drift(PAID_LIKE, 600.0)
