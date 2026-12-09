import numpy as np
import pytest

from chainladder.estimators import vwa_factors
from chainladder.triangle import Triangle
from supervisedcl import objective, penalties, weights


def test_zero_alphas_reproduce_fbar_for_general_weights(tiny):
    for rho, gamma in [(1.0, 1.0), (0.5, 1.0), (0.9, 0.0), (0.7, 2.0)]:
        obs = weights.dev_observations(tiny)
        w = weights.weight_arrays(obs, rho, gamma)
        np.testing.assert_allclose(
            objective.solve_core(tiny, rho=rho, gamma=gamma),
            weights.fbar(obs, w), rtol=1e-12)


def test_vwa_corner_on_committed_triangle(committed):
    np.testing.assert_allclose(
        objective.solve_core(committed), vwa_factors(committed), rtol=1e-10)


def test_credibility_blend(tiny):
    fdot = np.array([2.0, 1.3, 1.05])
    obs = weights.dev_observations(tiny)
    fb = weights.fbar(obs, weights.weight_arrays(obs, 1.0, 1.0))
    for alpha in (0.5, 1.0, 4.0):
        np.testing.assert_allclose(
            objective.solve_core(tiny, alpha_ref=alpha, reference=fdot),
            (fb + alpha * fdot) / (1.0 + alpha), rtol=1e-12)


def test_large_smoothness_drives_second_differences_to_zero(committed):
    unpenalised = objective.solve_core(committed)
    smoothed = objective.solve_core(committed, alpha_smooth=1e10)
    D = weights.second_difference(unpenalised.size)
    assert np.abs(D @ smoothed).max() < 1e-3 * np.abs(D @ unpenalised).max()


def test_accepts_prepared_observations(tiny):
    obs = weights.dev_observations(tiny)
    np.testing.assert_allclose(objective.solve_core(obs), objective.solve_core(tiny))


def test_alpha_ref_without_reference_raises(tiny):
    with pytest.raises(ValueError):
        objective.solve_core(tiny, alpha_ref=0.5)


def test_short_reference_raises(tiny):
    with pytest.raises(ValueError):
        objective.solve_core(tiny, alpha_ref=0.5, reference=np.array([2.0, 1.3]))


def test_long_reference_is_sliced(tiny):
    fdot = np.array([2.0, 1.3, 1.05, 1.01])
    result = objective.solve_core(tiny, alpha_ref=1.0, reference=fdot)
    assert result.size == 3


def test_negative_alpha_raises(tiny):
    with pytest.raises(ValueError):
        objective.solve_core(tiny, alpha_smooth=-1.0)


def test_empty_development_period_raises():
    tri = Triangle(observed=[(0, [0.0, 0.0, 1.0]), (1, [1.0, 2.0])])
    with pytest.raises(ValueError, match="development period 1"):
        objective.solve_core(tri)


SETTINGS = dict(rho=0.9, gamma=1.5, alpha_ref=0.7, alpha_smooth=3.0,
                reference=np.array([2.0, 1.3, 1.05]))


def test_closed_form_minimises_the_full_objective(tiny):
    fitted = objective.solve_core(tiny, **SETTINGS)
    at_minimum = objective.objective_value(tiny, fitted, **SETTINGS)
    rng = np.random.default_rng(0)
    perturbations = (
        [rng.normal(0.0, 1e-3, fitted.size) for _ in range(20)]     # local
        + [rng.normal(0.0, 0.5, fitted.size) for _ in range(20)]    # far afield
        + [eps * unit for eps in (1e-4, -1e-4, 0.1, -0.1)
           for unit in np.eye(fitted.size)]                          # per coordinate
    )
    for delta in perturbations:
        assert objective.objective_value(tiny, fitted + delta, **SETTINGS) > at_minimum


def test_gradient_of_full_objective_vanishes_at_the_closed_form(tiny):
    fitted = objective.solve_core(tiny, **SETTINGS)
    eps = 1e-6
    for j in range(fitted.size):
        up, down = fitted.copy(), fitted.copy()
        up[j] += eps
        down[j] -= eps
        derivative = (objective.objective_value(tiny, up, **SETTINGS)
                      - objective.objective_value(tiny, down, **SETTINGS)) / (2.0 * eps)
        # scale-free check: the slope is negligible against the local curvature
        curvature = (objective.objective_value(tiny, up, **SETTINGS)
                     + objective.objective_value(tiny, down, **SETTINGS)
                     - 2.0 * objective.objective_value(tiny, fitted, **SETTINGS)) / eps ** 2
        assert abs(derivative) < 1e-4 * curvature * max(abs(fitted[j]), 1.0)


def test_closed_form_minimum_on_the_committed_triangle(committed):
    fitted = objective.solve_core(committed, rho=0.98, gamma=1.0, alpha_smooth=10.0)
    at_minimum = objective.objective_value(committed, fitted, rho=0.98, gamma=1.0,
                                           alpha_smooth=10.0)
    rng = np.random.default_rng(1)
    for _ in range(5):
        delta = rng.normal(0.0, 1e-3, fitted.size)
        perturbed = objective.objective_value(committed, fitted + delta, rho=0.98,
                                              gamma=1.0, alpha_smooth=10.0)
        assert perturbed > at_minimum


def test_full_and_compressed_losses_differ_by_a_constant(tiny):
    # Appendix A: sum_ij w_ij (f_ij - f_j)^2 and sum_j W_j (f_j - fbar_j)^2
    # differ only by a term free of f, so they share the same minimiser.
    obs = weights.dev_observations(tiny)
    w = weights.weight_arrays(obs, 0.8, 1.0)
    W, fb = weights.totals(w), weights.fbar(obs, w)

    def compressed(f):
        return float((f - fb) @ (W * (f - fb)))

    rng = np.random.default_rng(2)
    f1 = fb + rng.normal(0.0, 0.2, 3)
    f2 = fb + rng.normal(0.0, 0.2, 3)
    gap1 = objective.objective_value(tiny, f1, rho=0.8) - compressed(f1)
    gap2 = objective.objective_value(tiny, f2, rho=0.8) - compressed(f2)
    assert gap1 == pytest.approx(gap2, rel=1e-12)


def test_minimise_with_zero_shift_matches_solve_core(tiny):
    fdot = np.array([2.0, 1.3, 1.05])
    core = objective.solve_core(tiny, rho=0.9, alpha_ref=0.5, alpha_smooth=2.0,
                                reference=fdot)
    numeric = objective.minimise(tiny, rho=0.9, alpha_ref=0.5, alpha_smooth=2.0,
                                 alpha_shift=0.0, reference=fdot)
    np.testing.assert_allclose(numeric, core, rtol=1e-8)


def test_shift_sign_moves_the_slope(tiny):
    base = penalties.truncated_slope(objective.solve_core(tiny))
    earlier = penalties.truncated_slope(objective.minimise(tiny, alpha_shift=1e4))
    later = penalties.truncated_slope(objective.minimise(tiny, alpha_shift=-1e4))
    assert earlier < base < later


def test_minimise_result_is_a_local_minimum_of_the_full_objective(tiny):
    shift_settings = dict(rho=0.95, gamma=1.0, alpha_smooth=1.0, alpha_shift=2e3)
    fitted = objective.minimise(tiny, **shift_settings)
    at_minimum = objective.objective_value(tiny, fitted, **shift_settings)
    rng = np.random.default_rng(3)
    slack = 1e-9 * abs(at_minimum)  # the optimiser stops within a tolerance
    for _ in range(20):
        delta = rng.normal(0.0, 1e-3, fitted.size)
        perturbed = objective.objective_value(tiny, fitted + delta, **shift_settings)
        assert perturbed >= at_minimum - slack
