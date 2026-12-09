import numpy as np
import pytest

from supervisedcl import training, objective


def test_truncate_drops_diagonals(tiny):
    t1 = training.truncate(tiny, 1)
    assert dict(t1.observed) == {
        0: [100.0, 200.0, 260.0], 1: [80.0, 168.0], 2: [120.0]}
    assert t1.future == []
    t2 = training.truncate(tiny, 2)
    assert dict(t2.observed) == {0: [100.0, 200.0], 1: [80.0]}


def test_truncate_zero_is_identity(tiny):
    assert dict(training.truncate(tiny, 0).observed) == dict(tiny.observed)


def test_holdout_ratios_k1(tiny):
    held = training.holdout_ratios(tiny, k=1)
    assert sorted(held) == sorted([
        (2, 286.0 / 260.0, 260.0),
        (1, 1.25, 168.0),
        (0, 1.8, 120.0),
    ])


def test_holdout_ratios_k2(tiny):
    held = training.holdout_ratios(tiny, k=2)
    assert sorted(j for j, _, _ in held) == [0, 0, 1, 1, 2]


def test_holdout_ratios_second_split(tiny):
    held = training.holdout_ratios(tiny, k=1, s=1)
    assert sorted(held) == sorted([(1, 1.3, 200.0), (0, 2.1, 80.0)])


def test_projection_score_one_step_standardised_residuals(tiny):
    # Targets at drop=1: the newest diagonal's three transitions, each a
    # classical one-step standardised residual from its actual predecessor,
    # with variance sigma_j^2 * predecessor. The two-factor fit leaves the
    # dev-2 transition beyond reach.
    targets = training.projection_targets(tiny, 1)
    fitted = np.array([2.0, 1.3])
    sigma = np.array([1.0, 2.0])
    row1 = (210.0 - 168.0 * 1.3) ** 2 / (4.0 * 168.0)
    row2 = (216.0 - 120.0 * 2.0) ** 2 / (1.0 * 120.0)
    expected = (row1 + row2) / 2
    assert training.projection_score(targets, fitted, sigma) == pytest.approx(expected)


def test_projection_score_teacher_forces_actual_predecessors(tiny):
    # At drop=2 every observed transition ahead of the reduced valuation is
    # scored one step from its ACTUAL predecessor - including row 1's second
    # transition (predecessor 168, itself held out) and row 2's transition
    # (whose row had not incepted at the reduced valuation). Row 0's dev-2
    # transition lies beyond the two-factor fit's reach and stays unscored.
    targets = training.projection_targets(tiny, 2)
    fitted = np.array([2.0, 1.3])
    sigma = np.array([1.0, 2.0])
    terms = [
        (260.0 - 200.0 * 1.3) ** 2 / (4.0 * 200.0),
        (168.0 - 80.0 * 2.0) ** 2 / (1.0 * 80.0),
        (210.0 - 168.0 * 1.3) ** 2 / (4.0 * 168.0),
        (216.0 - 120.0 * 2.0) ** 2 / (1.0 * 120.0),
    ]
    expected = sum(terms) / len(terms)
    assert training.projection_score(targets, fitted, sigma) == pytest.approx(expected)


def test_standardising_sigmas_loglinear_fit_and_extrapolation(tiny):
    # tiny has two estimable periods, so the dof-weighted line passes
    # through both raw estimates exactly and the third value is the
    # geometric extrapolation of the fitted exponential decay.
    from supervisedcl import weights

    obs = weights.dev_observations(tiny)
    baseline = objective.solve_core(tiny)
    raw = []
    for j in (0, 1):
        dof = obs[j].ratios.size - 1
        raw.append(np.sqrt(float(
            (obs[j].volumes * (obs[j].ratios - baseline[j]) ** 2).sum() / dof)))
    sigma = training.standardising_sigmas(tiny)
    np.testing.assert_allclose(sigma[:2], raw, rtol=1e-10)
    assert sigma[2] == pytest.approx(raw[1] ** 2 / raw[0])


def test_standardising_sigmas_constant_with_one_estimable_period(tiny):
    from chainladder.triangle import Triangle

    two_col = Triangle(observed=[(0, [100.0, 200.0, 260.0]),
                                 (1, [80.0, 168.0])], future=[])
    # dev 0 has two ratios (2.0, 2.1) against the VWCL 368/180; dev 1 has one.
    sigma = training.standardising_sigmas(two_col)
    f0 = 368.0 / 180.0
    s2 = 100.0 * (2.0 - f0) ** 2 + 80.0 * (2.1 - f0) ** 2
    np.testing.assert_allclose(sigma, [np.sqrt(s2)] * 2)


def test_standardising_sigmas_smooth_over_a_zero_variance_period(tiny):
    # Dev 1 develops by exactly 1.3 in both rows, so its raw estimate is
    # zero - the fully-run-off degeneracy. The zero drops out of the
    # log-linear fit and the fitted curve stays strictly positive, so such
    # classes score without any further convention.
    from chainladder.triangle import Triangle

    run_off = Triangle(observed=[
        (0, [100.0, 200.0, 260.0, 286.0]),
        (1, [80.0, 168.0, 218.4]),
        (2, [120.0, 216.0]),
        (3, [90.0]),
    ], future=[])
    sigma = training.standardising_sigmas(run_off)
    assert sigma.shape == (3,)
    assert np.all(sigma > 0.0)


def test_split_score_uses_the_full_triangle_standardising_variances(tiny):
    sigma = training.standardising_sigmas(tiny)
    fitted = np.array([2.0, 1.3])
    expected = training.projection_score(
        training.projection_targets(tiny, 1), fitted, sigma)
    assert training.split_score(tiny, fitted, k=1) == pytest.approx(expected)


def test_split_score_raises_when_nothing_scorable(tiny):
    with pytest.raises(ValueError):
        training.split_score(tiny, np.array([]), k=1)


def test_grid_search_scores_match_a_manual_loop(tiny):
    fdot = np.array([2.0, 1.3, 1.05])
    triangle = _five_origin()
    records = training.grid_search(
        triangle, fdot, rhos=[1.0], gammas=[1.0],
        alpha_refs=[0.0, 1.0], alpha_smooths=[0.0], k=1, n_splits=2)
    assert len(records) == 2
    for record in records:
        manual = []
        for s in range(2):
            fitted = objective.solve_core(
                training.truncate(triangle, s + 1),
                alpha_ref=record["alpha_ref"], reference=fdot)
            manual.append(training.split_score(triangle, fitted, k=1, s=s))
        assert record["score"] == pytest.approx(float(np.mean(manual)))


def _five_origin():
    """Five origins, so two roll-back splits both leave a sigma estimable
    (the deeper split trains on three diagonals, like the real protocol's
    deepest split)."""
    from chainladder.triangle import Triangle

    return Triangle(observed=[
        (0, [100.0, 200.0, 260.0, 286.0, 300.0]),
        (1, [80.0, 168.0, 210.0, 220.0]),
        (2, [120.0, 216.0, 240.0]),
        (3, [90.0, 180.0]),
        (4, [70.0]),
    ], future=[])


def test_combine_scores_is_the_decayed_average():
    scores = [1.0, 2.0, 4.0]
    expected = (1.0 + 0.5 * 2.0 + 0.25 * 4.0) / (1.0 + 0.5 + 0.25)
    assert training.combine_scores(scores, 0.5) == pytest.approx(expected)


def test_combine_scores_decay_one_is_the_plain_mean():
    assert training.combine_scores([1.0, 2.0, 4.0], 1.0) == pytest.approx(7.0 / 3.0)


def test_combine_scores_rejects_bad_decay():
    for decay in (0.0, -0.5, 1.5):
        with pytest.raises(ValueError):
            training.combine_scores([1.0], decay)


def test_grid_search_applies_the_score_decay(tiny):
    fdot = np.array([2.0, 1.3, 1.05, 1.02])
    triangle = _five_origin()
    records = training.grid_search(
        triangle, fdot, rhos=[1.0], gammas=[1.0],
        alpha_refs=[1.0], alpha_smooths=[0.0], k=1, n_splits=2,
        score_decay=0.7)
    manual = []
    for s in range(2):
        fitted = objective.solve_core(
            training.truncate(triangle, s + 1), alpha_ref=1.0, reference=fdot)
        manual.append(training.split_score(triangle, fitted, k=1, s=s))
    expected = (manual[0] + 0.7 * manual[1]) / 1.7
    assert records[0]["score"] == pytest.approx(expected)


def test_scores_round_trip_and_selection(tmp_path):
    records = [
        {"rho": 1.0, "gamma": 2.0, "alpha_ref": 0.5, "alpha_smooth": 0.0,
         "score": 1.25},
        {"rho": 0.9, "gamma": 1.0, "alpha_ref": 0.0, "alpha_smooth": 10.0,
         "score": 0.75},
    ]
    path = tmp_path / "grid-scores.csv"
    training.write_scores(records, path, provenance="test run")
    assert training.read_scores(path) == records
    assert training.select_hyperparameters(records) == records[1]
