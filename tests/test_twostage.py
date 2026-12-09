import numpy as np
import pytest

from supervisedcl import drift, objective, twostage, training
from triangledata import companion, industry, schedulep

RHOS = (0.9, 0.95)
ALPHAS = (0.02, 0.1, 10.0)


@pytest.fixture(scope="module")
def dataset(schedule_p_root):
    paid, incurred = schedulep.load(schedule_p_root, "othliab", 6947)
    marks = industry.benchmarks(schedule_p_root, "othliab", 6947)
    return paid, incurred, marks


def line_reference_at(root):
    def reference_at(year):
        contributions = industry.contributions(root, "othliab", cutoff=year)
        return industry.combine(contributions, exclude=6947).reference_incurred
    return reference_at


def test_stage_one_shape_and_baseline(dataset):
    _, incurred, marks = dataset
    result = twostage.stage_one(incurred, marks.reference_incurred,
                                rhos=RHOS, alphas=ALPHAS, k=2)
    assert len(result["records"]) == len(RHOS) * len(ALPHAS) ** 2
    neutral_score = training.grid_search(
        incurred, marks.reference_incurred, [1.0], [1.0], [0.0], [0.0],
        k=2, n_splits=1)[0]["score"]
    assert result["baseline_score"] == neutral_score
    assert result["best"]["score"] <= result["baseline_score"]
    assert result["oos_improvement"] == pytest.approx(
        1.0 - result["best"]["score"] / result["baseline_score"])
    assert np.isfinite(result["baseline_error"])
    assert np.isfinite(result["trained_error"])
    assert result["fitted"].shape == result["baseline_fitted"].shape


def test_stage_two_rows(dataset, schedule_p_root):
    paid, incurred, marks = dataset
    one = twostage.stage_one(incurred, marks.reference_incurred,
                             rhos=RHOS, alphas=ALPHAS, k=2)
    two = twostage.stage_two(paid, incurred, one, line_reference_at(schedule_p_root),
                             rhos=RHOS, alphas=ALPHAS, k=2)
    assert set(two["rows"]) == {"baseline", "trained"}
    for row in two["rows"].values():
        assert np.isfinite(row["reserve"]) and np.isfinite(row["error"])
    # the paid loop sweeps the same grid as stage one, against the companion
    assert len(two["records"]) == len(RHOS) * len(ALPHAS) ** 2
    assert two["fitted"]["baseline"].shape == two["fitted"]["trained"].shape
    assert two["fdot"].size == 9




@pytest.fixture(scope="module")
def worked(schedule_p_root):
    """The worked example's own dataset, on which the declared shift is quoted."""
    return schedulep.load(schedule_p_root, "othliab", 6947)


def test_declared_drift_zero_months_is_the_trained_fit(dataset, schedule_p_root):
    paid, incurred, marks = dataset
    one = twostage.stage_one(incurred, marks.reference_incurred,
                             rhos=RHOS, alphas=ALPHAS, k=2)
    two = twostage.stage_two(paid, incurred, one, line_reference_at(schedule_p_root),
                             rhos=RHOS, alphas=ALPHAS, k=2)
    declared = twostage.declared_drift(paid, two["fitted"]["trained"], 0.0)
    assert declared["d"] == 0.0
    np.testing.assert_array_equal(declared["fitted"], two["fitted"]["trained"])
    assert declared["delta_months"] == pytest.approx(0.0, abs=1e-9)
    assert declared["row"]["reserve"] == pytest.approx(
        two["rows"]["trained"]["reserve"])


def test_declared_drift_lengthens_and_raises_reserve(worked):
    paid, incurred = worked
    # The worked example's own trained weights and reference construction.
    fitted_incurred = np.array([0.83, 0.90, 0.96, 0.98, 0.99, 0.99, 1.0, 1.0, 1.0])
    from triangledata import companion
    from supervisedcl import objective
    fdot = companion.companion_reference(paid, incurred, fitted_incurred)
    trained = objective.solve_core(paid, rho=1.0, gamma=1.0, alpha_ref=0.593,
                                   alpha_smooth=0.593, reference=fdot)
    declared = twostage.declared_drift(paid, trained, 4.0)
    # Lengthening settlement is a deceleration: negative d, the mean
    # settlement time moved by exactly the declared months, a smaller first
    # ratio (less developed early) and a higher booked reserve; the total
    # development the pattern reaches is unchanged by construction.
    assert declared["d"] < 0.0
    assert declared["delta_months"] == pytest.approx(4.0, abs=1e-6)
    assert declared["fitted"][0] < trained[0]
    assert declared["row"]["reserve"] > sum(
        __import__("supervisedcl.reserves", fromlist=["x"]).reserves(
            paid, trained).values())
    assert np.prod(declared["fitted"]) == pytest.approx(np.prod(trained))
    np.testing.assert_allclose(
        declared["fitted"],
        drift.drifted_ratios(trained, declared["d"], family="logit"))


def test_paid_candidates_use_the_dated_companion_at_every_split(worked):
    paid, incurred = worked
    selected = dict(rho=0.5, gamma=1.0, alpha_ref=5.68, alpha_smooth=1.84)
    # Distinct benchmark at each date makes a stale or misaligned reference visible.
    def peer_reference(year):
        return np.full(year - 1998, 1 + (year - 1998) / 100)

    final = objective.solve_core(incurred, reference=peer_reference(2007), **selected)
    one = {"fitted": final, "best": selected}
    calls = []

    def reference_at(year):
        calls.append(year)
        return peer_reference(year)

    two = twostage.stage_two(paid, incurred, one, reference_at, [1.0], [0, 1],
                             k=1, n_splits=7, score_decay=0.9)
    assert calls == list(range(2006, 1999, -1))
    np.testing.assert_array_equal(two["fdot"], companion.companion_reference(paid, incurred, final))
    for record in two["records"]:
        scores = []
        for drop, year in enumerate(calls, start=1):
            p, i = training.truncate(paid, drop), training.truncate(incurred, drop)
            fitted_i = objective.solve_core(i, reference=peer_reference(year), **selected)
            raw_i, raw_p = objective.solve_core(i), objective.solve_core(p)
            dated = raw_p * (fitted_i / raw_i)
            np.testing.assert_allclose(companion.companion_reference(p, i, raw_i), raw_p)
            fitted_p = objective.solve_core(p, alpha_ref=record["alpha_ref"],
                                            alpha_smooth=record["alpha_smooth"], reference=dated)
            scores.append(training.split_score(paid, fitted_p, drop))
        assert record["score"] == pytest.approx(training.combine_scores(scores, 0.9))
    baseline = training.grid_search(paid, two["fdot"], [1], [1], [0], [0], 1, 7, 0.9)
    assert two["records"][0]["score"] == baseline[0]["score"]


@pytest.mark.parametrize("changed_measure", ["paid", "incurred"])
def test_later_company_cells_do_not_change_historical_fits(worked, changed_measure, monkeypatch):
    paid, incurred = worked
    cutoff = 2000
    selected = dict(rho=0.5, gamma=1.0, alpha_ref=5.68, alpha_smooth=1.84)
    one = {"best": selected, "fitted": objective.solve_core(incurred)}
    snapshots = []
    score = training.projection_score
    convert = companion.companion_reference

    def capture_companion(p, i, fitted_i):
        ref = convert(p, i, fitted_i)
        if len(ref) == 2:  # The oldest historical split.
            snapshots.extend([fitted_i, ref])
        return ref

    def capture_paid(targets, fitted, sigma):
        snapshots.append(fitted)
        return score(targets, fitted, sigma)

    monkeypatch.setattr(companion, "companion_reference", capture_companion)
    monkeypatch.setattr(training, "projection_score", capture_paid)
    def run(p, i):
        return twostage.stage_two(p, i, one, lambda year: [1.1] * (year - 1998),
                                  [0.5], [1], k=7)["best"]["score"]

    original_score = run(paid, incurred)
    original = snapshots.copy()
    snapshots.clear()
    source = paid if changed_measure == "paid" else incurred
    rows = [(year, [v * 2 if year + j > cutoff else v for j, v in enumerate(row)])
            for year, row in source.observed]
    changed = type(source)(observed=rows, future=source.future)
    new_score = run(changed, incurred) if changed_measure == "paid" else run(paid, changed)
    assert len(snapshots) == len(original) == 3
    for actual, expected in zip(snapshots, original):
        np.testing.assert_array_equal(actual, expected)
    if changed_measure == "paid":
        assert new_score != original_score
    else:
        assert new_score == original_score
