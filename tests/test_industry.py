import json

import numpy as np
import pytest

from triangledata import industry


def _write(folder, class_id, paid, incurred, premium, future_paid=None):
    payload = {
        "ClassId": class_id,
        "ClassDataType": folder.name,
        "PaidTriangle": {"TriangleValues": [[y, v] for y, v in paid.items()]},
        "ReportedIncurredTriangle": {"TriangleValues": [[y, v] for y, v in incurred.items()]},
        "FuturePaid": [[y, (future_paid or {}).get(y, [])] for y in paid],
        "FutureReportedIncurred": [[y, []] for y in paid],
        "EarnedPremium": [[y, premium[y]] for y in paid],
    }
    (folder / f"{class_id}.json").write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def two_company_root(tmp_path):
    folder = tmp_path / "comauto_pos_98-07"
    folder.mkdir(parents=True)
    # company 1 is the one under study and must be excluded
    _write(folder, 1, {1998: [1000.0, 9000.0]}, {1998: [1.0, 1.0]}, {1998: 1.0})
    _write(folder, 2, {1998: [10.0, 20.0]}, {1998: [40.0, 50.0]}, {1998: 100.0})
    _write(folder, 3, {1998: [30.0, 60.0]}, {1998: [60.0, 70.0]}, {1998: 200.0})
    return tmp_path


def test_excluded_company_does_not_contribute(two_company_root):
    marks = industry.benchmarks(two_company_root, "comauto", exclude=1)
    # companies 2 and 3 only: (20 + 60) / (10 + 30) = 2.0
    np.testing.assert_allclose(marks.reference_paid, [2.0])


def test_reference_pattern_ignores_the_incurred_and_premium_blocks(tmp_path):
    """The pattern is built from paid triangles alone.

    The extracts carry incurred and premium blocks beside the paid ones, and
    the reference penalty has no business reading either. Two roots with
    identical paid triangles and wildly different companions must give the
    same pattern - which a implementation that quietly consulted them could
    not do.
    """
    paid = {1998: [10.0, 20.0]}

    def build(name, incurred, premium):
        folder = tmp_path / name / "comauto_pos_98-07"
        folder.mkdir(parents=True)
        _write(folder, 2, paid, incurred, premium)
        _write(folder, 3, {1998: [30.0, 60.0]}, incurred, premium)
        return industry.benchmarks(tmp_path / name, "comauto", exclude=999)

    plain = build("plain", {1998: [40.0, 50.0]}, {1998: 100.0})
    absurd = build("absurd", {1998: [-9e9, 7e9]}, {1998: 1e-9})
    np.testing.assert_allclose(plain.reference_paid, absurd.reference_paid)
    # and the value is the paid-only aggregate: (20 + 60) / (10 + 30)
    np.testing.assert_allclose(plain.reference_paid, [2.0])


def test_future_blocks_are_never_read(two_company_root):
    """A benchmark informed by post-valuation run-off would be an anachronism."""
    folder = two_company_root / "comauto_pos_98-07"
    _write(folder, 4, {1998: [10.0, 20.0]}, {1998: [40.0, 50.0]}, {1998: 100.0},
           future_paid={1998: [1e9]})
    with_future = industry.benchmarks(two_company_root, "comauto", exclude=1)
    # the enormous future value must not move any benchmark
    assert np.isfinite(with_future.reference_paid).all()
    assert with_future.reference_paid.max() < 10.0


def test_real_othliab_benchmark_is_heavier_than_company_6947(schedule_p_root):
    from triangledata import candidates, schedulep
    marks = industry.benchmarks(schedule_p_root, "othliab", exclude=6947)
    assert marks.reference_paid.size == 9
    assert marks.reference_paid[0] == pytest.approx(3.4168, abs=5e-4)
    # the whole line develops far more slowly than the worked company
    paid, _ = schedulep.load(schedule_p_root, "othliab", 6947)
    assert marks.reference_paid[0] > 2 * candidates.vw_ratios(paid)[0]


def test_zero_cells_are_excluded_from_ratio_calculations(tmp_path):
    """Zero cumulative claims are excluded per dataset-selection.tex:3.

    When a company has a zero value at a development period, that transition
    is not included in the ratio numerator or denominator, rather than
    computing (future_nonzero + other_future) / (0 + other_prior).
    This pins the documented behavior against the superseded ratio-of-sums
    approach used in vwa_ratio_of_sums_factors.
    """
    folder = tmp_path / "comauto_pos_98-07"
    folder.mkdir(parents=True)
    # company A: has zero at dev 0, contributes non-zero at dev 1
    _write(folder, 1, {1998: [0.0, 10.0]}, {1998: [1.0, 1.0]}, {1998: 1.0})
    # company B: normal progression
    _write(folder, 2, {1998: [20.0, 30.0]}, {1998: [40.0, 50.0]}, {1998: 100.0})
    marks = industry.benchmarks(tmp_path, "comauto", exclude=999)
    # Only company B contributes to the ratio: 30 / 20 = 1.5
    # (The superseded approach would give (10 + 30) / (0 + 20) = 2.0)
    np.testing.assert_allclose(marks.reference_paid, [1.5])


def test_all_zero_development_period_gives_unity_ratio(tmp_path):
    """When all companies have zero at a development period, ratio is 1.0.

    This is the documented fallback per dataset-selection.tex:3, which states
    'where every observation in a development period was zero, a development
    ratio of one was used.'
    """
    folder = tmp_path / "comauto_pos_98-07"
    folder.mkdir(parents=True)
    # both companies have zero at dev 0, non-zero at dev 1
    _write(folder, 1, {1998: [0.0, 10.0]}, {1998: [1.0, 1.0]}, {1998: 1.0})
    _write(folder, 2, {1998: [0.0, 20.0]}, {1998: [40.0, 50.0]}, {1998: 100.0})
    marks = industry.benchmarks(tmp_path, "comauto", exclude=999)
    # All companies have zero preceding value, so ratio defaults to 1.0
    np.testing.assert_allclose(marks.reference_paid, [1.0])


def test_incurred_pattern_aggregates_the_incurred_blocks(two_company_root):
    marks = industry.benchmarks(two_company_root, "comauto", exclude=1)
    # companies 2 and 3 only: (50 + 70) / (40 + 60) = 1.2
    np.testing.assert_allclose(marks.reference_incurred, [1.2])


def test_combine_matches_benchmarks_for_every_exclusion(two_company_root):
    contribs = industry.contributions(two_company_root, "comauto")
    assert sorted(c.class_id for c in contribs) == [1, 2, 3]
    for exclude in (1, 2, 3):
        direct = industry.benchmarks(two_company_root, "comauto", exclude=exclude)
        combined = industry.combine(contribs, exclude=exclude)
        np.testing.assert_allclose(combined.reference_paid, direct.reference_paid)
        np.testing.assert_allclose(combined.reference_incurred,
                                   direct.reference_incurred)


def test_combine_excluding_everything_raises(two_company_root):
    contribs = industry.contributions(two_company_root, "comauto")
    only_one = [c for c in contribs if c.class_id == 2]
    with pytest.raises(ValueError):
        industry.combine(only_one, exclude=2)




def _contribution(class_id, first_num, first_den):
    zeros = np.zeros(2)
    return industry.Contribution(
        class_id=class_id, paid_numerator=zeros, paid_denominator=zeros,
        incurred_numerator=np.array([first_num, 1.0]),
        incurred_denominator=np.array([first_den, 1.0]))


def test_fast_reporters_are_the_half_at_or_below_the_median():
    contribs = [_contribution(1, 120.0, 100.0), _contribution(2, 200.0, 100.0),
                _contribution(3, 140.0, 100.0), _contribution(4, 300.0, 100.0),
                _contribution(5, 110.0, 100.0), _contribution(6, 5.0, 0.0)]
    # 5 is the target and left out; 6 has no first-development volume;
    # 4 is not eligible. The median of 1.2, 2.0 and 1.4 is 1.4.
    assert industry.select_fast_reporters(
        contribs, eligible={1, 2, 3, 5, 6}, exclude=5) == [1, 3]


def test_peer_contributions_use_calendar_cutoff(tmp_path):
    folder = tmp_path / "comauto_pos_98-07"
    folder.mkdir()

    def reference(later, cutoff):
        rows = {1998: [10, 15, 20, later], 1999: [20, 40, later],
                2000: [100, later], 2001: [later]}
        _write(folder, 2, rows, rows, dict.fromkeys(rows, 1))
        contribs = industry.contributions(tmp_path, "comauto", cutoff=cutoff)
        return industry.combine(contribs, exclude=1).reference_incurred

    expected = [(15 + 40) / (10 + 20), 20 / 15]
    np.testing.assert_allclose(reference(200, 2000), expected)
    np.testing.assert_array_equal(reference(200, 2000), reference(20000, 2000))
    assert reference(200, 2001)[0] != reference(20000, 2001)[0]
