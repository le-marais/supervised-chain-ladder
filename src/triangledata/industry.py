"""The declared reference pattern, aggregated over the other companies in a line.

This is the external benchmark the reference penalty shapes the fit towards:
the volume-weighted development pattern of every other company writing the
same line of business. The same aggregation is applied to the incurred triangles, giving ``reference_incurred`` beside ``reference_paid``.

**It reads observed upper triangles only.** The extracts also carry each
company's post-valuation development in ``FuturePaid`` / ``FutureIncurred``,
and using it here would mean informing a 2007 valuation with 2008 to 2017
run-off - an anachronism no actuary could have had. This module therefore
never touches a ``Future*`` block, and a test asserts it.

``reference_paid`` holds development ratios and has length ``n_dev - 1``, so
element ``j`` is the ratio from development ``j`` to ``j + 1``.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from triangledata.schedulep import INCURRED_KEY, LINE_FOLDERS


@dataclass(frozen=True)
class Benchmarks:
    """External benchmarks, computed at the shared valuation date."""

    reference_paid: np.ndarray
    reference_incurred: np.ndarray


@dataclass(frozen=True)
class Contribution:
    """One company's numerator/denominator sums, for leave-one-out combining."""

    class_id: int
    paid_numerator: np.ndarray
    paid_denominator: np.ndarray
    incurred_numerator: np.ndarray
    incurred_denominator: np.ndarray


def _rows(block, cutoff):
    rows = {}
    for year, values in block["TriangleValues"]:
        year = int(year)
        if cutoff is not None:
            values = values[:max(0, cutoff - year + 1)]
        rows[year] = [float(v) for v in values]
    return rows


def _sums(rows, width):
    """Zero-cell-excluding numerator and denominator sums for one triangle."""
    numerator = np.zeros(max(width - 1, 0))
    denominator = np.zeros(max(width - 1, 0))
    for values in rows.values():
        for j in range(len(values) - 1):
            if values[j] != 0.0:
                numerator[j] += values[j + 1]
                denominator[j] += values[j]
    return numerator, denominator


def contributions(root, line, cutoff=None):
    """Per-company aggregation sums for every company in ``line``.

    An optional inclusive calendar-year cutoff applies before aggregation.
    Splitting the aggregation from the combination makes leave-one-out cheap:
    :func:`combine` can drop any company without re-reading every file in the
    line.
    """
    if line not in LINE_FOLDERS:
        raise ValueError(
            f"unknown line {line!r}; known lines are {sorted(LINE_FOLDERS)}")
    folder = Path(root) / LINE_FOLDERS[line]
    paths = sorted(folder.glob("*.json"))
    if not paths:
        raise ValueError(f"no datasets under {folder}")

    loaded = []
    width = 0
    for path in paths:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        paid = _rows(data["PaidTriangle"], cutoff)
        incurred = _rows(data[INCURRED_KEY], cutoff)
        loaded.append((int(data["ClassId"]), paid, incurred))
        width = max(width, max(len(v) for v in paid.values()),
                    max(len(v) for v in incurred.values()))

    out = []
    for class_id, paid, incurred in loaded:
        p_num, p_den = _sums(paid, width)
        i_num, i_den = _sums(incurred, width)
        out.append(Contribution(
            class_id=class_id,
            paid_numerator=p_num, paid_denominator=p_den,
            incurred_numerator=i_num, incurred_denominator=i_den))
    return out


def _ratio(numerator, denominator):
    return np.where(
        denominator > 0.0,
        numerator / np.where(denominator == 0.0, 1.0, denominator),
        1.0)


def combine(contribs, exclude):
    """Aggregate every contribution except ``exclude`` into Benchmarks."""
    kept = [c for c in contribs if c.class_id != exclude]
    if not kept:
        raise ValueError("every contribution was excluded")
    return Benchmarks(
        reference_paid=_ratio(sum(c.paid_numerator for c in kept),
                              sum(c.paid_denominator for c in kept)),
        reference_incurred=_ratio(sum(c.incurred_numerator for c in kept),
                                  sum(c.incurred_denominator for c in kept)))


def first_incurred_ratio(contribution):
    """A company's own volume-weighted incurred ratio from development 1 to 2,
    from its observed upper triangle; NaN where it has no volume there."""
    denominator = contribution.incurred_denominator[0]
    if denominator <= 0.0:
        return float("nan")
    return float(contribution.incurred_numerator[0] / denominator)


def select_fast_reporters(contribs, eligible, exclude):
    """The faster-reporting half of ``eligible``, ``exclude`` left out.

    The declared reference screen of the worked example: the companies whose
    own first incurred development ratio is at or below the median of the
    eligible companies. The cut-off is the line's own median, not a value
    chosen with the target in view, and the target's triangle is never read.
    """
    ratios = {c.class_id: first_incurred_ratio(c) for c in contribs
              if c.class_id in eligible and c.class_id != exclude}
    ratios = {k: v for k, v in ratios.items() if np.isfinite(v)}
    if not ratios:
        raise ValueError("no eligible company has first-development volume")
    cut = float(np.median(list(ratios.values())))
    return sorted(k for k, v in ratios.items() if v <= cut)


def benchmarks(root, line, exclude):
    """Aggregate every company in ``line`` except ``exclude``.

    Zero cells are excluded from the development ratio calculation: where a
    company has a zero cumulative value at a development period, that
    transition enters neither the numerator nor the denominator. Where every
    company is zero at a development period, the ratio defaults to 1.0. This
    is deliberately *not* a ratio of column sums, which would keep the
    transition out of a zero cell in the numerator alone.
    """
    return combine(contributions(root, line), exclude)
