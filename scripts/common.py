"""Shared wiring for the replication scripts.

Importing this module puts src/ and scripts/ on sys.path, parses the raw
Schedule P extract on first use, and centralises the paths and declared
settings every script uses. Scripts import common before anything else.

The paper carries two triangles and the names here keep them apart:

* ``mechanism_triangle`` is the synthetic monthly book, 120 development
  periods. It backs the four penalty-mechanism figures only, where the extra
  resolution is what makes the shapes legible.
* ``worked_dataset`` is the real Schedule P triangle behind every evidential
  claim - the worked example and its validation surface.

The dataset and the hold-out settings are module constants; the values here
are the ones the paper reports.
"""

import functools
import sys
from pathlib import Path

import numpy

REPO = Path(__file__).resolve().parent.parent

for _entry in (REPO / "src", REPO / "scripts"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

IMAGES = REPO / "figures"
RESULTS = REPO / "results"
TRIANGLE = REPO / "data" / "synthetic" / "base-case" / "triangles.csv"
REFERENCE = REPO / "data" / "synthetic" / "reference" / "triangles.csv"
RAW_SCHEDULE_P = REPO / "data" / "schedule-p"
#: The raw CAS extract is parsed into per-company JSON here on first use.
SCHEDULE_P = REPO / "build" / "schedule-p"


def _ensure_processed():
    """Parse the raw Schedule P extract once, into build/schedule-p/."""
    if not SCHEDULE_P.exists():
        from chainladder.rawschedulep import process_raw
        process_raw(RAW_SCHEDULE_P, SCHEDULE_P)


_ensure_processed()

#: The worked example's dataset: othliab, Tennessee Farmers Mutual.
LINE = "othliab"
CLASS_ID = 6947

#: The declared reference screen: the worked company reports fast (its own
#: first incurred ratio sits in the line's fastest third), while the
#: whole-line aggregate is dominated by slow-reporting commercial casualty
#: writers. The reference is therefore the faster-reporting half of the
#: line: the screened other-liability companies whose own first incurred
#: development ratio is at or below the median of those companies. The cut
#: is the line's own median, a declared judgement disclosed as such in the
#: paper. Membership is fixed at the final valuation; the pattern itself is
#: rebuilt at each paid split's date.

#: gamma is declared at the volume-weighted corner (gamma = 1) throughout
#: the example; supervisedcl.twostage fixes it there.

#: The trained recency grid: 0.05 to 0.95 in steps of 0.05, then 0.975,
#: 0.99 and the no-decay corner 1.00 itself, so a selection at the top is
#: a genuine no-decay optimum rather than a capped one. (The unpenalised
#: baseline comparator remains off-grid: it is rho = 1 with both alpha
#: weights at zero, scored separately by the engine.)
RHO_GRID = tuple(round(0.05 + 0.05 * i, 2) for i in range(19)) + (0.975, 0.99, 1.0)

#: The declared prospective adjustment of the worked example: the paid
#: stage's trained fit is re-timed by the pattern drift of the drift
#: section, with the drift strength d solved so the mean settlement time
#: lengthens by this many months. Declared, never trained - the view
#: asserts a future the held-out diagonals cannot contain - and stated in
#: months rather than as a raw d so the size of the view reads directly.
DECLARED_DRIFT_MONTHS = 4.0

#: Hold-out configuration: seven roll-back splits of one annual diagonal
#: each. Split s pretends the valuation date was s diagonals earlier and
#: holds out the single diagonal just behind it; a single diagonal's
#: over-sensitivity is answered by combining the seven splits rather than
#: by widening any one of them. The deepest split still trains on three
#: diagonals, which is as far back as the ten-year triangle allows without
#: the training fit collapsing.
HOLDOUT_K = 1
HOLDOUT_SPLITS = 7

#: The declared decay on the per-split validation scores: split s counts
#: with weight SCORE_RHO ** s, so deeper roll-backs - whose held-out
#: diagonals are older and further from the true valuation date - count
#: less. Declared, never trained, and one constant for every grid
#: candidate, so the combined score stays a single fixed measure.
SCORE_RHO = 0.90

#: The full look-back window the splits sweep: the HOLDOUT_SPAN most recent
#: observed diagonals each appear in some split's validation set. This is
#: the set the figures mark as held out.
HOLDOUT_SPAN = HOLDOUT_K + HOLDOUT_SPLITS - 1

#: The penalty-weight grid: a log range from 0.02 to about 31, deliberately
#: without a zero point - every trained fit carries at least 0.02 of each
#: penalty. The unpenalised comparator is the off-grid neutral baseline.
#: Defined once, because the paper scans both alpha weights on the same
#: log grid.
ALPHA_GRID = tuple(
    float(value) for value in numpy.logspace(
        numpy.log10(0.02), numpy.log10(0.02) + 13 * (1.0 - numpy.log10(0.02)) / 11, 14))


from triangledata import industry as _industry  # noqa: E402
from chainladder.schedulep import load_dataset as _load_dataset  # noqa: E402
from triangledata import candidates as _candidates  # noqa: E402
from triangledata.schedulep import INCURRED_BASIS as _INCURRED_BASIS  # noqa: E402
from triangledata.industry import benchmarks as _benchmarks  # noqa: E402
from triangledata.reference import load_reference_pattern  # noqa: E402
from triangledata.schedulep import LINE_FOLDERS as _LINE_FOLDERS  # noqa: E402
from triangledata.schedulep import load as _load_schedule_p  # noqa: E402
from triangledata.synthetic import annualise, load_triangle  # noqa: E402


def worked_dataset(line=LINE, class_id=CLASS_ID):
    """The worked example's (paid, incurred) triangles, with the real future."""
    return _load_schedule_p(SCHEDULE_P, line, class_id)


def industry_benchmarks(line=LINE, exclude=CLASS_ID):
    """External benchmarks from the other companies' observed upper triangles."""
    return _benchmarks(SCHEDULE_P, line, exclude)


@functools.lru_cache(maxsize=None)
def reference_ids(line=LINE, exclude=CLASS_ID):
    """The declared reference group's class ids: the faster-reporting half of
    the companies in ``line`` that pass the dataset screens, target left out."""
    folder = SCHEDULE_P / _LINE_FOLDERS[line]
    eligible = {
        dataset.class_id for dataset in (
            _load_dataset(path, incurred=_INCURRED_BASIS)
            for path in sorted(folder.glob("*.json")))
        if _candidates.screen(dataset) is None}
    return tuple(_industry.select_fast_reporters(
        _industry.contributions(SCHEDULE_P, line), eligible, exclude))


def reference_benchmarks(line=LINE, exclude=CLASS_ID, cutoff=None):
    """The declared reference group's benchmarks at an optional calendar cutoff."""
    keep = set(reference_ids(line, exclude))
    contribs = [c for c in _industry.contributions(SCHEDULE_P, line, cutoff=cutoff)
                if c.class_id in keep]
    return _industry.combine(contribs, exclude=exclude)


def mechanism_triangle():
    """The synthetic monthly triangle behind the penalty-mechanism figures."""
    return load_triangle(TRIANGLE)


def mechanism_triangle_annual():
    """The same synthetic book aggregated to a 10x10 annual triangle, behind
    the shift and rotation figures, where annual resolution is what makes
    the re-timings legible."""
    return annualise(load_triangle(TRIANGLE))


def mechanism_reference():
    """The declared reference pattern for the mechanism figures."""
    return load_reference_pattern(REFERENCE)


#: Pattern-line colours for the worked-example figures. The scatter behind
#: the lines is the blue accident-year ramp, so every line hue lives on the
#: warm/neutral axis: under red-green colour blindness any hue with blue in
#: it collapses into the ramp (checked pairwise in OKLab under
#: protan/deutan/tritan simulation; every in-figure pair clears the normal
#: floor of 15 and the CVD floor of 8). The VWCL baseline stays
#: figstyle.INK_PRIMARY; "reference" matches figstyle.INK_MUTED.
PATTERN_COLOURS = {
    "reference": "#52514e",   # declared input, drawn dashed
    "trained": "#d55e00",     # the headline fit
    "drifted": "#a50f15",     # the trained fit re-timed, so a darker red
    "declared": "#e69f00",    # stated view, drawn dash-dotted
}


#: Added to a triangle's origin key to get that origin period's own label.
#: synthetic.load_triangle keys rows by a 0-based index, so its accident
#: month is key + 1; the Schedule P extracts key rows by the accident year
#: itself, so theirs is key. Getting this wrong shifts every calendar label
#: by one silently, which is why it is a named argument and not a default
#: anyone can forget.
ORIGIN_INDEXED = 1     # rows keyed 0, 1, 2, ... (the synthetic book)
ORIGIN_LABELLED = 0    # rows keyed 1998, 1999, ... (Schedule P)


def calendar_period_colours(periods):
    """Oldest-light to newest-dark shades for calendar-period scatters.

    Wider span than the sweep default: over ten periods the mid band
    leaves oldest and newest only half the ramp apart, so stretch from
    pale blue to near-navy to keep the ends distinguishable.
    fig:development-ratios sets the convention; every figure that colours
    points by calendar period reads it from here.
    """
    return dict(zip(periods, sweep_colours(len(periods), start=0.2, stop=1.0)))


def calendar_of(key, dev_period, origin_offset):
    """The calendar period a ratio at (origin ``key``, ``dev_period``) sits in.

    Ratio f_{i,j} belongs to the calendar period of the cell it grows
    from, i + j - 1 - the diagonal index the recency weight rho^(I-i-j)
    counts back from, and the same index the validation splits partition
    on. ``dev_period`` is 1-based; ``origin_offset`` is ORIGIN_INDEXED or
    ORIGIN_LABELLED.
    """
    return (key + origin_offset) + dev_period - 1


def calendar_periods(triangle, origin_offset):
    """Every calendar period of ``triangle`` that carries a ratio.

    On a square triangle of I origins this spans I - 1 periods: the
    newest origin row is a single cell and yields no ratio.
    """
    keyed = [(key, len(values)) for key, values in triangle.observed
             if len(values) >= 2]
    first = min(calendar_of(key, 1, origin_offset) for key, _ in keyed)
    last = max(calendar_of(key, width - 1, origin_offset)
               for key, width in keyed)
    return range(first, last + 1)


def scatter_ratios_by_calendar(ax, triangle, colour_for, origin_offset,
                               size=10, zorder=2, max_dev=None):
    """Scatter the individual f_ij, coloured by calendar period.

    The accident-period colouring this replaced spread each calendar
    trend across every cohort, so the thing these figures exist to show -
    the calendar-period trends that motivate the recency weighting - was
    the one thing the colour did not encode.
    """
    for key, values in triangle.observed:
        for j in range(len(values) - 1):
            if max_dev is not None and j + 1 > max_dev:
                break
            if values[j] == 0.0:
                continue
            ax.scatter(j + 1, values[j + 1] / values[j], s=size,
                       facecolors=colour_for[calendar_of(key, j + 1,
                                                         origin_offset)],
                       edgecolors="none", zorder=zorder)


def year_colourbar(fig, ax, colour_for, tick_step=3, label="Calendar year"):
    """One discrete period colourbar, oldest at the bottom.

    ``ax`` may be a single axes or a tuple of axes to span. ``label`` names
    the period grain and the keys of ``colour_for`` carry it: calendar year
    on the worked example's annual figures, calendar period in months on
    fig:running-triangle.
    """
    import matplotlib

    years = sorted(colour_for)
    cmap = matplotlib.colors.ListedColormap([colour_for[y] for y in years])
    norm = matplotlib.colors.BoundaryNorm(
        numpy.arange(years[0] - 0.5, years[-1] + 1.5), cmap.N)
    mappable = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    colourbar = fig.colorbar(mappable, ax=ax, pad=0.02, aspect=28)
    colourbar.set_label(label)
    colourbar.set_ticks(years[::tick_step])
    colourbar.set_ticklabels([str(year) for year in years[::tick_step]])
    colourbar.outline.set_visible(False)
    return colourbar


def sweep_colours(count, name="Blues", start=0.45, stop=0.95):
    """Sequential shades for a parameter sweep, light to dark.

    ``start`` and ``stop`` place the shades within the colormap; widen the
    span when the series need more old-to-new contrast than the default
    mid band gives.
    """
    import matplotlib

    ramp = matplotlib.colormaps[name]
    return [ramp(start + (stop - start) * i / max(count - 1, 1))
            for i in range(count)]
