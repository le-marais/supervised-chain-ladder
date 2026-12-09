"""Processing of the raw Schedule P extracts into per-dataset JSON (P.2).

``data/schedule-p/raw`` holds one CSV per line of business, each a long table
with a row per ``(GRCODE, AccidentYear, DevelopmentLag)``. The columns used
here are

===================  =========================================================
``GRCODE``           company id, becomes ``ClassId``
``AccidentYear``     origin period
``DevelopmentLag``   development period, 1-based
``CumPaidLoss``      cumulative paid losses, the paid triangle
``IncurredLosses``   booked incurred: paid + case + bulk and IBNR reserves
                     (Schedule P Part 2)
``BulkLoss``         the bulk and IBNR reserves in it (Schedule P Part 4)
``EarnedPremDIR``    direct earned premium, constant within an accident year
===================  =========================================================

``GRNAME``, ``EarnedPremCeded``, ``EarnedPremNet``, ``Single`` and
``PostedReserves2007`` are not used.

Two incurred triangles are written. ``IncurredTriangle`` is ``IncurredLosses``
as filed, the company's booked ultimate, which already holds its own IBNR.
``ReportedIncurredTriangle`` is ``IncurredLosses - BulkLoss``, paid plus case
reserves, the reported incurred that Meyers (2015) defines as Part 2
minus Part 4 (footnote 6). The CAS data dictionary does not say that
``IncurredLosses`` includes the bulk and IBNR reserves; the data do - the
remainder after subtracting ``BulkLoss`` stays at or above paid in all but about
one row in a hundred, even at lag 1 where bulk is over a third of the total.
The supervised chain ladder paper reads the booked one.

The September 2011 release (accident years 1988-1997, in
``data/schedule-p/sep2011/raw``) names its columns differently: each carries a
Schedule P part suffix (``CumPaidLoss_C``, ``EarnedPremDIR_C``), incurred losses
are ``IncurLoss_<part>``, and the files open with a byte-order mark. Its file
names (``auto_commercial.csv``) do not start with a line code either, so
:func:`class_data_type` maps them to the line codes of the current release and
appends the accident-year span, e.g. ``comauto_pos_88-97``.

The raw table is a full square: every accident year carries all ten
development lags, so it holds the out-of-sample lower triangle as well as the
observed upper one. The split between the two is made at the latest accident
year present for that company, which is the company's valuation date - the
observed row of accident year ``i`` runs to lag ``valuation - i + 1`` and the
rest of the row is out of sample. Most companies run 1998-2007 and so give the
full ten-year triangle, but a company that only reports part of the period
gives a smaller triangle with a longer out-of-sample tail.

The out-of-sample values are written as *increments* on the cumulative series,
matching the ``FuturePaid`` / ``FutureIncurred`` blocks that
:mod:`chainladder.schedulep` reads back.
"""

import csv
import json
import re
from pathlib import Path

#: Cumulative loss column backing each triangle.
LOSS_FIELDS = {"Paid": "CumPaidLoss", "Incurred": "IncurredLosses",
               "Bulk": "BulkLoss"}

#: Triangles written to the payload: ``(kind, triangle key, future key, name)``.
#: ``ReportedIncurred`` is derived, ``Incurred - Bulk``; ``Bulk`` itself is not
#: written, since it is a reserve rather than a cumulative series.
TRIANGLES = (
    ("Paid", "PaidTriangle", "FuturePaid", "Paid"),
    ("Incurred", "IncurredTriangle", "FutureIncurred", "Incurred"),
    ("ReportedIncurred", "ReportedIncurredTriangle", "FutureReportedIncurred",
     "ReportedIncurred"),
)

#: Premium column carried through to ``EarnedPremium``.
PREMIUM_FIELD = "EarnedPremDIR"

#: Other names for a column, after any Schedule P part suffix is removed.
FIELD_ALIASES = {"IncurLoss": "IncurredLosses"}

#: Line code for file stems that do not start with one (September 2011 release).
STEM_LINES = {
    "auto_commercial": "comauto",
    "auto_personal": "ppauto",
    "medmal_pos": "medmal",
    "other_liab": "othliab",
    "prodliab_pos": "prodliab",
    "workers_comp": "wkcomp",
}

#: Line codes the loader recognises (chainladder.schedulep.LINE_LABELS).
LINE_CODES = ("comauto", "medmal", "othliab", "ppauto", "prodliab", "wkcomp")


def _canonical(header):
    """Column name without a Schedule P part suffix, with aliases resolved.

    ``CumPaidLoss_C`` -> ``CumPaidLoss``, ``IncurLoss_h1`` -> ``IncurredLosses``.
    Unsuffixed names pass through, so the current release is read unchanged.
    """
    base = re.sub(r"_[A-Za-z]\d?$", "", header.strip())
    return FIELD_ALIASES.get(base, base)


def read_raw(path):
    """Group one raw CSV by company and accident year.

    Returns ``{class_id: {accident_year: {"Paid": {lag: value}, "Incurred":
    {lag: value}, "Bulk": {lag: value}, "premium": value}}}``.
    """
    companies = {}
    with open(path, newline="", encoding="utf-8-sig") as handle:
        for raw_row in csv.DictReader(handle):
            row = {_canonical(k): v for k, v in raw_row.items()}
            years = companies.setdefault(int(row["GRCODE"]), {})
            entry = years.setdefault(int(row["AccidentYear"]), {
                "Paid": {},
                "Incurred": {},
                "Bulk": {},
                "premium": int(row[PREMIUM_FIELD]),
            })
            lag = int(row["DevelopmentLag"])
            for kind, field in LOSS_FIELDS.items():
                entry[kind][lag] = int(row[field])
    return companies


def split_row(cumulative, observed_count):
    """Split one accident-year row into observed values and future increments.

    ``cumulative`` is the full row of cumulative amounts, lag 1 first. The
    first ``observed_count`` entries stay cumulative; the rest are differenced,
    the first of them against the last observed value.
    """
    observed = list(cumulative[:observed_count])
    running = observed[-1] if observed else 0
    future = []
    for value in cumulative[observed_count:]:
        future.append(value - running)
        running = value
    return observed, future


def _triangle(name, rows):
    """A triangle block, with the defaults the downstream reader expects."""
    return {
        "Name": name,
        "TriangleValues": rows,
        "FilteredTransactions": {"Name": "", "Values": []},
        "ExcludeData": [],
        "OriginPeriodicity": 1,
        "DevelopmentRatio": 1,
        "ShiftOrigin": 0,
        "IsIncremental": False,
        "PriorOrigin": None,
        "IsInflated": False,
    }


def build_payload(class_id, class_data_type, years):
    """Build the processed JSON payload for one company.

    ``years`` is one company's entry from :func:`read_raw`.
    """
    accident_years = sorted(years)
    valuation = accident_years[-1]

    kinds = [kind for kind, _, _, _ in TRIANGLES]
    observed = {kind: [] for kind in kinds}
    future = {kind: [] for kind in kinds}
    for year in accident_years:
        count = valuation - year + 1
        entry = years[year]
        series = {
            "Paid": entry["Paid"],
            "Incurred": entry["Incurred"],
            "ReportedIncurred": {lag: value - entry["Bulk"].get(lag, 0)
                                 for lag, value in entry["Incurred"].items()},
        }
        for kind in kinds:
            by_lag = series[kind]
            cumulative = [by_lag[lag] for lag in sorted(by_lag)]
            head, tail = split_row(cumulative, count)
            observed[kind].append([year, head])
            future[kind].append([year, tail])

    payload = {"ClassId": class_id, "ClassDataType": class_data_type}
    for kind, triangle_key, _, name in TRIANGLES:
        payload[triangle_key] = _triangle(
            f"{class_data_type}_{class_id}_{name}", observed[kind])
    for kind, _, future_key, _ in TRIANGLES:
        payload[future_key] = future[kind]
    payload["EarnedPremium"] = [[year, years[year]["premium"]]
                                for year in accident_years]
    return payload


def class_data_type(path, companies):
    """The ``ClassDataType`` tag, which is also the processed subfolder name.

    A stem that starts with a line code and ends in an accident-year span is used
    as it is, so
    ``comauto_pos_98-07.csv`` gives ``comauto_pos_98-07``. Any other stem is
    mapped through :data:`STEM_LINES` and given the accident-year span of the
    data, so ``auto_commercial.csv`` holding 1988-1997 gives ``comauto_pos_88-97``.
    """
    stem = Path(path).stem
    if stem.split("_")[0] in LINE_CODES and re.search(r"\d\d-\d\d$", stem):
        return stem
    if stem not in STEM_LINES:
        raise ValueError(f"No line code known for raw file {Path(path).name}.")
    years = [y for c in companies.values() for y in c]
    return f"{STEM_LINES[stem]}_pos_{min(years) % 100:02d}-{max(years) % 100:02d}"


def process_file(path):
    """Yield ``(class_id, payload)`` for every company in one raw CSV.

    The payload's ``ClassDataType`` is the tag from :func:`class_data_type`.
    """
    companies = read_raw(path)
    tag = class_data_type(path, companies)
    for class_id in sorted(companies):
        yield class_id, build_payload(class_id, tag, companies[class_id])


def write_payload(payload, path):
    """Write one payload as compact JSON, the form of the processed data."""
    with open(path, "w", encoding="utf-8", newline="") as handle:
        json.dump(payload, handle, separators=(",", ":"))


def process_raw(raw_dir, out_dir):
    """Process every CSV in ``raw_dir`` into ``out_dir/<line>/<class_id>.json``.

    Returns ``{class_data_type: [paths written]}``.
    """
    written = {}
    for path in sorted(Path(raw_dir).glob("*.csv")):
        paths, tag = [], None
        for class_id, payload in process_file(path):
            tag = payload["ClassDataType"]
            target = Path(out_dir) / tag
            target.mkdir(parents=True, exist_ok=True)
            destination = target / f"{class_id}.json"
            write_payload(payload, destination)
            paths.append(destination)
        written[tag] = paths
    return written
