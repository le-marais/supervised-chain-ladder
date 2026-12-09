"""Read claimsgen's committed triangles.csv into the paper's Triangle container.

claimsgen writes the monthly development grid itself: one row per (origin
month, development month) cell, incremental, development numbered from 1,
running to full runoff because the generator has no valuation date. Three
things are applied here rather than baked into the file: cumulation, the
exposure burn-in trim, and the split at the valuation diagonal. Keeping the
trim and the split here means the valuation date can move without
regenerating anything.
"""

import csv

from chainladder.triangle import Triangle

#: Origin rows discarded as exposure burn-in. claimsgen writes each annual
#: cohort as one block staggered across the year, so the first twelve accident
#: months are not on full exposure.
BURN_IN = 12

#: Origin rows kept after the trim.
ORIGINS = 120

#: Development columns kept. Runoff beyond this is deliberately discarded: it
#: is the old tail column by another name and must never enter a ratio.
DEVS = 120


def read_triangles(path, measure="paid"):
    """Return (origin months, cumulative full-runoff rows) for one measure.

    triangles.csv holds every measure claimsgen aggregates (paid, paid_net,
    incurred, reported_count) as incremental cells over a rectangular grid -
    every cell is written, zeros included. Cumulating along each origin row
    here turns the requested measure into the development square the model
    works on. Only ``paid`` and ``paid_net`` are cumulative-monotone by
    construction; ``incurred`` movements can be negative.
    """
    cells = {}
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or measure not in reader.fieldnames:
            raise ValueError(f"{path}: no {measure!r} column, got {reader.fieldnames}")
        for record in reader:
            devs = cells.setdefault(record["origin_month"], {})
            devs[int(record["dev_month"])] = float(record[measure])

    periods = sorted(cells)
    widths = {frozenset(cells[om]) for om in periods}
    if len(widths) > 1:
        raise ValueError(f"{path}: origin rows do not share one development grid")
    if periods:
        devs = sorted(cells[periods[0]])
        if devs != list(range(1, len(devs) + 1)):
            raise ValueError(f"{path}: development months are not 1..{len(devs)}")

    rows = []
    for om in periods:
        running, cumulative = 0.0, []
        for j in sorted(cells[om]):
            running += cells[om][j]
            cumulative.append(running)
        rows.append(cumulative)
    return periods, rows


def load_triangle(path, burn_in=BURN_IN, origins=ORIGINS, devs=DEVS, measure="paid"):
    """Load the grid, trim the burn-in and split at the valuation diagonal.

    Trimmed row ``r`` is accident month ``burn_in + r``. The valuation date is
    the end of the last kept origin month, so row ``r`` is observed at
    development ``0..(origins - 1 - r)`` and future below that, out to column
    ``devs - 1``. Rows are keyed by their trimmed index, 0 upwards.
    """
    if devs < origins:
        raise ValueError(
            f"devs={devs} is narrower than origins={origins}; the diagonal "
            f"split needs a column for every kept origin row"
        )
    _, rows = read_triangles(path, measure=measure)
    needed = burn_in + origins
    if len(rows) < needed:
        raise ValueError(
            f"{path}: need {needed} origin rows for burn_in={burn_in} "
            f"origins={origins}, found {len(rows)}"
        )

    width = len(rows[0]) if rows else 0
    if width < devs:
        raise ValueError(
            f"{path}: rows have {width} development columns, need at least "
            f"{devs} for devs={devs} (short by {devs - width})"
        )

    observed, future = [], []
    for r in range(origins):
        values = rows[burn_in + r][:devs]
        cut = origins - r
        observed.append((r, values[:cut]))
        future.append((r, values[cut:]))
    return Triangle(observed=observed, future=future)


def annualise(triangle, block=12):
    """Aggregate a monthly triangle to an annual one, the way a real annual
    triangle forms. Accident year Y is origin months block*Y..block*Y+11
    summed, and its development-year-k cell reads each origin month's
    cumulative at the calendar year-end, development month block*(Y+k) - m.
    The valuation diagonal carries over: cells with Y + k at or before the
    last complete year are observed, later cells come from the monthly
    triangle's own future rows.

    Origin keys must be contiguous from 0 and a multiple of ``block``, as
    load_triangle produces.
    """
    rows = {key: list(values) for key, values in triangle.observed}
    for key, values in triangle.future:
        rows[key] = rows.get(key, []) + list(values)
    keys = sorted(rows)
    if keys != list(range(len(keys))):
        raise ValueError("annualise needs contiguous origin keys 0..n-1")
    if len(keys) % block:
        raise ValueError(
            f"annualise needs a multiple of {block} origin rows, got {len(keys)}")
    n_years = len(keys) // block

    observed, future = [], []
    for year in range(n_years):
        months = range(block * year, block * year + block)
        values = []
        for k in range(1, n_years + 1):
            indices = [block * (year + k) - m - 1 for m in months]
            if any(i >= len(rows[m]) for i, m in zip(indices, months)):
                break
            values.append(sum(rows[m][i] for i, m in zip(indices, months)))
        cut = n_years - year
        observed.append((year, values[:cut]))
        future.append((year, values[cut:]))
    return Triangle(observed=observed, future=future)
