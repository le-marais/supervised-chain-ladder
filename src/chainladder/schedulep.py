"""Loading of the processed Schedule P datasets.

Each JSON file holds one dataset: a company (``ClassId``) within a line of
business (``ClassDataType``), with a paid and an incurred triangle. The
``TriangleValues`` are cumulative amounts for the observed upper triangle; the
``FuturePaid`` / ``FutureIncurred`` blocks are *incremental* out-of-sample cash
flows, so they are cumulated onto the last observed value before use.

The incurred triangle is *reported* incurred by default - paid plus case
reserves, ``ReportedIncurredTriangle`` - and ``incurred="booked"`` reads ``IncurredTriangle`` instead, Schedule P Part 2
as filed, which also holds the company's own bulk and IBNR reserves (see
:mod:`chainladder.rawschedulep`).
"""

import json
from dataclasses import dataclass

from .triangle import Triangle

#: Display label for each line-of-business code.
LINE_LABELS = {
    "comauto": "ComAuto",
    "medmal": "MedMal",
    "othliab": "OthLiab",
    "ppauto": "PPAuto",
    "prodliab": "ProdLiab",
    "wkcomp": "WorkComp",
}


@dataclass(frozen=True)
class Dataset:
    """One company-line dataset with its paid and incurred triangles."""

    class_id: int
    line: str
    paid: Triangle
    incurred: Triangle

    @property
    def key(self):
        """``(line, class_id)`` - the identity used by the selection lists."""
        return (self.line, self.class_id)

    def triangles(self):
        """``(name, triangle)`` pairs in ``paid, incurred`` order."""
        return (("paid", self.paid), ("incurred", self.incurred))


def _cumulate(observed, future_increments):
    """Turn incremental future cash flows into cumulative future values."""
    last_observed = dict((year, vals[-1]) for year, vals in observed if vals)
    cumulative = []
    for year, increments in future_increments:
        running = last_observed.get(year, 0.0)
        values = []
        for increment in increments:
            running += increment
            values.append(running)
        cumulative.append((int(year), values))
    return cumulative


def _triangle(block, future_increments):
    observed = [(int(year), [float(v) for v in vals])
                for year, vals in block["TriangleValues"]]
    future = _cumulate(observed, [(year, [float(v) for v in vals])
                                  for year, vals in future_increments])
    return Triangle(observed=observed, future=future)


#: ``(triangle key, future key)`` of the incurred triangle for each basis.
INCURRED_BASES = {
    "reported": ("ReportedIncurredTriangle", "FutureReportedIncurred"),
    "booked": ("IncurredTriangle", "FutureIncurred"),
}


def load_dataset(path, incurred="reported"):
    """Load one Schedule P JSON file into a :class:`Dataset`.

    ``incurred`` picks the incurred triangle: ``"reported"`` (paid plus case,
    the default) or ``"booked"`` (Part 2 as filed, including bulk and IBNR).
    """
    if incurred not in INCURRED_BASES:
        raise ValueError(f"incurred must be one of {sorted(INCURRED_BASES)}, "
                         f"not {incurred!r}")
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    triangle_key, future_key = INCURRED_BASES[incurred]
    if triangle_key not in data:
        raise KeyError(f"{path} has no {triangle_key}; delete build/ and "
                       f"rerun to reprocess the raw data")
    line = data["ClassDataType"].split("_")[0]
    return Dataset(
        class_id=int(data["ClassId"]),
        line=LINE_LABELS.get(line, line),
        paid=_triangle(data["PaidTriangle"], data["FuturePaid"]),
        incurred=_triangle(data[triangle_key], data[future_key]),
    )
