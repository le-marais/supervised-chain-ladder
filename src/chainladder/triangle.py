"""Ragged run-off triangle loading for chain-ladder estimation."""

import json
from dataclasses import dataclass, field

import numpy as np


def _zero_to(values, j):
    """True if ``C_{i,l} == 0`` for every ``l <= j`` (a leading run of zeros)."""
    return all(v == 0 for v in values[: j + 1])


@dataclass
class Triangle:
    """A ragged run-off triangle of cumulative claim amounts.

    ``observed`` and ``future`` are lists of ``(accident_year, values)`` where
    ``values`` are cumulative amounts at development periods 0, 1, 2, ...
    """

    observed: list
    future: list = field(default_factory=list)

    @classmethod
    def from_dict(cls, data):
        def parse(rows):
            return [(int(year), [float(v) for v in vals]) for year, vals in rows]

        return cls(
            observed=parse(data.get("Observed Data", [])),
            future=parse(data.get("Future Data", [])),
        )

    @classmethod
    def from_json(cls, path):
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return cls.from_dict(data)

    @property
    def n_dev(self):
        """Number of development periods J (length of the longest observed row)."""
        return max((len(vals) for _, vals in self.observed), default=0)

    def column_pairs(self, j):
        """Return ``(C_{i,j}, C_{i,j+1})`` arrays over usable accident years.

        An accident year is usable at development period ``j`` when it has
        observations at both ``j`` and ``j+1`` and is not zero throughout: if
        ``C_{i,l} = 0`` for all ``l <= j`` the observation is ignored (P.1.3).
        Both arrays are empty when every available observation is ignored.

        Raises ``ValueError`` if no accident year has observations in both
        development periods ``j`` and ``j+1``.
        """
        available = [vals for _, vals in self.observed if len(vals) > j + 1]
        if not available:
            raise ValueError(
                f"No observations available for development period {j}."
            )
        usable = [vals for vals in available if not _zero_to(vals, j)]
        current = np.array([vals[j] for vals in usable], dtype=float)
        nxt = np.array([vals[j + 1] for vals in usable], dtype=float)
        return current, nxt
