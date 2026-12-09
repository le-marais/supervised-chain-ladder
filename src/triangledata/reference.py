"""The declared reference pattern: the plain VWCL of the closed reference book.

The reference book plays the industry benchmark, so it uses every ratio it
has: all trimmed origin rows at full development, no valuation split. The
returned pattern has length origins - 1, which is what the model requires.
"""

from triangledata.synthetic import BURN_IN, ORIGINS, read_triangles

from chainladder.estimators import vwa_factors
from chainladder.triangle import Triangle


def load_reference_pattern(path, burn_in=BURN_IN, origins=ORIGINS, measure="paid"):
    """VWCL ratios of the reference grid over all trimmed, closed rows."""
    _, rows = read_triangles(path, measure=measure)
    needed = burn_in + origins
    if len(rows) < needed:
        raise ValueError(f"{path}: need {needed} origin rows, found {len(rows)}")
    observed = []
    for r in range(origins):
        values = rows[burn_in + r]
        if len(values) < origins:
            raise ValueError(
                f"{path}: row {burn_in + r} has {len(values)} development "
                f"columns, need {origins}")
        observed.append((r, values[:origins]))
    return vwa_factors(Triangle(observed=observed))
