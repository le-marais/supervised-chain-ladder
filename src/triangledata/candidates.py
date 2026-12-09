"""The dataset screen behind the worked example's reference group.

A company enters the reference group only if it passes the dataset-selection
rules 1 to 3 (:mod:`chainladder.selection`) on both triangles and its
cumulative incurred is strictly positive (link ratios and the paid-to-incurred
conversion are otherwise undefined).
"""

from chainladder import selection
from supervisedcl import weights


def screen(dataset):
    """The first rule the dataset fails, or None if it passes.

    Rules 1 to 3 of :mod:`chainladder.selection` on both triangles,
    then strict positivity of observed cumulative incurred.
    """
    for name, triangle in dataset.triangles():
        if selection.has_negative_cumulative(triangle):
            return f"negative cumulative value ({name})"
    for name, triangle in dataset.triangles():
        if selection.has_zero_row(triangle):
            return f"full row of zeros ({name})"
    for name, triangle in dataset.triangles():
        if not selection.has_complete_history(triangle):
            return f"incomplete history ({name})"
    if any(v <= 0.0 for _, values in dataset.incurred.observed for v in values):
        return "non-positive cumulative incurred"
    return None


def vw_ratios(triangle):
    """The neutral volume-weighted ratios (rho = 1, gamma = 1)."""
    observations = weights.dev_observations(triangle)
    return weights.fbar(observations, weights.weight_arrays(observations, 1.0, 1.0))
