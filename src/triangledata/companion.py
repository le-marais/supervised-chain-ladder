"""The companion-derived reference: a paid reference from a fitted incurred pattern.

For development j, over the rows where both cells j and j+1 are observed,

    q_j    = sum_i P_{i,j} / sum_i I_{i,j}
    fdot_j = (q_{j+1} / q_j) * fitted_incurred[j]

With the same row set behind every sum, this is exactly

    fdot_j = fbar_P_j * (fitted_incurred[j] / fbar_I_j),

paid's own volume-weighted ratio times the correction training applied to the
incurred pattern. In particular the raw incurred ratios (fitted = fbar_I)
collapse the reference to fbar_P exactly - the honesty clause of the paper's
reference-pattern section - and a trained pattern is what escapes it. Both
identities are pinned by tests.
"""

import numpy as np


def companion_reference(paid, incurred, fitted_incurred):
    """The paid reference pattern implied by a fitted incurred pattern.

    ``paid`` and ``incurred`` must share row structure (same origin keys,
    same observed lengths) - true of every Schedule P extract. Raises
    ValueError on mismatched structure or a non-positive column sum, which
    would make a conversion factor meaningless.
    """
    p_rows = [(key, np.asarray(values, dtype=float)) for key, values in paid.observed]
    i_rows = [(key, np.asarray(values, dtype=float)) for key, values in incurred.observed]
    if [(k, v.size) for k, v in p_rows] != [(k, v.size) for k, v in i_rows]:
        raise ValueError("paid and incurred triangles have different row structure")

    fitted = np.asarray(fitted_incurred, dtype=float)
    n = min(max(v.size for _, v in p_rows) - 1, fitted.size)
    out = np.empty(n)
    for j in range(n):
        p_j = sum(v[j] for _, v in p_rows if v.size > j + 1)
        p_j1 = sum(v[j + 1] for _, v in p_rows if v.size > j + 1)
        i_j = sum(v[j] for _, v in i_rows if v.size > j + 1)
        i_j1 = sum(v[j + 1] for _, v in i_rows if v.size > j + 1)
        if min(p_j, p_j1, i_j, i_j1) <= 0.0:
            raise ValueError(
                f"non-positive column sum at development {j}; "
                "the paid-to-incurred conversion is undefined")
        out[j] = (p_j1 / i_j1) / (p_j / i_j) * fitted[j]
    return out
