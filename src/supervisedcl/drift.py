"""Pattern drift: development-time rescaling of a fitted pattern.

The warp tau_p(t) = t^p / n^(p-1) rescales 0-based development age on
[0, n] with both endpoints fixed: p < 1 reads the fitted pattern at older
ages (accelerated development), p > 1 at younger ages (decelerated), p = 1
is the identity. The fitted cumulative development factors are extended to
continuous age by geometric interpolation and read at the warped ages,
giving the drifted ratios f*_j. Because the warp fixes both endpoints, the
drifted ratios telescope to the same total development as the fitted ones.

The paper's worked example declares the drift rather than training it:
declared_drift below solves for the log-odds shift that lengthens (or
shortens) a fitted paid pattern's mean settlement time by a stated number
of months, so a prospective view ("settlement will lengthen by about four
months") is expressed as one interpretable parameter. Nothing stops the
parameter being selected by the validation score instead - the warp acts
on a fitted pattern, so it can be scored on the same hold-out protocol as
any other hyperparameter - but the pipeline no longer does so.
"""

import numpy as np
from scipy import optimize

from supervisedcl import penalties


def warp(t, p, n):
    """tau_p(t) = t^p / n^(p-1): the age warp on [0, n], vectorised.

    Written in the t^p / n^(p-1) form rather than n (t/n)^p so that p = 1
    is the exact identity in floating point (n^0 = 1).
    """
    if p <= 0.0:
        raise ValueError(f"p must be positive, got {p}")
    return np.asarray(t, dtype=float) ** p / float(n) ** (p - 1.0)


def logit_warp(t, p, n):
    """The log-odds warp: shift normalised age by p on the logit scale.

    With s = t / n, the warped age is n * sigmoid(logit(s) + p), which
    works out to n * e^p s / (1 + (e^p - 1) s). Endpoints are fixed, p = 0
    is the exact identity, and the family is a group symmetric around the
    identity: warping by p and then by -p returns every age exactly, so
    acceleration (p > 0) and deceleration (p < 0) are true mirror images
    through the straight line - the symmetry the power warp lacks.
    """
    s = np.asarray(t, dtype=float) / float(n)
    a = np.exp(p)
    return float(n) * a * s / (1.0 + (a - 1.0) * s)


_WARPS = {"power": warp, "logit": logit_warp}


def interp_cumulative(f, u):
    """Ftilde(u): the cumulative development factors at continuous period u.

    F_1 = 1 and F_{j+1} = F_j f_j at integer periods, geometrically
    interpolated between them: Ftilde(u) = F_floor(u) * f_floor(u)^frac.
    u may be scalar or array, on [1, n + 1].
    """
    f = np.asarray(f, dtype=float)
    cumulative = np.concatenate(([1.0], np.cumprod(f)))
    v = np.asarray(u, dtype=float) - 1.0
    if np.any(v < 0.0) or np.any(v > f.size):
        raise ValueError(f"period out of range [1, {f.size + 1}]")
    index = np.minimum(v.astype(int), f.size - 1)
    frac = v - index
    return cumulative[index] * f[index] ** frac


def drifted_ratios(f, p, family="power"):
    """f*_j: the fitted ratios read between consecutive warped ages.

    family selects the warp: "power" (identity at p = 1) or "logit"
    (identity at p = 0, symmetric in +/- p).
    """
    f = np.asarray(f, dtype=float)
    warped = _WARPS[family](np.arange(f.size + 1, dtype=float), p, f.size)
    # The last age is a fixed point of the warp by construction, so set it
    # rather than compute it: n**p / n**(p-1) can land one ulp above n.
    warped[-1] = float(f.size)
    ftilde = interp_cumulative(f, 1.0 + warped)
    return ftilde[1:] / ftilde[:-1]


def declared_drift(f, months, periods_per_year=1.0, family="logit",
                   bound=6.0):
    """The drift strength d that moves the mean settlement time by `months`.

    Solves mean_time(f*_d) - mean_time(f) = months / 12 (in years, with
    `periods_per_year` development periods to the year) for d in
    [-bound, bound]. A positive `months` lengthens settlement, which the
    warp expresses as a negative d (development read at younger ages, so
    decelerated); negative `months` gives a positive d. The mean settlement
    time is only meaningful for an increasing cumulative, so this is for
    paid patterns.
    """
    f = np.asarray(f, dtype=float)
    base = penalties.mean_settlement_time(f) / periods_per_year
    target = base + months / 12.0
    identity = {"logit": 0.0, "power": 1.0}[family]

    def gap(d):
        return (penalties.mean_settlement_time(
            drifted_ratios(f, d, family=family)) / periods_per_year - target)

    if months == 0.0:
        return identity
    lo, hi = identity - bound, identity + bound
    if family == "power":
        lo = max(lo, 1e-3)
    if gap(lo) * gap(hi) > 0.0:
        raise ValueError(f"{months} months is not reachable within d in "
                         f"[{lo}, {hi}]")
    return float(optimize.brentq(gap, lo, hi, xtol=1e-12))
