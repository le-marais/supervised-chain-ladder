"""The shape penalties: reference and smoothness quadratic forms, the shift
penalty with the full analytic gradient of Appendix B, and the rotation
penalty.

Index convention for the payout profile (0-based): d[m] is the paper's
d_{m+1} (percentage developed), h[p] the paper's h_{p+1} (incremental), both
of length n + 1 with d[n] = 1. The increments telescope: h.sum() == 1. The
symbol g is reserved for the rotation penalty's transform g(f_j), which is
why the profile is d and not g.
"""

import numpy as np
from scipy.special import expit


def reference_value(f, fdot, W):
    """J_ref of eq:reference-penalty as a quadratic form."""
    d = f - fdot
    return float(d @ (W * d))


def reference_gradient(f, fdot, W):
    return 2.0 * W * (f - fdot)


def smoothness_value(f, D, W_tilde):
    """J_smooth of eq:smooth-penalty as a quadratic form."""
    d = D @ f
    return float(d @ (W_tilde * d))


def smoothness_gradient(f, D, W_tilde):
    return 2.0 * D.T @ (W_tilde * (D @ f))


def percentage_developed(f):
    """d[m] for m = 0..n: the paper's pi_{m+1} (renamed from d_j on 28 August
    2026, freeing d for the drift strength), computed backwards from d[n] = 1."""
    f = np.asarray(f, dtype=float)
    n = f.size
    d = np.ones(n + 1)
    for m in range(n - 1, -1, -1):
        d[m] = d[m + 1] / f[m]
    return d


def increments(f):
    """h[m] for m = 0..n: the paper's h_{m+1}. h[0] = d[0]; the sum telescopes
    to 1. Local index renamed from p to m: the paper's p is now the drift
    strength d, and this index is the development period."""
    f = np.asarray(f, dtype=float)
    d = percentage_developed(f)
    h = np.empty_like(d)
    h[0] = d[0]
    h[1:] = (1.0 - 1.0 / f) * d[1:]
    return h


#: The rotation penalty's transform g and its derivative g'. The paper
#: recommends the logarithm; "excess" is the excess-over-unity scale that
#: often works better on paid patterns, where it spreads tail ratios sitting
#: indistinguishably close to one; "identity" regresses the ratios directly,
#: which concentrates the statistic on the largest (first) ratio.
TRANSFORMS = {
    "log": (np.log, lambda f: 1.0 / f),
    "identity": (lambda f: np.asarray(f, dtype=float), np.ones_like),
    "excess": (lambda f: np.log(np.maximum(f - 1.0, 1e-3)),
               lambda f: np.where(f - 1.0 > 1e-3, 1.0 / np.maximum(f - 1.0, 1e-3), 0.0)),
}


def rotation_weights(weighting, W):
    """Regression weights omega_j for the rotation slope. The paper's
    eq:rotate-slope is "quadratic-both", (n - j + 1)^2 W_j. Alternatives
    kept from the experiments: None (unweighted), "empirical" (W_j),
    "linear" (n - j + 1), "both" ((n - j + 1) W_j) and "quadratic"
    ((n - j + 1)^2)."""
    if weighting is None or weighting == "none":
        return None
    if weighting == "empirical":
        return np.asarray(W, dtype=float)
    if weighting == "linear":
        n = len(W)
        return np.arange(n, 0, -1, dtype=float)
    if weighting == "both":
        n = len(W)
        return np.arange(n, 0, -1, dtype=float) * np.asarray(W, dtype=float)
    if weighting == "quadratic":
        n = len(W)
        return np.arange(n, 0, -1, dtype=float) ** 2
    if weighting == "quadratic-both":
        n = len(W)
        return np.arange(n, 0, -1, dtype=float) ** 2 * np.asarray(W, dtype=float)
    raise ValueError(f"unknown rotation weighting {weighting!r}")


def _rotation_leverage(n, weights):
    """W_j (j - jbar_W) and S_W = sum_j W_j (j - jbar_W)^2 for the rotation
    regression. weights=None is the unweighted regression of eq:rotate-slope;
    otherwise the weighted least-squares slope with the empirical-loss totals
    W_j in both numerator and denominator, centred at the weighted mean
    development period jbar_W."""
    j = np.arange(1, n + 1, dtype=float)
    if weights is None:
        centred = j - j.mean()
        return centred, float(centred @ centred)
    W = np.asarray(weights, dtype=float)
    if W.size != n:
        raise ValueError(f"rotation weights have {W.size} entries, need {n}")
    centred = j - float(W @ j) / float(W.sum())
    return W * centred, float(W @ (centred * centred))


def rotation_slope(f, transform="log", weights=None):
    """beta-g: the slope of the transformed ratios g(f_j) against development time.

    With weights omega_j (see rotation_weights) the regression is weighted
    in both numerator and denominator and pivots about the weighted mean
    development period jbar_omega, so the early periods carry the slope
    and the thin tail barely moves it.

    The rotation statistic. The gradient carries the regression leverage
    (j - jbar), so a weight moves the ratios in opposite directions either
    side of the mean development period: the pattern pivots about jbar
    rather than sliding whole. Sign convention as for the shift penalty -
    a positive weight on sigmoid(beta-g) rewards earlier development.

    NOT scale-free. sum_j dlog f_j is the log of the ratio between the
    fitted and baseline ultimates, and vanishes only when the two halves of
    the rotation cancel, which needs both halves to have room to move. Once
    the tail pins against the lower bound at one the down half stops
    delivering and the fit lowers the slope by lifting the front alone,
    inflating the ultimate. Check sum_j dlog f_j before reading a fitted
    rotation as a re-timing.
    """
    f = np.asarray(f, dtype=float)
    g, _ = TRANSFORMS[transform]
    leverage, S = _rotation_leverage(f.size, weights)
    return float(leverage @ g(f) / S)


def rotation_value(f, transform="log", weights=None):
    """J_rot of eq:rotate-penalty: the sigmoid of beta-g."""
    return float(sigmoid(rotation_slope(f, transform, weights)))


def rotation_gradient(f, transform="log", weights=None):
    """d sigmoid(beta-g) / df: W_j (j - jbar_W) g'(f_j) / S_W times sigmoid'."""
    f = np.asarray(f, dtype=float)
    _, gprime = TRANSFORMS[transform]
    leverage, S = _rotation_leverage(f.size, weights)
    s = sigmoid(rotation_slope(f, transform, weights))
    return s * (1.0 - s) * leverage * gprime(f) / S


#: Names kept from before the penalty was named "rotation", so existing
#: callers and the objective's alpha_log_shift argument keep working.
log_ratio_slope = rotation_slope
log_shift_value = rotation_value
log_shift_gradient = rotation_gradient


def mean_settlement_time(f):
    """The payout profile's mean development time, sum_m m * h_m, in periods.

    Meaningful only for an increasing cumulative (ratios >= 1, increments
    non-negative), such as the worked example's paid patterns; on a
    downward-running pattern the increments go negative and the sum is not
    a duration.
    """
    h = increments(f)
    return float(np.arange(1, h.size + 1, dtype=float) @ h)


def _slope_pieces(n):
    """Centred regression weights (m - mbar) for m = 1..n+1, and the constant S."""
    m = np.arange(1, n + 2, dtype=float)
    centred = m - (n + 2) / 2.0
    S = n * (n + 1) * (n + 2) / 12.0
    return centred, S


def truncated_slope(f):
    """beta-star: the slope of the truncated increments against development time."""
    f = np.asarray(f, dtype=float)
    h_plus = np.maximum(increments(f), 0.0)
    centred, S = _slope_pieces(f.size)
    return float(centred @ h_plus / S)


def sigmoid(x):
    return expit(x)


def shift_value(f):
    """J_shift of eq:shift-penalty: the sigmoid of the truncated slope."""
    return float(sigmoid(truncated_slope(f)))


def shift_gradient(f):
    """The full analytic gradient of eq:dshift.

    Code translation of eq:dbetastar for ratio index j (paper j + 1):
    dbeta[j] = (centred[j+1] * d[j+1] / f[j]^2 * 1{h[j+1] > 0}
                - cum[j] / f[j]) / S,
    with cum[j] = sum_{p <= j} centred[p] * h_plus[p] - the collected sum over
    earlier increments, which must not be dropped.
    """
    f = np.asarray(f, dtype=float)
    n = f.size
    d = percentage_developed(f)
    h = increments(f)
    h_plus = np.maximum(h, 0.0)
    centred, S = _slope_pieces(n)
    cum = np.cumsum(centred * h_plus)[:n]
    dbeta = (centred[1:] * d[1:] / f ** 2 * (h[1:] > 0.0) - cum / f) / S
    s = sigmoid(float(centred @ h_plus / S))
    return s * (1.0 - s) * dbeta
