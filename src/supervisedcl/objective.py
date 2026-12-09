"""The assembled objective: closed-form solve and numeric minimisation.

The core objective (empirical loss plus reference and smoothness penalties)
is strictly convex and solves in one linear system, eq:normal-equations. The
shift extension gives up the closed form; minimise() runs L-BFGS-B on the
full objective with the analytic gradient, warm-started from the core
solution at the same (rho, gamma, alpha_ref, alpha_smooth).
"""

import numpy as np
from scipy import optimize

from supervisedcl import penalties, weights


def _prepare(source, rho, gamma, alpha_ref, alpha_smooth, reference):
    """Common assembly: weights, empirical solution, reference and D matrix."""
    if alpha_ref < 0.0 or alpha_smooth < 0.0:
        raise ValueError("alpha_ref and alpha_smooth must be non-negative")
    observations = source if isinstance(source, list) else weights.dev_observations(source)
    w = weights.weight_arrays(observations, rho, gamma)
    W = weights.totals(w)
    fb = weights.fbar(observations, w)
    n = W.size
    if reference is None:
        if alpha_ref != 0.0:
            raise ValueError("alpha_ref > 0 needs a reference pattern")
        fdot = np.zeros(n)
    else:
        fdot = np.asarray(reference, dtype=float)
        if fdot.size < n:
            raise ValueError(
                f"reference pattern has {fdot.size} ratios, need at least {n}")
        fdot = fdot[:n]
    D = weights.second_difference(n)
    return W, fb, fdot, D


def solve_core(source, rho=1.0, gamma=1.0, alpha_ref=0.0, alpha_smooth=0.0,
               reference=None):
    """The single linear solve of the normal equations (eq:normal-equations).

    source is a Triangle or a prepared list from weights.dev_observations.
    """
    W, fb, fdot, D = _prepare(source, rho, gamma, alpha_ref, alpha_smooth, reference)
    W_tilde = W[1:-1]
    A = (1.0 + alpha_ref) * np.diag(W) + alpha_smooth * D.T @ (W_tilde[:, None] * D)
    b = W * (fb + alpha_ref * fdot)
    return np.linalg.solve(A, b)


def objective_value(source, f, rho=1.0, gamma=1.0, alpha_ref=0.0,
                    alpha_smooth=0.0, alpha_shift=0.0, alpha_log_shift=0.0,
                    reference=None, rotation_transform="log"):
    """The full assembled objective evaluated at f.

    The empirical term is the full weighted loss sum_ij w_ij (f_ij - f_j)^2 of
    eq:weighted-loss, not the compressed quadratic form the solver uses; the
    two differ by an additive constant free of f (Appendix A), so they share
    the same minimiser, and this is the loss the paper writes down. With
    alpha_shift != 0 the shift term of eq:shift-penalty is included, matching
    what minimise() optimises.
    """
    observations = source if isinstance(source, list) else weights.dev_observations(source)
    W, _, fdot, D = _prepare(observations, rho, gamma, alpha_ref, alpha_smooth, reference)
    f = np.asarray(f, dtype=float)
    w = weights.weight_arrays(observations, rho, gamma)
    value = sum(
        float((w_j * (obs.ratios - f_j) ** 2).sum())
        for obs, w_j, f_j in zip(observations, w, f))
    if alpha_ref:
        value += alpha_ref * penalties.reference_value(f, fdot, W)
    if alpha_smooth:
        value += alpha_smooth * penalties.smoothness_value(f, D, W[1:-1])
    if alpha_shift:
        value += alpha_shift * penalties.shift_value(f)
    if alpha_log_shift:
        value += alpha_log_shift * penalties.log_shift_value(f, rotation_transform)
    return value


def minimise(source, rho=1.0, gamma=1.0, alpha_ref=0.0, alpha_smooth=0.0,
             alpha_shift=0.0, alpha_log_shift=0.0, reference=None,
             lower_bound=1e-3, maxiter=1000, rotation_transform="log",
             maxls=20, rotation_weighting="quadratic-both"):
    """L-BFGS-B on the full objective, warm-started from the core solution.

    alpha_shift may take either sign: positive rewards earlier payout,
    negative later. alpha_log_shift weights the rotation penalty, which
    takes the same sign convention - see penalties.rotation_slope. The
    rotation statistic is not scale-free: at large weights it inflates the
    projected ultimate rather than re-timing the pattern, so check
    sum_j dlog f_j against the unpenalised fit before reading a rotated
    solve as a re-timing. Raises RuntimeError rather than returning a
    non-converged iterate silently.

    rotation_transform picks the rotation penalty's g from
    penalties.TRANSFORMS. The "excess" transform's derivative jumps at
    f = 1 + eps, which makes the default line search fail intermittently
    (ABNORMAL terminations); pass maxls=60 with it. maxls is scipy's
    default of 20 otherwise.

    rotation_weighting picks the regression weights of the rotation slope
    (numerator, denominator and centring). The paper's eq:rotate-slope is
    "quadratic-both", omega_j = (n - j + 1)^2 W_j: the empirical-loss
    total times the squared number of periods that follow, the ratio's
    footprint in the triangle. The alternatives tried on the way there are
    kept: None (unweighted), "empirical" (W_j), "linear" (n - j + 1),
    "both" ((n - j + 1) W_j) and "quadratic" ((n - j + 1)^2).
    alpha_log_shift is not comparable between the forms.
    """
    W, fb, fdot, D = _prepare(source, rho, gamma, alpha_ref, alpha_smooth, reference)
    rotation_W = penalties.rotation_weights(rotation_weighting, W)
    W_tilde = W[1:-1]
    start = np.linalg.solve(
        (1.0 + alpha_ref) * np.diag(W) + alpha_smooth * D.T @ (W_tilde[:, None] * D),
        W * (fb + alpha_ref * fdot))

    def value_and_gradient(f):
        residual = f - fb
        value = float(residual @ (W * residual))
        gradient = 2.0 * W * residual
        if alpha_ref:
            value += alpha_ref * penalties.reference_value(f, fdot, W)
            gradient += alpha_ref * penalties.reference_gradient(f, fdot, W)
        if alpha_smooth:
            value += alpha_smooth * penalties.smoothness_value(f, D, W_tilde)
            gradient += alpha_smooth * penalties.smoothness_gradient(f, D, W_tilde)
        if alpha_shift:
            value += alpha_shift * penalties.shift_value(f)
            gradient += alpha_shift * penalties.shift_gradient(f)
        if alpha_log_shift:
            value += alpha_log_shift * penalties.log_shift_value(
                f, rotation_transform, rotation_W)
            gradient += alpha_log_shift * penalties.log_shift_gradient(
                f, rotation_transform, rotation_W)
        return value, gradient

    result = optimize.minimize(
        value_and_gradient, start, jac=True, method="L-BFGS-B",
        bounds=[(lower_bound, None)] * start.size,
        options={"maxiter": maxiter, "maxls": maxls})
    if not result.success:
        raise RuntimeError(f"L-BFGS-B did not converge: {result.message}")
    return result.x
