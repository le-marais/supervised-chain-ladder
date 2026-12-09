"""The diagonal hold-out training loop of Section 9.

Split s trains on the triangle as it stood s + k calendar diagonals before
the valuation date, then scores every observed one-step transition ahead of
that rolled-back valuation: each pair of consecutive observed cells
(C_ij, C_ij+1) whose target lies ahead of the split's valuation is scored
as a squared standardised one-step residual
(C_ij+1 - C_ij * fhat_j)^2 / (C_ij * sigma_j^2) - the squared error under
the fitted factor, weighted by the Mack one-step conditional precision at
the target's predecessor. The predecessor is the actual observed cell even
when it is itself ahead of the split's valuation (teacher forcing), so each
transition is scored on its own and an error in one diagonal cannot
compound into the diagonals after it. The per-split score is the mean
squared standardised residual - dimensionless, so splits of very different
sizes and eras are directly comparable, and a value near one means errors
consistent with the variance model. Transitions beyond the reduced
pattern's reach are left unscored - a declared choice: no tail factor is
assumed for transitions the reduced triangle never observed.

The standardising variances sigma_j are candidate- and split-independent:
Mack's estimator on the FULL triangle's unpenalised VWCL residuals, then a
dof-weighted linear fit of log sigma_j in j read at every period -
smoothing the noisy single-dof estimates and extrapolating to periods with
none of their own. One fixed standardisation for the whole loop, never a
candidate's own residual variance, so no candidate grades itself;
estimating it from the full triangle leaks the held-out diagonals into the
standardisation, a disclosed convention accepted for consistency of the
weighting across splits and candidates.

Across splits the per-split scores are combined by a declared decay:
score = sum_s score_decay^s * score_s / sum_s score_decay^s, so deeper
roll-backs - whose fits are older and further from the true valuation
date - count less. The decay is one fixed constant for every grid
candidate, never a candidate's own trained rho, so the combined score stays
a single measure across the grid. score_decay = 1 recovers the plain mean.
"""

import csv
import itertools

import numpy as np

from supervisedcl import objective, weights


def _newest_diagonal(triangle):
    return max(key + len(values) - 1 for key, values in triangle.observed)


def truncate(triangle, drop):
    """The triangle as it stood `drop` calendar diagonals ago."""
    if drop < 0:
        raise ValueError(f"drop must be non-negative, got {drop}")
    return truncate_at(triangle, _newest_diagonal(triangle) - drop)


def truncate_at(triangle, cut):
    """Observed cells available through the given calendar period."""
    observed = []
    for key, values in triangle.observed:
        keep = cut - key + 1
        if keep > 0:
            observed.append((key, list(values[:keep])))
    return type(triangle)(observed=observed, future=[])


def holdout_ratios(triangle, k, s=0):
    """The held-out ratios of split s: (dev index, ratio, preceding volume).

    A ratio (row, j) is held out when its target cell C_{row, j+1} falls in
    the k diagonals behind the split's valuation diagonal.
    """
    newest = _newest_diagonal(triangle) - s
    out = []
    for key, values in triangle.observed:
        for j in range(len(values) - 1):
            if newest - k < key + j + 1 <= newest and values[j] != 0.0:
                out.append((j, values[j + 1] / values[j], values[j]))
    return out


def projection_targets(triangle, drop):
    """The one-step transitions ahead of the rolled-back valuation.

    Per transition: (dev index, actual predecessor C_ij, actual target
    C_ij+1), for every pair of consecutive observed cells whose target lies
    ahead of the valuation date rolled back ``drop`` diagonals and whose
    predecessor is positive. The predecessor is the actual cell even when it
    is itself ahead of that valuation (teacher forcing).
    """
    cut = _newest_diagonal(triangle) - drop
    out = []
    for key, values in triangle.observed:
        for j in range(len(values) - 1):
            if key + j + 1 > cut and values[j] > 0.0:
                out.append((j, values[j], values[j + 1]))
    return out


def standardising_sigmas(triangle):
    """sigma_j per development period, the loop's fixed standardising variances.

    Mack's estimator on the triangle's own unpenalised VWCL residuals gives
    a raw estimate for every period with at least one degree of freedom and
    a positive spread; a dof-weighted linear fit of log sigma_j in j then
    replaces the raw series - smoothing the noisy single-dof estimates and
    extrapolating to the periods with none of their own - extending to the
    whole series the log-linear extrapolation Mack 1993 suggests for the
    final member. Strictly positive everywhere by construction: zero raw
    estimates simply drop out of the fit, so exactly-run-off periods need
    no convention of their own. With a single usable estimate the curve is
    constant; with none it is an error.
    """
    observations = weights.dev_observations(triangle)
    baseline = objective.solve_core(triangle)
    points = []
    for j, dev in enumerate(observations):
        dof = dev.ratios.size - 1
        if dof >= 1:
            s2 = float((dev.volumes * (dev.ratios - baseline[j]) ** 2).sum() / dof)
            if s2 > 0.0:
                points.append((j, np.log(np.sqrt(s2)), dof))
    if not points:
        raise ValueError("no sigma estimable on this triangle")
    js = np.array([p[0] for p in points], dtype=float)
    logs = np.array([p[1] for p in points])
    dofs = np.array([p[2] for p in points], dtype=float)
    if len(points) >= 2 and np.ptp(js) > 0:
        slope, intercept = np.polyfit(js, logs, 1, w=np.sqrt(dofs))
    else:
        slope, intercept = 0.0, float(np.average(logs, weights=dofs))
    n = len(observations)
    return np.exp(intercept + slope * np.arange(n, dtype=float))


def projection_score(targets, fitted, sigma):
    """The mean squared one-step standardised residual over the transitions.

    Each transition is scored from its actual predecessor:
    (actual - previous * fitted_j)^2 / (previous * sigma_j^2), the Mack
    one-step conditional precision at the predecessor. Transitions beyond
    the fitted pattern's end are left unscored: no tail factor is assumed.
    """
    total = 0.0
    count = 0
    for j, previous, actual in targets:
        if j >= len(fitted):
            continue
        total += (actual - previous * fitted[j]) ** 2 / (
            previous * sigma[j] ** 2)
        count += 1
    if count == 0:
        raise ValueError("no scorable transition")
    return total / count


def split_score(triangle, fitted, k, s=0):
    """The one-step standardised score for split s."""
    sigma = standardising_sigmas(triangle)
    try:
        return projection_score(projection_targets(triangle, s + k), fitted, sigma)
    except ValueError:
        raise ValueError(f"split s={s}, k={k} leaves no scorable transition")


FIELDS = ("rho", "gamma", "alpha_ref", "alpha_smooth", "score")


def combine_scores(scores, score_decay):
    """The decay-weighted average of the per-split scores, split 0 newest."""
    if not 0.0 < score_decay <= 1.0:
        raise ValueError(f"score_decay must be in (0, 1], got {score_decay}")
    decays = score_decay ** np.arange(len(scores))
    return float((decays * np.asarray(scores)).sum() / decays.sum())


def prepare_splits(triangle, k, n_splits, reference=None):
    """Prepare observations, targets, variances and reference for each split.

    The split's training observations and scored transitions depend only on
    the split, and the standardising variances - computed once from the full
    triangle - on nothing at all, so the grid search prepares them once here
    and reuses them across its whole grid. One preparation path is what
    keeps the per-split score a single fixed measure for every candidate.
    """
    sigma = standardising_sigmas(triangle)
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    newest = _newest_diagonal(triangle)
    prepared = []
    for s in range(n_splits):
        cutoff = newest - (s + k)
        reduced = truncate_at(triangle, cutoff)
        split_ref = reference(cutoff, reduced) if callable(reference) else reference
        observations = weights.dev_observations(reduced)
        targets = projection_targets(triangle, s + k)
        prepared.append((s, observations, targets, sigma, split_ref))
    return prepared


def grid_search(triangle, reference, rhos, gammas, alpha_refs, alpha_smooths,
                k, n_splits, score_decay=1.0, progress=None):
    """Score every hyperparameter combination on the combined hold-out splits.

    A candidate is a point (rho, gamma, alpha_ref, alpha_smooth) of the
    grid. The reference can be a fixed pattern or a function of the inclusive
    cutoff and reduced triangle, evaluated once per split alongside the
    training observations and scored transitions.
    """
    prepared = prepare_splits(triangle, k, n_splits, reference)

    records = []
    combinations = itertools.product(rhos, gammas, alpha_refs, alpha_smooths)
    for index, (rho, gamma, a_ref, a_smooth) in enumerate(combinations):
        scores = []
        for s, observations, targets, sigma, split_ref in prepared:
            fitted = objective.solve_core(
                observations, rho=rho, gamma=gamma,
                alpha_ref=a_ref, alpha_smooth=a_smooth, reference=split_ref)
            try:
                scores.append(projection_score(targets, fitted, sigma))
            except ValueError:
                raise ValueError(
                    f"split s={s}, k={k} leaves no scorable transition")
        record = {"rho": rho, "gamma": gamma, "alpha_ref": a_ref,
                  "alpha_smooth": a_smooth,
                  "score": combine_scores(scores, score_decay)}
        records.append(record)
        if progress is not None:
            progress(index, record)
    return records


def write_scores(records, path, provenance=""):
    """Cache the grid's scores as CSV, provenance in a leading comment line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        if provenance:
            handle.write(f"# {provenance}\n")
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)


def read_scores(path):
    """Read the cached scores back; every field comes back as float."""
    with open(path, newline="", encoding="utf-8") as handle:
        lines = [line for line in handle if not line.startswith("#")]
    return [{key: float(value) for key, value in row.items()}
            for row in csv.DictReader(lines)]


def select_hyperparameters(records):
    """The record with the smallest held-out score."""
    return min(records, key=lambda record: record["score"])
