"""The two-stage worked example, as one reusable engine.

Stage one trains the incurred fit (rho and both alpha weights at gamma = 1)
against the industry incurred pattern. Stage two trains the same loop on
the paid triangle against a companion reference, beside the unpenalised
paid baseline. At each validation split the companion is rebuilt from the
data available by that date: the peer pattern is recomputed, incurred is
refitted with stage one's selected hyperparameters, and the result is
converted to paid. The final-valuation incurred fit supplies the companion
used for booking. The declared prospective branch re-times the trained paid fit by
a declared pattern drift; nothing in it is trained.

"""

from supervisedcl import drift, objective, penalties, reserves, training
from triangledata import companion




def stage_one(incurred, reference_incurred, rhos, alphas, k=2, n_splits=1,
              score_decay=1.0):
    """Train the incurred fit; return the grid, the selection and the errors."""
    rhos, alphas = list(rhos), list(alphas)
    records = training.grid_search(
        incurred, reference_incurred, rhos, [1.0], alphas, alphas,
        k=k, n_splits=n_splits, score_decay=score_decay)
    best = training.select_hyperparameters(records)
    # The baseline comparator is the neutral VWCL fit (rho = 1, no
    # penalties), which is deliberately not a grid candidate; score it on
    # the same hold-out splits separately.
    baseline_score = training.grid_search(
        incurred, reference_incurred, [1.0], [1.0], [0.0], [0.0],
        k=k, n_splits=n_splits, score_decay=score_decay)[0]["score"]
    fitted = objective.solve_core(
        incurred, rho=best["rho"], gamma=1.0, alpha_ref=best["alpha_ref"],
        alpha_smooth=best["alpha_smooth"], reference=reference_incurred)
    baseline_fitted = objective.solve_core(incurred)
    result = {
        "records": records,
        "best": best,
        "baseline_score": baseline_score,
        "oos_improvement": 1.0 - best["score"] / baseline_score,
        "fitted": fitted,
        "baseline_fitted": baseline_fitted,
        "true_total": sum(reserves.true_reserves(incurred).values()),
        "baseline_error": reserves.ultimate_error(incurred, baseline_fitted),
        "trained_error": reserves.ultimate_error(incurred, fitted),
    }
    return result


def declared_drift(paid, fitted, months, family="logit"):
    """The declared prospective branch: the trained paid fit re-timed.

    Nothing here is trained. ``months`` is a declared constant - a stated
    view about future settlement, positive for lengthening - and the drift
    strength d is solved so the pattern-drift warp of the drift section
    moves the trained fit's mean settlement time by exactly that amount
    (development periods are years on Schedule P). The warped pattern's
    booked reserve is returned beside the drift strength and both mean
    settlement times, so the interpretable size of the declared view is
    exported by the pipeline rather than hand-computed.
    """
    d = drift.declared_drift(fitted, months, family=family)
    drifted = drift.drifted_ratios(fitted, d, family=family)
    trained_time = penalties.mean_settlement_time(fitted)
    drifted_time = penalties.mean_settlement_time(drifted)
    return {
        "months": months,
        "d": d,
        "fitted": drifted,
        "trained_mean_time_years": trained_time,
        "mean_time_years": drifted_time,
        "delta_months": (drifted_time - trained_time) * 12.0,
        "row": {"reserve": sum(reserves.reserves(paid, drifted).values()),
                "error": reserves.ultimate_error(paid, drifted)},
    }


def refit_companion(reduced_paid, reduced_incurred, selected, peer_reference):
    """Reconstruct the companion at one date, conditional on stage one's weights."""
    fitted = objective.solve_core(
        reduced_incurred, rho=selected["rho"], gamma=selected["gamma"],
        alpha_ref=selected["alpha_ref"], alpha_smooth=selected["alpha_smooth"],
        reference=peer_reference)
    return companion.companion_reference(reduced_paid, reduced_incurred, fitted)


def stage_two(paid, incurred, incurred_stage, peer_reference_at, rhos, alphas,
              k=2, n_splits=1, score_decay=1.0):
    """The paid stage: the companion-referenced training loop beside the baseline.

    At each paid split, refit incurred with its previously selected weights
    and the peer pattern supplied for that calendar date. The full-valuation
    incurred fit supplies the companion for booking.
    """
    rhos, alphas = list(rhos), list(alphas)
    fdot = companion.companion_reference(paid, incurred, incurred_stage["fitted"])

    def split_reference(cutoff, reduced_paid):
        reduced_incurred = training.truncate_at(incurred, cutoff)
        return refit_companion(reduced_paid, reduced_incurred, incurred_stage["best"],
                               peer_reference_at(cutoff))

    records = training.grid_search(
        paid, split_reference, rhos, [1.0], alphas, alphas,
        k=k, n_splits=n_splits, score_decay=score_decay)
    best = training.select_hyperparameters(records)

    baseline_fitted = objective.solve_core(paid)
    fitted = objective.solve_core(
        paid, rho=best["rho"], gamma=1.0, alpha_ref=best["alpha_ref"],
        alpha_smooth=best["alpha_smooth"], reference=fdot)

    def row(fitted_pattern, **extra):
        total = sum(reserves.reserves(paid, fitted_pattern).values())
        return {"reserve": total,
                "error": reserves.ultimate_error(paid, fitted_pattern),
                **extra}

    result = {
        "fdot": fdot,
        "records": records,
        "best": best,
        "true_total": sum(reserves.true_reserves(paid).values()),
        "fitted": {"baseline": baseline_fitted, "trained": fitted},
        "rows": {
            "baseline": row(baseline_fitted),
            "trained": row(fitted, rho=best["rho"],
                           alpha_ref=best["alpha_ref"],
                           alpha_smooth=best["alpha_smooth"]),
        },
    }
    return result
