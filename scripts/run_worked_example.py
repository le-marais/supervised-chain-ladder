"""Every number of the paper's worked example -> results/worked-example.json.

    python scripts/run_worked_example.py

Runs both stages of the worked example on the chosen company. The incurred
stage trains (rho, alpha_ref, alpha_smooth) at gamma = 1 against the
declared industry pattern (the line's faster-reporting half). The paid stage trains the same grid against a
companion reference rebuilt at each validation split from the data
available by that date (dated peer pattern, incurred refitted at the
selected incurred hyperparameters), beside the unpenalised paid baseline.
Booking uses the companion built from the final-valuation incurred fit. Selection is the argmin over each stage's
declared grid. The declared prospective branch then re-times the trained
paid fit by a declared pattern drift (common.DECLARED_DRIFT_MONTHS of
settlement lengthening); nothing in it is trained. The whole-line
aggregate is also scored on the incurred stage's protocol, as the paper's
mis-matched-benchmark contrast (stage1.whole_line). Writes the stage-one
grid to results/grid-scores.csv (read by plot_validation_surface.py) and
every number the paper quotes to results/worked-example.json.
"""

import argparse
import json
from pathlib import Path

import common
import numpy as np

from supervisedcl import reserves, training, twostage
from triangledata import candidates


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--line", default=common.LINE)
    parser.add_argument("--class-id", type=int, default=common.CLASS_ID)
    parser.add_argument("--k", type=int, default=common.HOLDOUT_K)
    parser.add_argument("--splits", type=int, default=common.HOLDOUT_SPLITS)
    parser.add_argument("--score-rho", type=float, default=common.SCORE_RHO)
    parser.add_argument("--drift-months", type=float,
                        default=common.DECLARED_DRIFT_MONTHS)
    parser.add_argument("--scores", type=Path,
                        default=common.RESULTS / "grid-scores.csv")
    parser.add_argument("--out", type=Path,
                        default=common.RESULTS / "worked-example.json")
    args = parser.parse_args(argv)

    paid, incurred = common.worked_dataset(args.line, args.class_id)
    peers = common.reference_benchmarks(args.line, args.class_id)
    whole_line = common.industry_benchmarks(args.line, args.class_id)
    n_peers = len(common.reference_ids(args.line, args.class_id))
    rhos, alphas = list(common.RHO_GRID), list(common.ALPHA_GRID)

    one = twostage.stage_one(incurred, peers.reference_incurred,
                             rhos=rhos, alphas=alphas, k=args.k,
                             n_splits=args.splits, score_decay=args.score_rho)

    def peer_reference_at(cutoff):
        return common.reference_benchmarks(args.line, args.class_id, cutoff).reference_incurred

    two = twostage.stage_two(paid, incurred, one, peer_reference_at,
                             rhos=rhos, alphas=alphas, k=args.k,
                             n_splits=args.splits, score_decay=args.score_rho)
    # The declared prospective branch: the trained paid fit re-timed by the
    # declared drift (common.DECLARED_DRIFT_MONTHS); no retraining.
    declared = twostage.declared_drift(paid, two["fitted"]["trained"],
                                       args.drift_months)

    # The contrast the paper leans on: the same grid, same protocol, with
    # the whole-line aggregate as the reference instead of the peer group.
    whole_line_best = training.select_hyperparameters(training.grid_search(
        incurred, whole_line.reference_incurred, rhos, [1.0], alphas, alphas,
        k=args.k, n_splits=args.splits, score_decay=args.score_rho))

    provenance = (f"run_worked_example.py stage-1 incurred grid "
                  f"line={args.line} class_id={args.class_id} k={args.k} "
                  f"splits={args.splits} score_rho={args.score_rho} "
                  f"gamma=1.0 rho_grid={rhos[0]:g}-{rhos[-1]:g} "
                  f"alpha_grid={alphas[0]:g}-{alphas[-1]:g} "
                  f"reference=fast-reporting-half(n={n_peers})")
    training.write_scores(one["records"], args.scores, provenance)

    # The reserves table's summary: each projection option's total ultimate
    # and booked reserve, every reserve measured on the same paid basis
    # (projected ultimate minus cumulative paid at the valuation date), so
    # the incurred view's row is comparable with the paid rows, and the
    # reserve percentage error against the run-off that actually emerged.
    paid_latest = sum(values[-1] for _, values in paid.observed)
    actual_ultimate = sum(reserves.true_ultimates(paid).values())
    actual_reserve = actual_ultimate - paid_latest

    def option(triangle, fitted):
        ultimate = sum(reserves.ultimate_losses(triangle, fitted).values())
        reserve = ultimate - paid_latest
        return {"ultimate": ultimate, "reserve": reserve,
                "reserve_error": reserve / actual_reserve - 1.0}

    summary = {
        "paid_latest": paid_latest,
        "actual": {"ultimate": actual_ultimate, "reserve": actual_reserve},
        "vwcl_incurred": option(incurred, one["baseline_fitted"]),
        "trained_incurred": option(incurred, one["fitted"]),
        "vwcl_paid": option(paid, two["fitted"]["baseline"]),
        "trained_paid": option(paid, two["fitted"]["trained"]),
        "declared_paid": option(paid, declared["fitted"]),
    }

    baseline_error = two["rows"]["baseline"]["error"]
    payload = {
        "company": {"line": args.line, "class_id": args.class_id},
        "holdout": {"k": args.k, "splits": args.splits,
                    "score_rho": args.score_rho},
        "reference": {"kind": "fast-reporting-half", "n_peers": n_peers,
                      "class_ids": list(common.reference_ids(args.line, args.class_id))},
        "stage1": {
            "selected": one["best"],
            "baseline_score": one["baseline_score"],
            "oos_improvement": one["oos_improvement"],
            "errors": {"baseline": one["baseline_error"],
                       "trained": one["trained_error"]},
            "true_total": one["true_total"],
            "fitted": one["fitted"].tolist(),
            "baseline_fitted": one["baseline_fitted"].tolist(),
            "reference_incurred": np.asarray(
                peers.reference_incurred).tolist(),
            "whole_line_reference_incurred": np.asarray(
                whole_line.reference_incurred).tolist(),
            "whole_line": {"selected": whole_line_best},
        },
        "stage2": {
            "validation_reference": "companion refitted at each split with fixed incurred hyperparameters",
            "fdot": two["fdot"].tolist(),
            "fitted_incurred_over_raw": (
                one["fitted"] / candidates.vw_ratios(incurred)).tolist(),
            "true_total": two["true_total"],
            "selected": two["best"],
            "fitted": two["fitted"]["trained"].tolist(),
            "baseline_fitted": two["fitted"]["baseline"].tolist(),
            "rows": two["rows"],
            "declared_drift": {
                "months": declared["months"],
                "d": declared["d"],
                "fitted": declared["fitted"].tolist(),
                "trained_mean_time_years": declared["trained_mean_time_years"],
                "mean_time_years": declared["mean_time_years"],
                "delta_months": declared["delta_months"],
                "row": declared["row"],
            },
            "summary": summary,
            "gap_closed": {
                name: 1.0 - abs(row["error"]) / abs(baseline_error)
                for name, row in two["rows"].items() if name != "baseline"},
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.scores} and {args.out}")
    print(json.dumps({"stage1_errors": payload["stage1"]["errors"],
                      "stage2_selected": two["best"],
                      "stage2_rows": {k: v["error"] for k, v in
                                      two["rows"].items()},
                      "declared_drift": {"d": declared["d"],
                                         "delta_months": declared["delta_months"],
                                         "error": declared["row"]["error"]},
                      "summary": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
