"""fig:incurred-patterns - the incurred ratios with the patterns overlaid.

    python scripts/plot_incurred_patterns.py

Writes incurred-patterns.pdf and .png into the paper's images/ folder. The
individual incurred development ratios f_ij of the worked dataset sit behind
three patterns: the unpenalised VWCL fit, the trained fit at the selected
hyperparameters, and the declared industry pattern the training weighs it
against. The trained and reference patterns are read from
results/worked-example.json - the committed record of the worked example -
and the VWCL fit is recomputed and checked against that record, so the
figure cannot quietly drift from the numbers the paper quotes.

The ratio axis is linear, unlike fig:running-triangle's log axis: incurred
ratios on this triangle live in a narrow band around one, where a log scale
buys nothing and costs its awkward ticks.
"""

import argparse
import json
from pathlib import Path

import common
import numpy as np

import figstyle
from supervisedcl import objective, weights


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path,
                        default=common.RESULTS / "worked-example.json")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="folder for the figure (default: the paper's images/)")
    parser.add_argument("--stem", default="incurred-patterns",
                        help="output file stem (without extension)")
    args = parser.parse_args(argv)

    payload = json.loads(args.results.read_text(encoding="utf-8"))
    line = payload["company"]["line"]
    class_id = payload["company"]["class_id"]
    _, incurred = common.worked_dataset(line, class_id)
    observations = weights.dev_observations(incurred)
    colour_for = common.calendar_period_colours(
        common.calendar_periods(incurred, common.ORIGIN_LABELLED))

    trained = np.array(payload["stage1"]["fitted"])
    reference = np.array(payload["stage1"]["reference_incurred"])
    vwcl = objective.solve_core(incurred)
    if not np.allclose(vwcl, payload["stage1"]["baseline_fitted"]):
        raise SystemExit(
            "the recomputed VWCL fit disagrees with results/worked-example.json; "
            "rerun run_worked_example.py before plotting")

    figstyle.use_paper_style()
    # Shorter than the default panel, to keep the worked example's floats
    # compact on the page.
    fig, ax = figstyle.new_figure(height_ratio=0.62)
    common.scatter_ratios_by_calendar(ax, incurred, colour_for,
                                      common.ORIGIN_LABELLED)
    periods = np.arange(1, len(observations) + 1)
    # The reference is a declared input rather than a fit, so it is dashed,
    # the same convention as the baselines of fig:decay and fig:smoothness.
    ax.plot(periods, reference, color=common.PATTERN_COLOURS["reference"],
            linewidth=1.0, linestyle="--", zorder=3, label="Industry pattern")
    ax.plot(periods, vwcl, color=figstyle.INK_PRIMARY, linewidth=1.0,
            zorder=3, label="VWCL pattern")
    ax.plot(periods, trained, color=common.PATTERN_COLOURS["trained"],
            linewidth=1.2, zorder=4, label="Trained pattern")
    ax.set_xlabel("Development period (years)")
    ax.set_ylabel("Development ratio")
    ax.legend(frameon=False)
    figstyle.style_axes(ax)
    common.year_colourbar(fig, ax, colour_for)
    figstyle.save(fig, args.out_dir or common.IMAGES, args.stem)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
