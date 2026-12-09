"""fig:paid-patterns - the paid ratios with the patterns overlaid.

    python scripts/plot_paid_patterns.py

Writes paid-patterns.pdf and .png into the paper's images/ folder. The
individual paid development ratios f_ij of the worked dataset sit behind
four patterns: the unpenalised VWCL pattern (the volume-weighted average),
the trained pattern at the selected hyperparameters, the raw companion
reference derived from the trained incurred pattern - the declared input
the paid training weighs the fit towards - and the declared prospective
adjustment, the trained pattern re-timed by the declared drift. The
trained, declared and companion patterns are read from results/worked-example.json -
the committed record of the worked example - and the VWCL pattern is
recomputed and checked against that record, so the figure cannot quietly
drift from the numbers the paper quotes.

Like fig:incurred-patterns the ratio axis is linear: the paid ratios start
near 1.3 and decay towards one, a range a log axis would not improve.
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
    parser.add_argument("--stem", default="paid-patterns",
                        help="output file stem (without extension)")
    args = parser.parse_args(argv)

    payload = json.loads(args.results.read_text(encoding="utf-8"))
    line = payload["company"]["line"]
    class_id = payload["company"]["class_id"]
    paid, _ = common.worked_dataset(line, class_id)
    observations = weights.dev_observations(paid)
    colour_for = common.calendar_period_colours(
        common.calendar_periods(paid, common.ORIGIN_LABELLED))

    # The trained line is the fit at the selected weights, matching the
    # booked "Trained paid pattern" row of the paper's reserve table; the
    # declared line is that fit re-timed by the declared drift.
    trained = np.array(payload["stage2"]["fitted"])
    declared = np.array(payload["stage2"]["declared_drift"]["fitted"])
    fdot = np.array(payload["stage2"]["fdot"])
    vwcl = objective.solve_core(paid)
    if not np.allclose(vwcl, payload["stage2"]["baseline_fitted"]):
        raise SystemExit(
            "the recomputed VWCL fit disagrees with results/worked-example.json; "
            "rerun run_worked_example.py before plotting")

    figstyle.use_paper_style()
    # Same shortened panel as fig:incurred-patterns, its incurred twin, so
    # the pair read at the same scale under the worked example's float
    # barriers.
    fig, ax = figstyle.new_figure(height_ratio=0.62)
    common.scatter_ratios_by_calendar(ax, paid, colour_for,
                                      common.ORIGIN_LABELLED)
    periods = np.arange(1, len(observations) + 1)
    # The companion reference is a declared input rather than a fit, so it
    # is dashed, the same convention as fig:incurred-patterns' reference.
    ax.plot(periods, fdot[:len(periods)],
            color=common.PATTERN_COLOURS["reference"],
            linewidth=1.0, linestyle="--", zorder=3,
            label="Companion reference")
    ax.plot(periods, vwcl, color=figstyle.INK_PRIMARY, linewidth=1.0,
            zorder=3, label="VWCL pattern")
    ax.plot(periods, trained, color=common.PATTERN_COLOURS["trained"],
            linewidth=1.2, zorder=4, label="Trained pattern")
    # The declared prospective adjustment is a stated view rather than a
    # fit the data selected, so like the reference it is non-solid:
    # dash-dotted, to keep it apart from the dashed companion reference.
    ax.plot(periods, declared, color=common.PATTERN_COLOURS["declared"],
            linewidth=1.2, linestyle="-.", zorder=4,
            label="Declared prospective adjustment")
    ax.set_xlabel("Development period (years)")
    ax.set_ylabel("Development ratio")
    ax.legend(frameon=False)
    figstyle.style_axes(ax)
    common.year_colourbar(fig, ax, colour_for)
    figstyle.save(fig, args.out_dir or common.IMAGES, args.stem)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
