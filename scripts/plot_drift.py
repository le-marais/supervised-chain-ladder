"""fig:drift - pattern drift, both directions, in two panels.

    python scripts/plot_drift.py

Left panel: the fitted development ratios on a log scale with plain
decimal ticks, the object the warp re-times. Right panel: the cumulative
percentage developed implied by the fitted ratios: the baseline against
the drifted patterns f*(d) under the log-odds warp.
The warp shifts normalised development age by d on the logit scale with
both endpoints fixed, so d > 0 reads the fitted pattern at older ages
(accelerated development, the profile lifts) and d < 0 at younger ages
(decelerated, the profile sags), while every pattern still develops to
one at the final period - drift redistributes development across periods
without changing the total. The two directions are exact inverses: the
warp at -d undoes the warp at d.

Unlike the shift figure there is no refitting: the baseline is fitted
once and the drifted curves are pure re-timings of it, which is the
point - the adjustment acts after the objective has done its work.

The two panels draw the synthetic book at different resolutions. The
ratio panel uses the annual aggregation (common.mechanism_triangle_annual)
that plot_shift.py and plot_rotate.py draw: at monthly resolution the
first-month ratio forces the ratio axis to span 1 to ~5.6 and the
drifted ratios are legible only in the cumulative profile. The profile
panel uses the full monthly book over its 120 development periods, where
the re-timing is smooth enough to read as a curve rather than a
ten-point polyline. Because the warp acts on normalised development age,
the same d reads the same way at either resolution.

The illustrated strengths are +-0.5 rather than the +-1 first drawn. On
the monthly book d = 1 re-times mean settlement from 20.3 months to 10.3
and 36.5 - halving and near-doubling it - which reads as a different
book rather than as a book settling somewhat faster; +-0.5 gives 14.5
and 27.6 months (2.35 and 3.20 years on the annual aggregation, against
2.66), and sits beside the 0.42 the worked example's paid stage actually
selects. The figure illustrates the mechanism, so it
is drawn at a strength a reader would recognise as drift.
"""

import argparse

import common
import numpy as np

import figstyle
from supervisedcl import drift, objective, penalties, weights


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d-accelerated", type=float, default=0.5)
    parser.add_argument("--d-decelerated", type=float, default=-0.5)
    args = parser.parse_args(argv)

    def fit_and_drift(triangle):
        baseline = objective.solve_core(weights.dev_observations(triangle))
        return (
            drift.drifted_ratios(baseline, args.d_accelerated, family="logit"),
            drift.drifted_ratios(baseline, args.d_decelerated, family="logit"),
            baseline,
        )

    annual = fit_and_drift(common.mechanism_triangle_annual())
    monthly = fit_and_drift(common.mechanism_triangle())

    for unit, fits in (("years", annual), ("months", monthly)):
        for name, fitted in zip(("accelerated", "decelerated", "baseline"), fits):
            print(f"mean settlement time ({name}, {unit}): "
                  f"{penalties.mean_settlement_time(np.maximum(fitted, 1.0)):.3f}")

    figstyle.use_paper_style()
    # Two panels at the geometry of fig:shift and fig:rotate: included at
    # 0.95\textwidth = 6.17in, so each panel is drawn at 3.09in.
    fig, (ratios_ax, profile_ax) = figstyle.new_figure(
        width=3.09, height_ratio=0.85, ncols=2)
    # Drifted profiles first, baseline last and dashed, as in plot_shift.py:
    # near both endpoints the three curves coincide by construction, so the
    # baseline must stay visible rather than painted over.
    styles = (
        (figstyle.CLASS_STYLE["WorkComp"].colour, "-",
         rf"$d = {args.d_accelerated:g}$ (accelerated)"),
        (figstyle.CLASS_STYLE["MedMal"].colour, "-",
         rf"$d = {args.d_decelerated:g}$ (decelerated)"),
        (figstyle.INK_PRIMARY, "--", "baseline ($d = 0$)"),
    )
    for fitted, (colour, style, label) in zip(annual, styles):
        ratios_ax.plot(np.arange(1, fitted.size + 1), fitted, color=colour,
                       linewidth=1.0, linestyle=style, label=label)
    for fitted, (colour, style, label) in zip(monthly, styles):
        profile = penalties.percentage_developed(fitted)
        profile_ax.plot(np.arange(1, profile.size + 1), profile, color=colour,
                        linewidth=1.0, linestyle=style, label=label)
    ratios_ax.set_yscale("log")
    # Plain decimals on the log scale, as in plot_shift.py. The annual
    # ratios run 1 to ~3.1 (the first year, under acceleration), one tick
    # further than the shift figure's.
    ratios_ax.set_yticks([1, 1.2, 1.5, 2, 2.5, 3])
    ratios_ax.set_yticklabels(["1", "1.2", "1.5", "2", "2.5", "3"])
    ratios_ax.yaxis.minorticks_off()
    ratios_ax.set_ylabel("Development ratio")
    profile_ax.set_ylabel("Cumulative percentage developed")
    ratios_ax.set_xlabel("Development period (years)")
    profile_ax.set_xlabel("Development period (months)")
    for ax in (ratios_ax, profile_ax):
        figstyle.style_axes(ax)
    profile_ax.legend(frameon=False)
    figstyle.save(fig, common.IMAGES, "drift")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
