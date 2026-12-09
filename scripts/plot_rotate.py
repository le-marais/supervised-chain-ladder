"""fig:rotate - the rotation penalty, either sign, in two panels.

    python scripts/plot_rotate.py

Left panel: the fitted development ratios on a log scale with plain
decimal ticks, since the rotation acts on them directly, on the annual
aggregation of the synthetic book. Right panel: the cumulative
percentage developed under the same penalty refitted on the monthly
book, so the re-timing reads as a curve rather than a ten-point
polyline - the layout of plot_drift.py.
alpha_rot > 0 rotates the fitted ratio line clockwise (steepens its
decline), alpha_rot < 0 anticlockwise. Under the paper's sign
convention clockwise rewards earlier development and anticlockwise
later, but the realised timing is triangle-dependent: the flags and
legend are therefore named for the rotation direction, which the sign
fixes mechanically.

Like plot_shift.py the ratio panel fits and draws the annual
aggregation of the synthetic book (common.mechanism_triangle_annual):
at monthly resolution the first-month ratio forces the axis to span 1
to ~5.6 and the rotation is illegible.

The slope regression is weighted by omega_j = (n - j + 1)^2 W_j, the
paper's eq:rotate-slope: the empirical-loss total times the squared
number of periods that follow, the ratio's footprint in the triangle.
Under the plain g = ln x the penalty's pull per unit of f_j is 1/f_j,
which hands the rotation to the tail ratios near one; the weight puts
it back on the early periods where the slope is. The alternatives
tried (--weighting none, empirical, linear, both, quadratic) are kept
for comparison and can be rendered side by side with --stem.

Both directions are drawn at the same magnitude on each triangle,
alpha_rot = +-3e9 on the annual and +-4e9 on the monthly book. The
rotation statistic is NOT scale-free: sum_j dlog
f_j is the log of the ratio between the fitted and baseline ultimates,
zero only when the two halves of the rotation cancel. Under the
footprint weighting the clockwise fits are close to level-preserving
(annual ultimate x1.05, monthly x1.00); the anticlockwise fits lift the
annual ultimate by about a third and the monthly one by under 1%, so
read the annual anticlockwise curve as part rotation, part lift.

The transform is the recommended default g = ln x, matching the worked
example's declared adjustment.

The lower bound of one is load-bearing for the positive direction and
not for the negative. Without it the earlier-direction solve is
degenerate: driving tail ratios below one in the thin-weighted region
harvests the whole sigmoid reward at almost no data cost, and the fit
collapses. The bound is a declared assumption about gross paid patterns,
so the two directions of this penalty do not have equal standing.
"""

import argparse

import common
import numpy as np

import figstyle
from supervisedcl import objective, penalties, weights

TRANSFORM = "log"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    # Named for the rotation of the fitted ratio line, which the sign
    # fixes mechanically: a positive weight steepens the decline
    # (clockwise), a negative weight flattens it (anticlockwise). The
    # realised timing is triangle-dependent - here the clockwise fit
    # lifts the front against the pinned tail (MST 2.80 years, ultimate
    # x1.27) and the anticlockwise fit lifts the tail (MST 3.98, x1.21).
    parser.add_argument("--alpha-anticlockwise", type=float, default=-3e9)
    parser.add_argument("--alpha-clockwise", type=float, default=3e9)
    parser.add_argument("--alpha-anticlockwise-monthly", type=float,
                        default=-4e9)
    parser.add_argument("--alpha-clockwise-monthly", type=float,
                        default=4e9)
    parser.add_argument("--weighting", choices=("none", "empirical", "linear", "both",
                                 "quadratic", "quadratic-both"),
                        default="quadratic-both",
                        help="regression weights omega_j for the rotation "
                             "slope (numerator, denominator and centring); "
                             "the paper's is quadratic-both, "
                             "(n - j + 1)^2 W_j. The alphas are not "
                             "comparable across weightings")
    parser.add_argument("--stem", default="rotate",
                        help="image stem under images/, for side-by-side "
                             "variants of the figure")
    args = parser.parse_args(argv)

    def fit(triangle, alpha_anticlockwise, alpha_clockwise):
        observations = weights.dev_observations(triangle)
        baseline = objective.solve_core(observations)
        anticlockwise = objective.minimise(
            observations, alpha_log_shift=alpha_anticlockwise,
            lower_bound=1.0, rotation_transform=TRANSFORM, maxls=60,
            rotation_weighting=args.weighting)
        clockwise = objective.minimise(
            observations, alpha_log_shift=alpha_clockwise,
            lower_bound=1.0, rotation_transform=TRANSFORM, maxls=60,
            rotation_weighting=args.weighting)
        return anticlockwise, clockwise, baseline

    annual = fit(common.mechanism_triangle_annual(),
                 args.alpha_anticlockwise, args.alpha_clockwise)
    monthly = fit(common.mechanism_triangle(),
                  args.alpha_anticlockwise_monthly, args.alpha_clockwise_monthly)
    base_years = float(np.prod(annual[2]))
    base_months = float(np.prod(monthly[2]))
    for unit, fits, base_ultimate in (("years", annual, base_years),
                                      ("months", monthly, base_months)):
        for name, fitted in zip(("anticlockwise", "clockwise", "baseline"), fits):
            # sum_j dlog f_j is the log of the ultimate ratio: the rotation is
            # level-preserving exactly when it is zero.
            drift = float((np.log(fitted) - np.log(fits[2])).sum())
            print(f"slope-g ({name}, {unit}): "
                  f"{penalties.rotation_slope(fitted, TRANSFORM):.6g}, "
                  f"mean settlement time: "
                  f"{penalties.mean_settlement_time(fitted):.3f} {unit}, "
                  f"ultimate x{float(np.prod(fitted)) / base_ultimate:.3f}, "
                  f"sum dlog f = {drift:+.4f}, "
                  f"ratios at the bound: {int((fitted <= 1.0 + 1e-12).sum())}")

    figstyle.use_paper_style()
    # Authored at print size: included at 0.95\textwidth = 6.17in, so each
    # panel is drawn at 3.09in - the same geometry as fig:shift.
    fig, (ratios_ax, profile_ax) = figstyle.new_figure(
        width=3.09, height_ratio=0.85, ncols=2)
    # Rotated profiles first, baseline last and dashed, as in plot_shift.py:
    # over the first periods the empirical term pins all three fits to the
    # data, so the baseline must stay visible rather than painted over.
    # The weights differ by resolution, so the legend names the direction
    # and the caption carries the weights.
    styles = (
        (figstyle.CLASS_STYLE["WorkComp"].colour, "-",
         r"$\alpha_{\mathrm{rot}} < 0$ (anticlockwise)"),
        (figstyle.CLASS_STYLE["MedMal"].colour, "-",
         r"$\alpha_{\mathrm{rot}} > 0$ (clockwise)"),
        (figstyle.INK_PRIMARY, "--", "baseline"),
    )
    for fitted, (colour, style, label) in zip(annual, styles):
        ratios_ax.plot(np.arange(1, fitted.size + 1), fitted, color=colour,
                       linewidth=1.0, linestyle=style, label=label)
    for fitted, (colour, style, label) in zip(monthly, styles):
        profile = penalties.percentage_developed(fitted)
        profile_ax.plot(np.arange(1, profile.size + 1), profile, color=colour,
                        linewidth=1.0, linestyle=style, label=label)
    ratios_ax.set_yscale("log")
    # Plain decimals on the log scale, as in plot_decay.py.
    ratios_ax.set_yticks([1, 1.2, 1.5, 2, 2.5])
    ratios_ax.set_yticklabels(["1", "1.2", "1.5", "2", "2.5"])
    ratios_ax.yaxis.minorticks_off()
    ratios_ax.set_ylabel("Development ratio")
    profile_ax.set_ylabel("Cumulative percentage developed")
    ratios_ax.set_xlabel("Development period (years)")
    profile_ax.set_xlabel("Development period (months)")
    for ax in (ratios_ax, profile_ax):
        figstyle.style_axes(ax)
    profile_ax.legend(frameon=False)
    figstyle.save(fig, common.IMAGES, args.stem)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
