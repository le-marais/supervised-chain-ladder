"""fig:shift - the shift penalty, either sign, in two panels.

    python scripts/plot_shift.py

Left panel: the fitted development ratios on a log scale with plain
decimal ticks, the object the penalty adjusts, on the annual aggregation
of the synthetic book. Right panel: the cumulative percentage developed
under the same penalty refitted on the monthly book, so the re-timing
reads as a curve rather than a ten-point polyline - the layout of
plot_drift.py. alpha_shift > 0 moves the profile earlier, < 0 later;
the empirical term holds it against the data.

The ratio panel draws the annual aggregation
(common.mechanism_triangle_annual): accident years summed from origin
months, cumulatives read at calendar year-ends. At monthly resolution
the sub-1% ratio adjustments vanish against a 120-period pattern and
the early development forces the ratio axis to span 1 to 4.2; the
annual triangle folds that wild first year inside its first cell, and
ten annual periods match how the paper's real worked triangle presents.

The weights are knobs, swept separately for each resolution's volume
scale, and they differ by direction: the later shift acts in the
thin-weighted tail where deviating from the data is cheap, so it
separates from the baseline at a smaller magnitude than the earlier
shift, which must fight the heavily weighted early periods. The monthly
weights are twice those that reproduce the annual re-timing, so the
curves separate clearly at print size (mean settlement 0.89 and 1.19
times the baseline). Both monthly ultimates stay within 5% of it.
The legend names the effect on the tail rather than the direction.

The shifted solves bound the ratios at 1 (gross cumulative paid never
decreases here). Without that bound the sigmoid reward has a degenerate
minimum on a rough triangle: ratios below 1 in the thin-weighted tail
collapse the cumulative pattern and harvest the whole reward for almost
no data cost.
"""

import argparse

import common
import numpy as np

import figstyle
from supervisedcl import objective, penalties, weights


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha-earlier", type=float, default=3e8)
    parser.add_argument("--alpha-later", type=float, default=-5e7)
    parser.add_argument("--alpha-earlier-monthly", type=float, default=4e9)
    parser.add_argument("--alpha-later-monthly", type=float, default=-2.4e8)
    args = parser.parse_args(argv)

    def fit(triangle, alpha_earlier, alpha_later):
        observations = weights.dev_observations(triangle)
        baseline = objective.solve_core(observations)
        earlier = objective.minimise(observations, alpha_shift=alpha_earlier,
                                     lower_bound=1.0)
        later = objective.minimise(observations, alpha_shift=alpha_later,
                                   lower_bound=1.0)
        return earlier, later, baseline

    annual = fit(common.mechanism_triangle_annual(),
                 args.alpha_earlier, args.alpha_later)
    monthly = fit(common.mechanism_triangle(),
                  args.alpha_earlier_monthly, args.alpha_later_monthly)

    for unit, fits in (("years", annual), ("months", monthly)):
        for name, fitted in zip(("earlier", "later", "baseline"), fits):
            print(f"beta-star ({name}, {unit}): "
                  f"{penalties.truncated_slope(fitted):.6g}, "
                  f"mean settlement time: "
                  f"{penalties.mean_settlement_time(fitted):.3f} {unit}, "
                  f"ultimate factor: {np.prod(fitted):.6g}")

    figstyle.use_paper_style()
    # Authored at print size: included at 0.95\textwidth = 6.17in, so each
    # panel is drawn at 3.09in - the same geometry as fig:rotate.
    fig, (ratios_ax, profile_ax) = figstyle.new_figure(
        width=3.09, height_ratio=0.85, ncols=2)
    # Shifted profiles first, baseline last and dashed: early in the window
    # the empirical term pins all three fits to the data and the lines
    # coincide, so the baseline must stay visible rather than painted over.
    # The weights differ by resolution, so the legend names the direction
    # and the caption carries the weights.
    styles = (
        (figstyle.CLASS_STYLE["WorkComp"].colour, "-",
         r"$\alpha_{\mathrm{shift}} > 0$ (shorter tail)"),
        (figstyle.CLASS_STYLE["MedMal"].colour, "-",
         r"$\alpha_{\mathrm{shift}} < 0$ (longer tail)"),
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
    # Plain decimals on the log scale, as in plot_decay.py: the ratios run
    # 1 to ~2.5 and "1.5" reads as a ratio where "1.5 x 10^0" does not.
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
    figstyle.save(fig, common.IMAGES, "shift")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
