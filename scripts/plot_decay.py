"""fig:decay - recency and volume weighting on the running triangle.

    python scripts/plot_decay.py

The individual development ratios f_ij sit behind both fits as a scatter.
Both panels colour the cloud by calendar period on the paper's pale-blue to
navy calendar ramp, the same ramp fig:running-triangle, fig:development-ratios
and the two worked-example pattern figures use, so a point's hue means the
same thing in every figure of the paper. Left: rho < 1 pulls the fit towards
the dark recent diagonals that the unweighted fit averages over.

Right: the dot *area* is the weight. Each point's area is C_ij over the sum
of C_ij down that development period's rows, so a dot twice the area carries
twice the weight gamma = 1 gives it, and the eye reads the weighting the way
the loss does. Standardising within the development period is what makes the
areas comparable along the x axis: raw volumes grow with j, so unstandardised
areas would swell to the right and say nothing about relative weight. gamma
moves the fit between the simple average (0), the VWCL (1) and the regression
solution (2), trusting the large dots more as it rises. Every sweep value is
a knob.

Encoding the volume as area rather than as a second colour ramp (the earlier
form of this figure) frees the colour to say what it says everywhere else -
which diagonal the observation came from - so a point on the right panel now
carries both its calendar position and its weight. It also matches the talk's
volume-weighting slide, which is where the area encoding was settled.

The y-axis is logarithmic so every observed ratio fits on the panel: the
early development periods carry ratios up to ~60 on this triangle, which
on a linear axis either fall off a clipped top or crush the band where
the fits differ. Ratios are multiplicative, so the log scale is also the
natural one.
"""

import argparse

import common
import numpy as np
from matplotlib.ticker import MaxNLocator

import figstyle
from supervisedcl import objective, weights

#: Square points of dot area per unit share of a development period's volume.
#: The largest share on this triangle is about 24 per cent, which this puts
#: about 9pt across in the printed figure - large enough to read against the
#: column of sub-one-per-cent dots beside it, small enough not to swallow the
#: fitted lines. The mapping is exact rather than floored: an observation
#: carrying 0.07 per cent of a period's volume is meant to be nearly
#: invisible, because that is what it is worth to the fit.
SHARE_TO_AREA = 260.0

#: Uniform dot area on the recency panel, where size carries nothing.
POINT_AREA = 3.0

#: The size key's shares, chosen to span the range the eye has to compare.
SIZE_KEYS = (0.02, 0.10, 0.20)


def scatter_points(observations, last, last_calendar):
    """Per-point x, y, calendar period and share of period volume.

    The lag ``weights.dev_observations`` records counts back from the newest
    observed ratio diagonal, so the calendar period it belongs to is the last
    calendar period less the lag - the same 1-to-119 scale
    ``common.calendar_period_colours`` is keyed by.
    """
    xs, ys, calendars, shares = [], [], [], []
    for j in range(last):
        obs = observations[j]
        xs.append(np.full(obs.ratios.size, j + 1))
        ys.append(obs.ratios)
        calendars.append(last_calendar - obs.lags)
        shares.append(obs.volumes / obs.volumes.sum())
    return (np.concatenate(a) for a in (xs, ys, calendars, shares))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rhos", type=float, nargs="+", default=[0.9, 0.7])
    parser.add_argument("--gammas", type=float, nargs="+", default=[0.0, 2.0])
    parser.add_argument("--max-dev", type=int, default=12,
                        help="development periods shown (the action is early)")
    args = parser.parse_args(argv)

    triangle = common.mechanism_triangle()
    observations = weights.dev_observations(triangle)
    baseline = objective.solve_core(observations)
    last = min(args.max_dev, baseline.size)
    periods = np.arange(1, last + 1)

    # The paper's calendar ramp, keyed by calendar period over the whole
    # triangle so the hues match fig:running-triangle point for point even
    # though this figure shows only the first year of development.
    calendar_scale = list(common.calendar_periods(triangle,
                                                  common.ORIGIN_INDEXED))
    colour_for = common.calendar_period_colours(calendar_scale)
    xs, ys, calendars, shares = scatter_points(observations, last,
                                               calendar_scale[-1])
    point_colours = np.array([colour_for[int(c)] for c in calendars])

    rho_fits = [objective.solve_core(observations, rho=rho) for rho in args.rhos]
    gamma_fits = [objective.solve_core(observations, gamma=gamma)
                  for gamma in args.gammas]

    figstyle.use_paper_style()
    # Authored at print size: the .tex includes this figure at
    # 0.95\textwidth = 6.17in, so each panel is drawn at 3.09in and the
    # 9pt type prints at 9pt.
    fig, (left, right) = figstyle.new_figure(
        width=3.09, height_ratio=0.85, ncols=2)

    # Opaque, as every other calendar scatter in the paper is drawn. An
    # alpha here composites the hue towards the white page, which is not a
    # neutral softening: it moves a point *along* the ramp, so it reads as
    # an older diagonal than it is. The largest dots suffered most, having
    # the least overplotting to darken them again - the heaviest
    # observation on this triangle sits on calendar 112 of 119, and at
    # alpha 0.5 it printed the mid-ramp slate of a diagonal fifty periods
    # older. The fitted lines sit above the cloud on zorder, so opacity
    # costs them nothing. Left, oldest first so the newest diagonals - the
    # ones rho < 1 leans on - sit on top of the pile. Right, largest share
    # first so the small dots stay visible over the cohort that carries
    # the period.
    lag_order = np.argsort(calendars)
    left.scatter(xs[lag_order], ys[lag_order], color=point_colours[lag_order],
                 s=POINT_AREA, linewidths=0, zorder=1.5)
    share_order = np.argsort(-shares)
    right.scatter(xs[share_order], ys[share_order],
                  color=point_colours[share_order],
                  s=shares[share_order] * SHARE_TO_AREA,
                  linewidths=0, zorder=1.5)

    # Both sweeps take the same warm ramp: the scatter behind them is the
    # blue calendar ramp, so a blue line would read as a diagonal, and the
    # two panels are the same kind of knob turned on different axes.
    for rho, fitted, colour in zip(args.rhos, rho_fits,
                                   common.sweep_colours(len(args.rhos),
                                                        "Oranges")):
        left.plot(periods, fitted[:last], color=colour, linewidth=1.2,
                  zorder=3, label=rf"$\rho = {rho:g}$")
    for gamma, fitted, colour in zip(args.gammas, gamma_fits,
                                     common.sweep_colours(len(args.gammas),
                                                          "Oranges")):
        right.plot(periods, fitted[:last], color=colour, linewidth=1.2,
                   zorder=3, label=rf"$\gamma = {gamma:g}$")

    for ax in (left, right):
        ax.plot(periods, baseline[:last], color=figstyle.INK_PRIMARY,
                linewidth=1.0, linestyle="--", zorder=3,
                label=r"VWCL ($\rho = 1$, $\gamma = 1$)")

    left.set_title(r"Recency weighting ($\gamma = 1$)")
    right.set_title(r"Volume weighting ($\rho = 1$)")
    for ax in (left, right):
        ax.set_xlabel("Development period (months)")
        ax.set_yscale("log")
        ax.set_ylim(0.97, 1.1 * ys.max())
        ax.set_yticks([1, 2, 5, 10, 20, 50])
        ax.set_yticklabels(["1", "2", "5", "10", "20", "50"])
        ax.yaxis.minorticks_off()
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(frameon=False, loc="upper right")
        figstyle.style_axes(ax)
    left.set_ylabel("Development ratio")

    # The size key goes in the one region the right panel's data leaves
    # empty. The pattern legend has to be re-added as an artist or this
    # second call replaces it. Neutral grey for the swatches: they stand
    # for area alone, and now that the cloud is opaque any blue would name
    # a calendar period - a mid-ramp swatch would read as "about period
    # 60" rather than "this is what 10 per cent looks like".
    handles = [right.scatter([], [], s=share * SHARE_TO_AREA,
                             color=figstyle.BOX_GREY, linewidths=0)
               for share in SIZE_KEYS]
    pattern_legend = right.get_legend()
    right.legend(handles, [f"{s:.0%}" for s in SIZE_KEYS],
                 frameon=False, loc="center right",
                 # Nudged below the vertical centre so the key clears the
                 # pattern legend above it at print size.
                 bbox_to_anchor=(1.0, 0.40),
                 title="Share of period volume",
                 labelspacing=1.1, handletextpad=0.9,
                 borderpad=0.4, scatterpoints=1)
    right.add_artist(pattern_legend)

    common.year_colourbar(fig, (left, right), colour_for, tick_step=12,
                          label="Calendar period (months)")

    figstyle.save(fig, common.IMAGES, "decay")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
