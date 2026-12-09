"""fig:running-triangle - individual ratios with the unpenalised VWCL fit.

    python scripts/plot_running_triangle.py

Writes running-triangle.pdf and .png into the paper's images/ folder, from
the synthetic monthly paid triangle behind the mechanism figures (the
committed base-case book). The figure shows the defects the paper's penalty
terms target: a rough pattern, recent experience moved by calendar shocks,
and a thin tail. Points are coloured by calendar period rather than by
accident month, so the shocks read off the colour. The default window is
the first 60 development months; beyond that the pattern sits flat on one
and adds nothing.
"""

import argparse
from pathlib import Path

import common
import numpy as np
from matplotlib.ticker import FuncFormatter

import figstyle
from supervisedcl import objective, weights

#: This figure's own line colour: a bright yellow, deliberately not the
#: worked-example amber (PATTERN_COLOURS["declared"], #e69f00) so the VWCL
#: baseline here shares no hue with the pattern lines drawn there.
VWCL_YELLOW = "#ffd000"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-dev", type=int, default=60,
                        help="plot only the first N development periods")
    parser.add_argument("--linear-y", action="store_true",
                        help="linear rather than log ratio axis")
    parser.add_argument("--triangle", type=Path, default=None,
                        help="triangle CSV to plot (default: the committed "
                             "synthetic base-case book)")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="folder for the figure (default: the paper's images/)")
    parser.add_argument("--stem", default="running-triangle",
                        help="output file stem (without extension)")
    args = parser.parse_args(argv)

    triangle = (common.mechanism_triangle() if args.triangle is None
                else common.load_triangle(args.triangle))
    observations = weights.dev_observations(triangle)
    if args.max_dev is not None:
        observations = observations[: min(args.max_dev, len(observations))]
    fitted = objective.solve_core(triangle)
    colour_for = common.calendar_period_colours(
        common.calendar_periods(triangle, common.ORIGIN_INDEXED))

    figstyle.use_paper_style()
    fig, ax = figstyle.new_figure()
    common.scatter_ratios_by_calendar(ax, triangle, colour_for,
                                      common.ORIGIN_INDEXED,
                                      max_dev=len(observations))
    periods = np.arange(1, len(observations) + 1)
    ax.plot(periods, fitted[: len(observations)], color=VWCL_YELLOW,
            linewidth=1.2, zorder=3, label="VWCL")
    if not args.linear_y:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Development period (months)")
    ax.set_ylabel("Development ratio")
    ax.legend(frameon=False)
    figstyle.style_axes(ax)
    common.year_colourbar(fig, ax, colour_for, tick_step=12,
                          label="Calendar period (months)")
    figstyle.save(fig, args.out_dir or common.IMAGES, args.stem)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
