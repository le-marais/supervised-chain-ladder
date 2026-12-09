"""fig:development-ratios - individual f_ij for incurred and paid, side by side.

    python scripts/plot_development_ratios.py

Writes development-ratios.pdf and .png into the paper's images/ folder, from
the Schedule P worked dataset (default: other liability, group 6947,
Tennessee Farmers Mutual). Each panel scatters the individual development
ratios f_ij by development period, coloured by accident year on an
oldest-light to newest-dark ramp, with the unpenalised volume-weighted
average (the VWCL fit) overlaid in ink. The panels keep their own y-scales:
paid ratios start near 1.3 and reach past 1.5, incurred ratios live in a
narrow band around one, and a shared axis would flatten the incurred panel
unreadably. Supersedes the cumulative view of
plot_cumulative_development.py as the worked example's opening exhibit.
"""

import argparse
from pathlib import Path

import common
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

import figstyle
from supervisedcl import objective


def _plot_ratios(ax, triangle, colour_for):
    """One panel: the observed f_ij as points, the VWCL fit as a line."""
    common.scatter_ratios_by_calendar(ax, triangle, colour_for,
                                      common.ORIGIN_LABELLED, zorder=3)
    fitted = objective.solve_core(triangle)
    ax.plot(np.arange(1, fitted.size + 1), fitted,
            color=figstyle.INK_PRIMARY, linewidth=1.0, zorder=4)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--line", default=common.LINE)
    parser.add_argument("--class-id", type=int, default=common.CLASS_ID)
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="folder for the figure (default: the paper's images/)")
    parser.add_argument("--stem", default="development-ratios",
                        help="output file stem (without extension)")
    args = parser.parse_args(argv)

    paid, incurred = common.worked_dataset(args.line, args.class_id)
    # Both measures share the extract's observed lengths, so one calendar
    # scale covers the pair and the panels stay comparable.
    colour_for = common.calendar_period_colours(
        common.calendar_periods(paid, common.ORIGIN_LABELLED))

    figstyle.use_paper_style()
    # Authored at print size: included at 0.95\textwidth = 6.17in, so each
    # panel is drawn at 3.09in - the same geometry as
    # fig:cumulative-development, which this figure is an alternative to.
    fig, (left, right) = figstyle.new_figure(
        width=3.09, height_ratio=0.85, ncols=2)

    _plot_ratios(left, incurred, colour_for)
    _plot_ratios(right, paid, colour_for)

    left.set_title("Incurred")
    right.set_title("Paid")
    for ax in (left, right):
        ax.set_xlabel("Development period (years)")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        figstyle.style_axes(ax)
    left.set_ylabel("Development ratio")

    handles = [
        Line2D([], [], color=figstyle.INK_PRIMARY, linewidth=1.0,
               label="Volume-weighted average"),
    ]
    left.legend(handles=handles, frameon=False, loc="lower right")

    # One discrete colourbar spanning both panels.
    common.year_colourbar(fig, (left, right), colour_for)

    figstyle.save(fig, args.out_dir or common.IMAGES, args.stem)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
