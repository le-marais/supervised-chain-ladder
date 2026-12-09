"""fig:smoothness - the rough VWCL pattern graduated by alpha_smooth.

    python scripts/plot_smoothness.py

As alpha_smooth increases the period-to-period jaggedness is graduated away
while the level and shape of the pattern survive. The alpha values are
knobs; the right magnitudes depend on the triangle's weight scale, so tune
by eye.
"""

import argparse

import common
import numpy as np
from matplotlib.ticker import MaxNLocator

import figstyle
from supervisedcl import objective


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha-smooths", type=float, nargs="+",
                        default=[0.25, 1.0, 3.0])
    parser.add_argument("--max-dev", type=int, default=20,
                        help="development periods shown (default: 20)")
    parser.add_argument("--linear-y", action="store_true")
    args = parser.parse_args(argv)

    triangle = common.mechanism_triangle()
    baseline = objective.solve_core(triangle)
    last = min(args.max_dev, baseline.size)
    periods = np.arange(1, last + 1)

    figstyle.use_paper_style()
    fig, ax = figstyle.new_figure()
    for alpha, colour in zip(args.alpha_smooths,
                             common.sweep_colours(len(args.alpha_smooths))):
        fitted = objective.solve_core(triangle, alpha_smooth=alpha)
        ax.plot(periods, fitted[:last], color=colour, linewidth=1.0,
                label=rf"$\alpha_{{\mathrm{{smooth}}}} = {alpha:g}$")
    ax.plot(periods, baseline[:last], color=figstyle.INK_PRIMARY, linewidth=1.0,
            linestyle="--", label=r"unpenalised ($\alpha_{\mathrm{smooth}} = 0$)")
    if not args.linear_y:
        ax.set_yscale("log")
        ax.set_yticks([1, 1.5, 2, 3, 4])
        ax.set_yticklabels(["1", "1.5", "2", "3", "4"])
        ax.yaxis.minorticks_off()
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Development period (months)")
    ax.set_ylabel("Development ratio")
    ax.legend(frameon=False)
    figstyle.style_axes(ax)
    figstyle.save(fig, common.IMAGES, "smoothness")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
