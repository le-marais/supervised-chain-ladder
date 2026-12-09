"""fig:reference - the fitted pattern blending towards the reference pattern.

    python scripts/plot_reference.py

Shows the cumulative percentage developed implied by the fitted ratios. As
alpha_ref sweeps up, the profile moves from the weighted empirical solution
towards the declared reference pattern (dashed), with credibility
1/(1 + alpha_ref) on the data at every development period.
"""

import argparse

import common
import numpy as np

import figstyle
from supervisedcl import objective, penalties


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha-refs", type=float, nargs="+", default=[0.5, 2.0])
    parser.add_argument("--max-dev", type=int, default=None)
    args = parser.parse_args(argv)

    triangle = common.mechanism_triangle()
    fdot = common.mechanism_reference()
    empirical = objective.solve_core(triangle)

    max_dev = min(args.max_dev, len(empirical)) if args.max_dev is not None else len(empirical)
    periods = np.arange(1, max_dev + 1)

    figstyle.use_paper_style()
    fig, ax = figstyle.new_figure()
    ax.plot(periods, penalties.percentage_developed(empirical)[:max_dev],
            color=figstyle.INK_PRIMARY, linewidth=1.0,
            label=r"empirical fit ($\alpha_{\mathrm{ref}} = 0$)")
    for alpha, colour in zip(args.alpha_refs,
                             common.sweep_colours(len(args.alpha_refs))):
        fitted = objective.solve_core(triangle, alpha_ref=alpha, reference=fdot)
        ax.plot(periods, penalties.percentage_developed(fitted)[:max_dev],
                color=colour, linewidth=1.0,
                label=rf"$\alpha_{{\mathrm{{ref}}}} = {alpha:g}$")
    ax.plot(periods, penalties.percentage_developed(fdot)[:max_dev],
            color=figstyle.INK_MUTED, linewidth=1.0, linestyle="--",
            label="reference pattern")
    ax.set_xlabel("Development period (months)")
    ax.set_ylabel("Cumulative percentage developed")
    ax.legend(frameon=False)
    figstyle.style_axes(ax)
    figstyle.save(fig, common.IMAGES, "reference")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
