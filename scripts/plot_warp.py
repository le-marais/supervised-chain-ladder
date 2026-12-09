"""fig:warp - the log-odds warp itself, psi_d(j) against j for d = 1, 0, -1.

    python scripts/plot_warp.py

The companion to plot_drift.py: that figure shows what drift does to a
payout profile, this one shows the map behind it. The axes are the whole
point - the horizontal axis is the development period the calendar says a
ratio belongs to, the vertical axis is the period of the fitted pattern
that is actually read there. A curve above the diagonal reads the pattern
at older periods than the calendar shows (accelerated development), below
it at younger ones (decelerated), and d = 0 is the diagonal itself.

Both endpoints are fixed, so all three curves meet at the corners: drift
re-times development within the pattern's range rather than extending or
truncating it.

The guide at --mark-at makes one period's reading explicit: a vertical
line at that calendar period and a marker where each warp lands, so the
reader can see the map as "look up the pattern at this other period"
rather than as a curve shape.

The horizontal range is the same synthetic book cut off at --cutoff
development periods. n is taken from the cutoff rather than from the
triangle because the warp depends on the pattern's range and nothing
else. Note that fig:drift now draws the book's full 120 periods at
+-0.5, so this figure and its companion no longer share a strength or a
range; the map is drawn stronger and shorter because its job is to make
the shape of psi_d legible rather than to match the profile figure.

This is the one figure authored narrower than figstyle's default. It
carries a single square map and no dense scatter, so it does not need the
paper's full 0.75\\textwidth; but shrinking it with \\includegraphics
would scale the type down with it, leaving this figure's labels smaller
than every other figure's. Authoring at WIDTH_FRACTION of \\textwidth and
including it at the same fraction keeps \\includegraphics at scale 1.0, so
the type still prints at figstyle.BASE_FONT_PT, as in fig:drift. Change
this constant and the paper's \\includegraphics width together.
"""

import argparse

import common  # noqa: F401  (puts figstyle and the packages on sys.path)
import numpy as np

import figstyle
from supervisedcl import drift

#: Fraction of \textwidth this figure is authored - and included - at. The
#: paper's default is the 0.75 behind figstyle.FIGURE_WIDTH_IN.
WIDTH_FRACTION = 0.55
FIGURE_WIDTH_IN = figstyle.FIGURE_WIDTH_IN * WIDTH_FRACTION / 0.75


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d-accelerated", type=float, default=1.0)
    parser.add_argument("--d-decelerated", type=float, default=-1.0)
    parser.add_argument("--cutoff", type=int, default=110,
                        help="development periods kept, as in plot_drift.py")
    parser.add_argument("--mark-at", type=float, default=30.0,
                        help="calendar period whose reading is marked; "
                             "0 draws no guide")
    args = parser.parse_args(argv)

    # plot_drift.py keeps cutoff - 1 ratios, so the pattern spans periods
    # 1 to cutoff and the warp acts on 0-based ages 0 to cutoff - 1.
    n = args.cutoff - 1
    ages = np.linspace(0.0, float(n), 601)
    periods = 1.0 + ages

    series = (
        (args.d_accelerated, figstyle.CLASS_STYLE["WorkComp"].colour, "-",
         rf"$d = {args.d_accelerated:g}$ (accelerated)"),
        (args.d_decelerated, figstyle.CLASS_STYLE["MedMal"].colour, "-",
         rf"$d = {args.d_decelerated:g}$ (decelerated)"),
        (0.0, figstyle.INK_PRIMARY, "--", "$d = 0$ (identity)"),
    )

    figstyle.use_paper_style()
    fig, ax = figstyle.new_figure(width=FIGURE_WIDTH_IN, height_ratio=0.90)
    # Equal aspect so the identity really is the 45-degree diagonal: the
    # figure is read as "which side of the diagonal", and an unequal aspect
    # makes that judgement by eye unreliable.
    ax.set_aspect("equal")

    if args.mark_at > 0:
        ax.axvline(args.mark_at, color=figstyle.IDENTITY, linewidth=0.7,
                   linestyle=":", zorder=1)

    # Warped curves first, identity last and dashed, as in plot_drift.py:
    # the three coincide at both endpoints, so the identity must stay visible.
    for d, colour, style, label in series:
        warped = 1.0 + drift.logit_warp(ages, d, n)
        ax.plot(periods, warped, color=colour, linewidth=1.0, linestyle=style,
                label=label, zorder=3)
        if args.mark_at > 0:
            landing = 1.0 + drift.logit_warp(args.mark_at - 1.0, d, n)
            ax.scatter([args.mark_at], [landing], s=9, facecolors=colour,
                       edgecolors="none", zorder=4)
            print(f"d = {d:g}: period {args.mark_at:g} is read at "
                  f"{landing:.2f}")

    ax.set_xlim(1, args.cutoff)
    ax.set_ylim(1, args.cutoff)
    ax.set_xlabel("Development period on the calendar, $j$")
    ax.set_ylabel("Period of the pattern read, $\\psi_d(j)$")
    ax.legend(frameon=False, loc="lower right")
    figstyle.style_axes(ax)
    figstyle.save(fig, common.IMAGES, "warp")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
