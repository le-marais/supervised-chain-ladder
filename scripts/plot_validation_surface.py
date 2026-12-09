"""fig:validation-surface - held-out error over the alpha plane of the incurred stage.

    python scripts/plot_validation_surface.py

Reads the cached grid scores; never re-runs the search. The surface is
drawn at the selected (rho, gamma, p) - a two-dimensional slice of the
joint trained space at the selected values of the remaining
hyperparameters, exactly as the paper's caption describes - over grid
indices with the actual alpha values as tick labels, so the log-spaced
grid values sit evenly along each axis (there is no zero point on the
declared grid). The minimiser is starred.
"""

import argparse
from pathlib import Path

import common
import numpy as np

import figstyle
from supervisedcl import training


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--line", default=common.LINE)
    parser.add_argument("--class-id", type=int, default=common.CLASS_ID)
    parser.add_argument("--scores", type=Path,
                        default=common.RESULTS / "grid-scores.csv")
    args = parser.parse_args(argv)

    records = training.read_scores(args.scores)
    best = training.select_hyperparameters(records)
    plane = [r for r in records
             if r["rho"] == best["rho"] and r["gamma"] == best["gamma"]]
    refs = sorted({r["alpha_ref"] for r in plane})
    smooths = sorted({r["alpha_smooth"] for r in plane})
    surface = np.full((len(refs), len(smooths)), np.nan)
    for r in plane:
        surface[refs.index(r["alpha_ref"]), smooths.index(r["alpha_smooth"])] = r["score"]

    figstyle.use_paper_style()
    fig, ax = figstyle.new_figure(height_ratio=0.85)
    image = ax.imshow(surface, origin="lower", aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(smooths)), [f"{v:.2f}" for v in smooths],
                  rotation=90)
    ax.set_yticks(range(len(refs)), [f"{v:.2f}" for v in refs])
    row = refs.index(best["alpha_ref"])
    column = smooths.index(best["alpha_smooth"])
    ax.plot(column, row, marker="*", markersize=8, color="#ffffff",
            markeredgecolor=figstyle.INK_PRIMARY, markeredgewidth=0.5)
    fig.colorbar(image, ax=ax, label="Held-out standardised MSE")
    ax.set_xlabel(r"$\alpha_{\mathrm{smooth}}$")
    ax.set_ylabel(r"$\alpha_{\mathrm{ref}}$")
    ax.set_title(rf"at $\rho = {best['rho']:g}$, $\gamma = {best['gamma']:g}$")
    figstyle.save(fig, common.IMAGES, "validation-surface")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
