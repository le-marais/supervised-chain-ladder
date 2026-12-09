"""Shared look and feel for the paper's figures.

Figures are drawn at the size they are printed at: ``\\textwidth`` is
469.755pt (6.50in) and a figure included at ``0.75\\textwidth`` is authored
4.87in wide, so ``\\includegraphics`` scales it by 1.0 and text set here at
9pt prints at 9pt.

Type matches the body text. The paper sets in Computer Modern; matplotlib ships
``cmr10``, and ``mathtext.fontset = "cm"`` puts mathematical labels in the same
face as the paper's equations.
"""

from collections import namedtuple

import matplotlib
import matplotlib.pyplot as plt

#: Width of one figure in inches: 0.75 * \textwidth, with \textwidth = 469.755pt
#: and 72.27pt to the inch.
FIGURE_WIDTH_IN = 4.87

#: Body-text size of the paper. Axis labels take it; ticks and legend go 1pt down.
BASE_FONT_PT = 9

# --- chart chrome -----------------------------------------------------------
# The page is white, so the chart surface is too: an off-white panel on a white
# page draws an edge around the figure that carries no information.
SURFACE = "#ffffff"
INK_PRIMARY = "#0b0b0b"
INK_MUTED = "#52514e"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
IDENTITY = "#b8b7b0"
BOX_GREY = "#898781"

#: A named categorical hue (plus marker and area scale). The figures use the
#: "MedMal" red and "WorkComp" blue as their two contrasting series colours.
ClassStyle = namedtuple("ClassStyle", "colour marker scale")

CLASS_STYLE = {
    "ComAuto": ClassStyle("#eda100", "o", 1.00),
    "PPAuto": ClassStyle("#4a3aa7", "s", 0.90),
    "MedMal": ClassStyle("#e34948", "^", 1.15),
    "OthLiab": ClassStyle("#008300", "D", 0.80),
    "ProdLiab": ClassStyle("#1baf7a", "v", 1.15),
    "WorkComp": ClassStyle("#2a78d6", "X", 1.10),
}


def use_paper_style():
    """Set the rcParams every figure in the paper shares."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["cmr10", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        # cmr10 has no U+2212, so tick numbers are set through mathtext, which
        # supplies the proper minus from the same face. Without this a negative
        # tick would print with an ASCII hyphen beside body text using a real
        # minus, and matplotlib warns about cmr10 outside mathtext.
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "font.size": BASE_FONT_PT,
        "axes.labelsize": BASE_FONT_PT,
        "axes.titlesize": BASE_FONT_PT,
        "xtick.labelsize": BASE_FONT_PT - 1,
        "ytick.labelsize": BASE_FONT_PT - 1,
        "legend.fontsize": BASE_FONT_PT - 1,
        "legend.title_fontsize": BASE_FONT_PT - 1,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.labelcolor": INK_PRIMARY,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.6,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "xtick.labelcolor": INK_MUTED,
        "ytick.labelcolor": INK_MUTED,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "text.color": INK_PRIMARY,
        # Type 42 embeds the face as TrueType; Type 3 is rejected by some
        # publishers and by arXiv's font checks.
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })






def new_figure(width=FIGURE_WIDTH_IN, height_ratio=0.80, ncols=1):
    """A figure and its axes, under a constrained layout.

    Constrained rather than tight: the scatterplots hold their axes to an equal
    aspect, and ``tight_layout`` sizes the figure before that aspect is applied,
    which pushes the rotated y-axis label off the canvas. A constrained layout
    also reserves the space an outside legend needs, so a legend does not
    have to be told how wide its own strip is.

    The ratio is relative to the width, so a caller drawing wider than
    ``FIGURE_WIDTH_IN`` and wanting a height in inches has to divide by its own
    width; ``plot_mpe_boxplots`` passes ``HEIGHT_IN / WIDTH_IN``.
    """
    return plt.subplots(1, ncols, figsize=(width * ncols, width * height_ratio),
                        layout="constrained")




def style_axes(ax, axis="both"):
    """Recessive grid below the marks, and only the two spines that are read."""
    ax.grid(True, axis=axis, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def _settle_layout(fig, passes=6):
    """Run the constrained layout until the axes stop moving, then freeze it.

    The first pass of a constrained layout is not converged: on these figures it
    leaves the rotated y-axis label a few points off the left of the canvas, and
    it is the first ``savefig`` that captures it. Writing the PDF first therefore
    clipped the label in the file the paper includes while the PNG written second
    looked correct. Settling here and then freezing also means both files come out
    of one identical geometry rather than one draw apart.
    """
    previous = None
    for _ in range(passes):
        fig.draw_without_rendering()
        current = [tuple(ax.get_position().bounds) for ax in fig.axes]
        if current == previous:
            break
        previous = current
    fig.set_layout_engine("none")


def _check_inside_canvas(fig, stem, tol=0.005):
    """Say so if any ink falls outside the figure, rather than clipping quietly.

    A label or legend that outgrows its space is the failure mode this module has
    already hit once; at 4.22in there is not much slack, so the build reports it.
    """
    ink, canvas = fig.get_tightbbox(), fig.bbox_inches
    if (ink.x0 < -tol or ink.y0 < -tol
            or ink.x1 > canvas.x1 + tol or ink.y1 > canvas.y1 + tol):
        print(f"  warning: {stem} draws outside its canvas "
              f"(ink {ink.x0:.2f},{ink.y0:.2f}..{ink.x1:.2f},{ink.y1:.2f}in "
              f"vs figure {canvas.x1:.2f}x{canvas.y1:.2f}in) - it will be clipped")


def save(fig, out_dir, stem):
    """Write ``stem`` as vector PDF for the paper and PNG for everything else.

    The paper includes the PDF: its text is the body face at the body size, so it
    stays sharp at any zoom and matches the surrounding page. The PNG is for
    previewing and comparing figures without a PDF viewer. The PDF carries no
    creation date, so rerunning a script leaves an unchanged figure byte for
    byte unchanged.
    """
    _settle_layout(fig)
    _check_inside_canvas(fig, stem)
    written = []
    for suffix, kwargs in ((".pdf", {"metadata": {"CreationDate": None}}),
                           (".png", {"dpi": 400})):
        path = out_dir / f"{stem}{suffix}"
        fig.savefig(path, facecolor=SURFACE, **kwargs)
        written.append(path)
    plt.close(fig)
    print(f"wrote {written[0]} (+ .png)")
    return written
