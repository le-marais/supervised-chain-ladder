"""Regenerate every number and figure of the paper, in order.

    python make_all.py

Step 1 runs the worked example on the Schedule P data and writes
results/worked-example.json and results/grid-scores.csv. Every later step
draws one figure into figures/ (a PDF, as included in the paper, and a PNG).
The figures that depend on the worked example read its results, so the order
matters. See README.md for which paper item each step reproduces.
"""

import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent

#: (script, what it reproduces), in run order.
STEPS = [
    ("run_worked_example.py", "Worked example: Table 2 and every quoted number"),
    ("plot_running_triangle.py", "Figure 1 (running-triangle)"),
    ("plot_decay.py", "Figure 2 (decay)"),
    ("plot_reference.py", "Figure 3 (reference)"),
    ("plot_smoothness.py", "Figure 4 (smoothness)"),
    ("plot_shift.py", "Figure 5 (shift)"),
    ("plot_rotate.py", "Figure 6 (rotate)"),
    ("plot_warp.py", "Figure 7 (warp)"),
    ("plot_drift.py", "Figure 8 (drift)"),
    ("plot_development_ratios.py", "Figure 10 (development-ratios)"),
    ("plot_validation_surface.py", "Figure 11 (validation-surface)"),
    ("plot_incurred_patterns.py", "Figure 12 (incurred-patterns)"),
    ("plot_paid_patterns.py", "Figure 13 (paid-patterns)"),
]


def main():
    start = time.perf_counter()
    for script, label in STEPS:
        print(f"== {label}  [scripts/{script}]", flush=True)
        subprocess.run([sys.executable, str(REPO / "scripts" / script)],
                       cwd=REPO, check=True)
    print(f"\nDone in {time.perf_counter() - start:.0f}s. "
          "Run `git status` to confirm results/ and figures/ are unchanged.")


if __name__ == "__main__":
    main()
