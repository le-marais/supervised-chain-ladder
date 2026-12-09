# Supervising the chain ladder: replication code

This repository reproduces every figure and every number in

> Marais, S. & Grove, J. (2026). *Supervising the chain ladder.* Submitted to
> the British Actuarial Journal.

The paper treats the chain ladder as a supervised-learning problem. The
actuary's usual manual adjustments become declared penalty terms of one
objective: recency and volume weighting, a reference pattern, smoothness, and
shifts in the payout pattern. The penalty weights are then trained on held-out
calendar diagonals.

## Quick start

Tested on Python 3.14 (macOS). Any Python that installs the pinned packages
should work.

```
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python make_all.py        # every number and figure, about 30 seconds
.venv/bin/python -m pytest tests/   # the test suite
git status                          # results/ and figures/ should be unchanged
```

`make_all.py` rewrites `results/` and `figures/` in place. Both are committed,
so `git status` after a run shows whether your run reproduced the published
outputs. On the pinned versions in `requirements.txt` the numbers reproduce
exactly. The figure PNGs may differ in anti-aliasing on other platforms or
matplotlib versions, but they show the same curves.

## Figure by figure

Every script can also be run on its own from the repository root, e.g.
`python scripts/plot_decay.py`. Figures are written to `figures/` as a PDF (the
form the paper includes) and a PNG.

| Paper item | Script | Data |
|---|---|---|
| Table 2 and every number quoted in the worked example | `scripts/run_worked_example.py` -> `results/worked-example.json`, `results/grid-scores.csv` | Schedule P |
| Figure 1, the triangle data (individual development ratios) | `scripts/plot_running_triangle.py` | synthetic |
| Figure 2, weighting the data | `scripts/plot_decay.py` | synthetic |
| Figure 3, the reference-pattern penalty | `scripts/plot_reference.py` | synthetic, both books |
| Figure 4, the smoothness penalty | `scripts/plot_smoothness.py` | synthetic |
| Figure 5, the shift penalty | `scripts/plot_shift.py` | synthetic |
| Figure 6, the rotation penalty | `scripts/plot_rotate.py` | synthetic |
| Figure 7, the rescaling of development time | `scripts/plot_warp.py` | none (the formula) |
| Figure 8, pattern drift | `scripts/plot_drift.py` | synthetic |
| Figure 9, the validation splits | none: a diagram drawn in the paper's LaTeX | - |
| Figure 10, the worked dataset's development ratios | `scripts/plot_development_ratios.py` | Schedule P |
| Figure 11, the validation surface | `scripts/plot_validation_surface.py` | `results/grid-scores.csv` |
| Figure 12, the incurred patterns | `scripts/plot_incurred_patterns.py` | Schedule P + `results/worked-example.json` |
| Figure 13, the paid patterns | `scripts/plot_paid_patterns.py` | Schedule P + `results/worked-example.json` |

Figures 10 to 13 read the outputs of `run_worked_example.py`, so run that first
(`make_all.py` does).

## The two datasets

The paper uses two triangles, and the code keeps them apart by name.

- **The mechanism triangle** (`common.mechanism_triangle`) is a synthetic
  monthly book of 120 origin months by 120 development months. It is used for
  Figures 1 to 8, which show what each penalty does to a fitted pattern. Annual
  Schedule P data gives only nine development ratios, too few for those shapes
  to be legible. A second, independent synthetic book supplies Figure 3's
  declared reference pattern.
- **The worked dataset** (`common.worked_dataset`) is a real Schedule P
  triangle: other liability, group 6947 (Tennessee Farmers Mutual), accident
  years 1998 to 2007. It is used for the worked example and Figures 10 to 13.
  The reference pattern for its incurred stage is built from the other
  companies writing the same line (see "Protocol" below), so the whole
  other-liability extract is needed, not only group 6947.

`data/README.md` gives the source and checksums of both.

## Protocol

The settings the paper declares are module constants in `scripts/common.py`:

| Setting | Value | Constant |
|---|---|---|
| Volume weighting | gamma = 1, both stages | fixed in `supervisedcl/twostage.py` |
| Recency grid | rho = 0.05 to 0.95 in steps of 0.05, then 0.975, 0.99, 1.00 | `RHO_GRID` |
| Penalty-weight grid | 14 log-spaced points from 0.02 to about 31, for both alpha_ref and alpha_smooth | `ALPHA_GRID` |
| Hold-out | 7 roll-back splits of one diagonal each | `HOLDOUT_SPLITS`, `HOLDOUT_K` |
| Split decay | split s weighted 0.90^s | `SCORE_RHO` |
| Declared drift | paid settlement lengthened by 4 months | `DECLARED_DRIFT_MONTHS` |
| Incurred reference group | companies passing the dataset screens whose own first incurred ratio is at or below the line median, target excluded | `common.reference_ids` |

Stage one trains the incurred fit against the reference group's pattern.
Stage two trains the paid fit against a companion reference converted from the
incurred fit. At each paid validation split, that companion is rebuilt from the
data available at the split's date. The scoring is the mean squared
standardised one-step residual over the held-out diagonal, using Mack
variances that are fixed for every candidate. `supervisedcl/training.py` has
the full definition.

## Layout

```
make_all.py             run everything, in order
scripts/
  common.py             paths, declared settings, dataset loaders
  figstyle.py           the figures' shared style
  run_worked_example.py the worked example (both stages)
  plot_*.py             one script per figure
src/
  supervisedcl/         the method
    weights.py          the rho^lag * C^gamma loss weights, the weighted empirical solution
    penalties.py        reference, smoothness and shift penalties; the payout profile
    objective.py        the assembled objective and its solvers
    training.py         diagonal hold-out training and the validation score
    drift.py            the log-odds warp and pattern drift
    reserves.py         reserves and ultimate errors against the actual run-off
    twostage.py         the two-stage (incurred, then paid) worked example
  triangledata/         reading and preparing the data
    synthetic.py        the synthetic monthly triangle
    reference.py        the synthetic reference pattern
    schedulep.py        one Schedule P company's paid and incurred triangles
    industry.py         the leak-free peer reference pattern
    companion.py        the paid reference converted from an incurred fit
    candidates.py       the dataset screen for the reference group
  chainladder/          the Triangle container, the Schedule P parser, the VWA
                        factors and the dataset-selection rules
data/                   the inputs (see data/README.md)
results/                the worked example's outputs, committed
figures/                the generated figures, committed
tests/                  unit tests, plus a check of pinned baseline numbers
validation/             the pinned baseline numbers
```

On first use, the raw Schedule P extract is parsed into one JSON file per
company under `build/`. That folder is not tracked and can be deleted at any
time.

## Licence

MIT; see `LICENSE`. The Schedule P data are published by the Casualty
Actuarial Society and carry its terms (see `data/README.md`).
