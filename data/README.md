# Data

## Schedule P: `schedule-p/othliab_pos_98-07.csv`

The other liability (occurrence) extract of the Casualty Actuarial Society's
*Loss reserving data pulled from NAIC Schedule P*, December 2025 release,
accident years 1998 to 2007, committed verbatim:

<https://www.casact.org/publications-research/research/research-resources/loss-reserving-data-pulled-naic-schedule-p>

```
aec325d2074f4e56c925e79946cacfe3ed633679288cae83df5e1a0141ad6149  schedule-p/othliab_pos_98-07.csv
```

Each company's file is a full 10 x 10 square. The upper triangle is the data
available at the end of 2007. The lower triangle is the actual run-off, which
the code uses only to score fitted patterns and never to fit them.

`src/chainladder/rawschedulep.py` parses the extract on first use into one JSON
file per company under `build/schedule-p/`. The paper uses `CumPaidLoss` as
paid and `IncurredLosses` as incurred. Note that `IncurredLosses` is Schedule P
Part 2 as filed, which includes the company's bulk and IBNR reserves.

## Synthetic books: `synthetic/base-case/` and `synthetic/reference/`

Two independent synthetic monthly motor books, simulated because the public
Schedule P data are annual. The `base-case` book is the mechanism triangle
behind Figures 1 to 8. The `reference` book supplies Figure 3's declared
reference pattern. Each folder holds the generator's `triangles.csv` and
`exposure.csv` verbatim, beside the `parameterisation.yaml` that produced
them. Only `triangles.csv` is read.

They were generated with [claimsgen](https://github.com/le-marais/claims-data-generator)
at commit `14a4cb1378ad4ad6f589cd45852b583feebe5b07`, which gives byte-identical
output for a given seed and configuration:

```
claimsgen generate --config synthetic/base-case/parameterisation.yaml \
  --seed 20260811 --start-year 1998 --years 12 --initial-book-size 20000 \
  --origin-basis accident --out synthetic/base-case

claimsgen generate --config synthetic/reference/parameterisation.yaml \
  --seed 20260814 --start-year 1998 --years 12 --initial-book-size 5000 \
  --origin-basis accident --out synthetic/reference
```

```
a796b3d9585ff8b7dbc75318d782be877f1f96a6a675fd79b99f5fe343157614  synthetic/base-case/triangles.csv
5b653dc59cc204243b2a68c09deed2d173b73e12ed14661629ff73a2b4338731  synthetic/base-case/exposure.csv
ee2df018c67ed3b51b0fb8867e6cbe24722cfad0b6758dc00c32614f8d7c165f  synthetic/reference/triangles.csv
068bbe126e58b131eeb75fe74eb46ef684156c7de55b3e844d72dfaeb3942747  synthetic/reference/exposure.csv
```

The `base-case` configuration departs from the generator's `motor-personal`
preset, which is calibrated to Schedule P private passenger auto. It has a
heavier third-party severity tail, lumpier settlements and stronger claims
inflation shocks, so that the monthly pattern is rough enough for the
smoothness penalty to have something to act on. The `reference` book keeps the
calibrated preset, so the benchmark is smooth market experience. The code
discards the first 12 origin months as exposure burn-in and keeps 120 origin by
120 development months (`src/triangledata/synthetic.py`).
