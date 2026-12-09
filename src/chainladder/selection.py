"""Schedule P dataset screens.

A dataset is dropped when *either* its paid or its incurred triangle fails a
rule:

1. any negative cumulative value, observed or out-of-sample;
2. a full accident-year row of zeros in the observed triangle;
3. an incomplete history.

These are the first three dataset-selection rules of Grove and Marais, *A
Multiplicative Loss Function for Chain Ladder*. They decide which companies
enter the reference group of the worked example
(:func:`triangledata.candidates.screen`).
"""

#: Rule 3: accident years in a full Schedule P history (1998-2007).
FULL_HISTORY = 10


def has_negative_cumulative(triangle):
    """True if any cumulative value is negative, observed or out-of-sample."""
    return (any(v < 0 for _, values in triangle.observed for v in values)
            or any(v < 0 for _, values in triangle.future for v in values))


def has_zero_row(triangle):
    """True if an observed accident-year row is zero throughout."""
    return any(values and all(v == 0 for v in values)
               for _, values in triangle.observed)


def has_complete_history(triangle, n_origins=FULL_HISTORY):
    """True if the triangle is a full ``n_origins`` square.

    Every accident year of the full history must be present, the observed row
    of accident year ``i`` must hold exactly ``n_origins - i`` values, and its
    out-of-sample values must complete the row.
    """
    if len(triangle.observed) != n_origins:
        return False
    future_by_year = dict(triangle.future)
    for index, (year, values) in enumerate(triangle.observed):
        if len(values) != n_origins - index:
            return False
        if len(values) + len(future_by_year.get(year, [])) != n_origins:
            return False
    return True
