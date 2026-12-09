import numpy as np
import pytest

from triangledata.reference import load_reference_pattern


def _write_square(path, rows):
    """Write cumulative rows as claimsgen's incremental triangles.csv."""
    lines = ["origin_month,dev_month,paid,paid_net,incurred,reported_count"]
    for i, row in enumerate(rows):
        month = f"2000-{i + 1:02d}"
        previous = 0.0
        for j, value in enumerate(row, start=1):
            increment = value - previous
            previous = value
            lines.append(f"{month},{j},{increment:.2f},{increment:.2f},{increment:.2f},0")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_reference_pattern_is_the_vwcl_of_the_closed_square(tmp_path):
    path = tmp_path / "reference.csv"
    _write_square(path, [
        [1.0, 1.0, 1.0],            # burn-in row, ignored
        [100.0, 200.0, 220.0],
        [50.0, 90.0, 99.0],
        [200.0, 420.0, 462.0],
    ])
    pattern = load_reference_pattern(path, burn_in=1, origins=3)
    np.testing.assert_allclose(pattern, [710.0 / 350.0, 781.0 / 710.0])


def test_too_few_rows_raises(tmp_path):
    path = tmp_path / "reference.csv"
    _write_square(path, [[1.0, 2.0, 3.0]] * 3)
    with pytest.raises(ValueError):
        load_reference_pattern(path, burn_in=1, origins=3)


def test_short_row_raises(tmp_path):
    path = tmp_path / "reference.csv"
    _write_square(path, [[1.0, 2.0, 3.0]] * 5)
    with pytest.raises(ValueError):
        load_reference_pattern(path, burn_in=1, origins=4)
