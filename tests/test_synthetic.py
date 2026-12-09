from pathlib import Path

import pytest

from triangledata.synthetic import load_triangle, read_triangles

FIXTURE = Path(__file__).parent / "fixtures" / "triangle-tiny.csv"


def test_read_triangles_cumulates_the_incremental_cells():
    periods, rows = read_triangles(FIXTURE)
    assert periods == ["1998-01", "1998-02", "1998-03"]
    assert rows == [
        [1.0, 2.0, 3.0, 3.0],
        [10.0, 20.0, 30.0, 30.5],
        [100.0, 200.0, 300.0, 300.0],
    ]


def test_read_triangles_selects_the_requested_measure():
    _, rows = read_triangles(FIXTURE, measure="incurred")
    assert rows[0] == [5.0, 7.0, 8.0, 8.0]


def test_read_triangles_rejects_an_unknown_measure():
    with pytest.raises(ValueError, match="no 'settled' column"):
        read_triangles(FIXTURE, measure="settled")


def test_read_triangles_rejects_a_ragged_grid(tmp_path):
    ragged = tmp_path / "triangles.csv"
    ragged.write_text(
        "origin_month,dev_month,paid,paid_net,incurred,reported_count\n"
        "1998-01,1,1.00,1.00,1.00,1\n"
        "1998-01,2,1.00,1.00,1.00,0\n"
        "1998-02,1,10.00,10.00,10.00,1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="do not share one development grid"):
        read_triangles(ragged)


def test_load_triangle_trims_the_burn_in():
    tri = load_triangle(FIXTURE, burn_in=1, origins=2, devs=3)
    # Row 0 of the fixture is discarded as burn-in.
    assert [year for year, _ in tri.observed] == [0, 1]
    assert tri.observed[0][1][0] == 10.0


def test_load_triangle_splits_at_the_valuation_diagonal():
    tri = load_triangle(FIXTURE, burn_in=1, origins=2, devs=3)
    # Row r is observed at development 0..(origins - 1 - r), so with two origin
    # rows the first keeps two columns and the second keeps one. The fixture's
    # third development column falls below the diagonal for both rows.
    future = dict(tri.future)
    assert tri.observed[0][1] == [10.0, 20.0]
    assert future[0] == [30.0]
    assert tri.observed[1][1] == [100.0]
    assert future[1] == [200.0, 300.0]


def test_load_triangle_discards_runoff_beyond_devs():
    # The fixture's fourth development month is runoff past the devs window -
    # the old tail column by another name. It must never reach the container.
    tri = load_triangle(FIXTURE, burn_in=1, origins=2, devs=3)
    future = dict(tri.future)
    assert future[0] == [30.0]  # not 30.5


def test_observed_and_future_together_rebuild_the_row():
    _, rows = read_triangles(FIXTURE)
    tri = load_triangle(FIXTURE, burn_in=1, origins=2, devs=3)
    future = dict(tri.future)
    for r, values in tri.observed:
        assert values + future[r] == rows[1 + r][:3]


def test_load_triangle_rejects_a_file_with_too_few_rows():
    with pytest.raises(ValueError, match="need 4 origin rows"):
        load_triangle(FIXTURE, burn_in=1, origins=3, devs=3)


def test_load_triangle_rejects_rows_narrower_than_devs():
    with pytest.raises(ValueError, match="short by 1"):
        load_triangle(FIXTURE, burn_in=0, origins=3, devs=5)


def test_load_triangle_rejects_devs_narrower_than_origins():
    with pytest.raises(ValueError, match="narrower than origins"):
        load_triangle(FIXTURE, burn_in=0, origins=3, devs=2)
