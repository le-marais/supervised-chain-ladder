import json

import pytest

from triangledata import schedulep



def _dataset(tmp_path, class_id=7, line_folder="comauto_pos_98-07"):
    """A two-year Schedule P JSON in the real extract's shape."""
    folder = tmp_path / line_folder
    folder.mkdir(parents=True)
    payload = {
        "ClassId": class_id,
        "ClassDataType": line_folder,
        "PaidTriangle": {"TriangleValues": [[1998, [10.0, 18.0]], [1999, [12.0]]]},
        "ReportedIncurredTriangle": {"TriangleValues": [[1998, [20.0, 19.0]], [1999, [22.0]]]},
        "FuturePaid": [[1998, []], [1999, [5.0]]],
        "FutureReportedIncurred": [[1998, []], [1999, [-2.0]]],
        "EarnedPremium": [[1998, 100.0], [1999, 110.0]],
    }
    (folder / f"{class_id}.json").write_text(json.dumps(payload), encoding="utf-8")
    return tmp_path


def test_line_folders_cover_the_six_extracts():
    assert schedulep.LINE_FOLDERS["comauto"] == "comauto_pos_98-07"
    # the ppauto folder genuinely has no underscore before 98
    assert schedulep.LINE_FOLDERS["ppauto"] == "ppauto_pos98-07"
    assert len(schedulep.LINE_FOLDERS) == 6


def test_unknown_line_raises():
    with pytest.raises(ValueError, match="unknown line"):
        schedulep.dataset_path("/nowhere", "motor", 1767)


def test_load_returns_the_paid_and_incurred_triangles(tmp_path):
    root = _dataset(tmp_path)
    paid, incurred = schedulep.load(root, "comauto", 7)
    assert dict(paid.observed) == {1998: [10.0, 18.0], 1999: [12.0]}
    assert dict(incurred.observed) == {1998: [20.0, 19.0], 1999: [22.0]}


def test_future_increments_are_cumulated_onto_the_last_observed(tmp_path):
    root = _dataset(tmp_path)
    paid, incurred = schedulep.load(root, "comauto", 7)
    # 1999 paid: last observed 12.0, future increment 5.0 -> cumulative 17.0
    assert dict(paid.future)[1999] == [17.0]
    # incurred movements may be negative: 22.0 + (-2.0) = 20.0
    assert dict(incurred.future)[1999] == [20.0]


def test_missing_file_raises(tmp_path):
    _dataset(tmp_path)
    with pytest.raises(FileNotFoundError):
        schedulep.load(tmp_path, "comauto", 999)


def test_real_othliab_6947_loads(schedule_p_root):
    paid, incurred = schedulep.load(schedule_p_root, "othliab", 6947)
    assert paid.n_dev == 10
    assert len(paid.observed) == 10
    assert incurred.n_dev == 10
    # every accident year completes to development 10 once the future is added
    for year, values in paid.observed:
        assert len(values) + len(dict(paid.future)[year]) == 10
