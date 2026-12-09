import json

import numpy as np
import pytest

from chainladder.schedulep import load_dataset
from chainladder.triangle import Triangle
from triangledata import candidates
from triangledata.schedulep import LINE_FOLDERS


def _square(base, ratios):
    """A complete 10x10 observed/future pair developing by fixed ratios."""
    observed, future = [], []
    for i in range(10):
        row = [base * (1.0 + 0.01 * i)]
        for r in ratios:
            row.append(row[-1] * r)
        observed.append((1998 + i, row[: 10 - i]))
        future.append((1998 + i, row[10 - i:]))
    return observed, future


RATIOS = [1.9, 1.3, 1.15, 1.07, 1.03, 1.01, 1.005, 1.002, 1.001]


def _write_dataset(tmp_path, class_id=7, ratios=RATIOS):
    folder = tmp_path / LINE_FOLDERS["wkcomp"]
    folder.mkdir(parents=True, exist_ok=True)
    p_obs, p_fut = _square(50.0, ratios)
    i_obs, i_fut = _square(80.0, ratios)
    payload = {
        "ClassId": class_id,
        "ClassDataType": folder.name,
        "PaidTriangle": {"TriangleValues": [[y, v] for y, v in p_obs]},
        "IncurredTriangle": {"TriangleValues": [[y, v] for y, v in i_obs]},
        # increments, as in the real extracts: differences from the last observed
        "FuturePaid": [[y, _increments(dict(p_obs)[y], v)] for y, v in p_fut],
        "FutureIncurred": [[y, _increments(dict(i_obs)[y], v)] for y, v in i_fut],
        "EarnedPremium": [[1998 + i, 100.0 + i] for i in range(10)],
    }
    path = folder / f"{class_id}.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _increments(observed_row, future_row):
    last = observed_row[-1]
    out = []
    for value in future_row:
        out.append(value - last)
        last = value
    return out


def test_clean_square_passes_screen(tmp_path):
    dataset = load_dataset(_write_dataset(tmp_path), incurred="booked")
    assert candidates.screen(dataset) is None


def test_incomplete_history_is_rejected(tmp_path):
    path = _write_dataset(tmp_path)
    data = json.loads(path.read_text())
    data["PaidTriangle"]["TriangleValues"] = data["PaidTriangle"]["TriangleValues"][1:]
    data["FuturePaid"] = data["FuturePaid"][1:]
    path.write_text(json.dumps(data))
    assert candidates.screen(load_dataset(path, incurred="booked")) is not None


def test_zero_cumulative_incurred_is_rejected(tmp_path):
    path = _write_dataset(tmp_path)
    data = json.loads(path.read_text())
    # a mid-row zero: not a full zero row, not negative, history complete -
    # only the strict-positivity rule can catch it
    data["IncurredTriangle"]["TriangleValues"][8][1][1] = 0.0
    path.write_text(json.dumps(data))
    reason = candidates.screen(load_dataset(path, incurred="booked"))
    assert reason == "non-positive cumulative incurred"


def test_vw_ratios_recover_a_uniform_pattern():
    observed, _ = _square(50.0, RATIOS)
    triangle = Triangle(observed=observed, future=[])
    np.testing.assert_allclose(candidates.vw_ratios(triangle), RATIOS)
