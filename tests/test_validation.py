import json
from pathlib import Path

import numpy as np
import pytest

from supervisedcl import objective, reserves

PINNED = Path(__file__).resolve().parents[1] / "validation" / "expected-baseline.json"


def test_pinned_baseline_numbers():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import common

    triangle, _incurred = common.worked_dataset()
    pinned = json.loads(PINNED.read_text(encoding="utf-8"))
    fitted = objective.solve_core(triangle)
    np.testing.assert_allclose(fitted[:5], pinned["vwa-first-five"], rtol=1e-12)
    total = sum(reserves.reserves(triangle, fitted).values())
    assert total == pytest.approx(pinned["baseline-total-reserve"], rel=1e-12)
    true_total = sum(reserves.true_reserves(triangle).values())
    assert true_total == pytest.approx(pinned["true-total-reserve"], rel=1e-12)
