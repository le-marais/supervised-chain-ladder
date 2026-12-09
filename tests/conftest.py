from pathlib import Path

import pytest

from triangledata import synthetic
from chainladder.triangle import Triangle  # importable once triangledata.synthetic ran

REPO = Path(__file__).resolve().parents[1]
TRIANGLE_PATH = REPO / "data" / "synthetic" / "base-case" / "triangles.csv"


@pytest.fixture
def tiny():
    """4-origin fixture; every hand-computed model number in the tests comes from it.

    Ratios: dev 0 = (2.0, 2.1, 1.8) on volumes (100, 80, 120) at lags (2, 1, 0);
    dev 1 = (1.3, 1.25) on volumes (200, 168) at lags (1, 0);
    dev 2 = (1.1,) on volume (260,) at lag (0,).
    """
    return Triangle(
        observed=[
            (0, [100.0, 200.0, 260.0, 286.0]),
            (1, [80.0, 168.0, 210.0]),
            (2, [120.0, 216.0]),
            (3, [90.0]),
        ],
        future=[
            (0, []),
            (1, [231.0]),
            (2, [259.2, 285.12]),
            (3, [171.0, 213.75, 235.125]),
        ],
    )


@pytest.fixture(scope="session")
def committed():
    return synthetic.load_triangle(TRIANGLE_PATH)


SCHEDULE_P_ROOT = REPO / "build" / "schedule-p"


@pytest.fixture(scope="session")
def schedule_p_root():
    """The Schedule P extracts, parsed from data/schedule-p/ on first use."""
    if not SCHEDULE_P_ROOT.exists():
        from chainladder.rawschedulep import process_raw
        process_raw(REPO / "data" / "schedule-p", SCHEDULE_P_ROOT)
    return SCHEDULE_P_ROOT
