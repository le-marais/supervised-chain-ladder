"""Read one Schedule P dataset into the pipeline's containers.

:mod:`chainladder.schedulep` does the parsing, including the awkward part: the
``FuturePaid`` / ``FutureIncurred`` blocks are *incremental* post-valuation
cash flows and have to be cumulated onto the last observed value. This module
only fixes the folder layout and the incurred basis.
"""

import json
from pathlib import Path

from chainladder.schedulep import INCURRED_BASES
from chainladder.schedulep import load_dataset as _load_dataset

#: The incurred basis every Schedule P read in this paper uses: reported
#: incurred (paid plus case, ``ReportedIncurredTriangle``), which leaves out
#: the company's own bulk and IBNR reserves. The booked basis (Schedule P
#: Part 2 as filed) is ``"booked"``.
INCURRED_BASIS = "reported"

#: The processed-file key of the observed incurred triangle on that basis.
INCURRED_KEY = INCURRED_BASES[INCURRED_BASIS][0]

#: Folder name in ``data/schedule-p/processed`` for each line of business.
#: ``ppauto`` is spelled without an underscore before 98 in the source extract.
LINE_FOLDERS = {
    "comauto": "comauto_pos_98-07",
    "medmal": "medmal_pos_98-07",
    "othliab": "othliab_pos_98-07",
    "ppauto": "ppauto_pos98-07",
    "prodliab": "prodliab_pos_98-07",
    "wkcomp": "wkcomp_pos_98-07",
}


def dataset_path(root, line, class_id):
    """Path to one company's JSON within a line-of-business folder."""
    if line not in LINE_FOLDERS:
        raise ValueError(
            f"unknown line {line!r}; known lines are {sorted(LINE_FOLDERS)}")
    return Path(root) / LINE_FOLDERS[line] / f"{class_id}.json"


def load(root, line, class_id):
    """Return ``(paid, incurred)`` for one company-line dataset.

    Both carry their post-valuation run-off in ``future``, which is used only
    to score the fits against the actual outcome, never to fit them.
    """
    path = dataset_path(root, line, class_id)
    if not path.exists():
        raise FileNotFoundError(path)
    dataset = _load_dataset(path, incurred=INCURRED_BASIS)
    return dataset.paid, dataset.incurred
