"""LHC arc-by-arc points."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

BPM_START_POINTS = ["BPM.9R2.B1", "BPM.10R2.B1", "BPM.11R2.B1"]


BPM_END_POINTS = ["BPM.9L3.B1", "BPM.10L3.B1", "BPM.11L3.B1"]


# Forward workers start at the start points, backward workers at the end points.
START_BPMS = [*BPM_START_POINTS, *BPM_END_POINTS]


def _start_rows(track: pd.DataFrame) -> np.ndarray:
    rows = track["name"].str.upper().isin(START_BPMS).to_numpy()
    # A start BPM missing from the data would silently leave its start noisy.
    assert set(track.loc[rows, "name"].str.upper()) == set(START_BPMS)
    return rows
