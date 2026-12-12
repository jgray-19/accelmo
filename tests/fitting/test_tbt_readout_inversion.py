"""Inverting the BPM readout on turn-by-turn data recovers the true positions."""

from __future__ import annotations

import numpy as np
import pandas as pd
from turn_by_turn.structures import TbtData, TransverseData

from accelmo.fitting.bpm_readout import remove_readout_from_tbt

NAMES = ["BR3.BPM1L3", "BR3.BPM2L3", "BR3.BPM3L3"]
GAINS = {"bpmgain.x.BR3.BPM2L3": 0.25, "bpmgain.y.BR3.BPM1L3": -0.5}
ROLLS = {"bpmroll.BR3.BPM1L3": 0.01, "bpmroll.BR3.BPM2L3": -0.02}
ROUND_TRIP_TOLERANCE = 1e-14


def test_inversion_recovers_true_positions_and_leaves_unlisted_bpms() -> None:
    rng = np.random.default_rng(0)
    x_true, y_true = rng.normal(size=(2, 3, 5))
    gx = np.array([1.0, 1.25, 1.0])[:, None]
    gy = np.array([0.5, 1.0, 1.0])[:, None]
    theta = np.array([0.01, -0.02, 0.0])[:, None]
    c, s = np.cos(theta), np.sin(theta)
    x_read = gx * (c * x_true + s * y_true)
    y_read = gy * (-s * x_true + c * y_true)
    tbt = TbtData(
        matrices=[
            TransverseData(X=pd.DataFrame(x_read, index=NAMES), Y=pd.DataFrame(y_read, index=NAMES))
        ],
        nturns=5,
        bunch_ids=[0],
    )
    corrected = remove_readout_from_tbt(tbt, {**GAINS, **ROLLS})
    np.testing.assert_allclose(
        corrected.matrices[0].X.to_numpy(), x_true, atol=ROUND_TRIP_TOLERANCE, rtol=0
    )
    np.testing.assert_allclose(
        corrected.matrices[0].Y.to_numpy(), y_true, atol=ROUND_TRIP_TOLERANCE, rtol=0
    )
    np.testing.assert_array_equal(tbt.matrices[0].X.to_numpy(), x_read)
