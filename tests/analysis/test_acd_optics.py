"""Tracked-ACD omc3 optics of a PSB model against its closed twiss and linear error propagation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from accelmo.analysis.acd_optics import AcdDrive, ACDOpticsAnalysisConfig, model_acd_optics
from accelmo.analysis.optics_comparison import (
    PHASE_OBSERVABLES,
    FittedModel,
    model_beta,
    solve_closed_twiss,
)
from accelmo.backend.protocol import END_MARKER
from accelmo.backend.xtrack.model import XtrackModel
from accelmo.machine.accelerators import PSB

pytestmark = pytest.mark.serial

N_SAMPLES = 30
KNOB_SIGMA = 1e-3  # integrated gradient, 1/m
DRIVE = AcdDrive((0.162, 0.232), 0.05, 0.05, ramp_turns=500, flattop_turns=2048)


def test_tracked_beta_and_sigma_match_closed_twiss(seq_psb: Path, psb_model_dir: Path) -> None:
    accelerator = PSB(ring=3, sequence_file=seq_psb, errors={"quad": {"k1"}})
    knob_names = XtrackModel(accelerator).knob_names
    knobs = pd.Series(0.0, index=knob_names)
    covariance = pd.DataFrame(0.0, index=knob_names, columns=knob_names)
    # omc3 takes the free tune from the model split, so only tune-neutral errors compare.
    _, _, jacobian, _, _ = solve_closed_twiss(
        accelerator,
        FittedModel("nominal", Path(), {}),
        PHASE_OBSERVABLES,
        "$start/$end",
        observe=(END_MARKER,),
    )
    tune_jacobian = jacobian[:, -1, :3]
    direction = np.linalg.svd(tune_jacobian)[2][-1]
    covariance.iloc[:3, :3] = KNOB_SIGMA**2 * np.outer(direction, direction)
    linear = model_beta(accelerator, FittedModel("nominal", Path(), {}, knobs, None, covariance))
    names = [point[0] for point in linear.points]
    config = ACDOpticsAnalysisConfig(
        model_dir=psb_model_dir,
        harpy_options={
            "tunes": [0.162, 0.232, 0.0],
            "nattunes": [0.17, 0.225, 0.0],
            "driven_excitation": "acd",
            "turn_bits": 14,
            "output_bits": 10,
            "to_write": ["lin"],
        },
        optics_options={"accel": "psbooster", "ring": 3},
    )

    tracked = model_acd_optics(
        accelerator, {}, knobs, covariance, DRIVE, config, n_samples=N_SAMPLES
    )["beta"]

    columns = [names.index(point[0]) for point in tracked.points]
    beating = tracked.value / linear.value[:, columns] - 1
    ratio = tracked.sigma / linear.sigma[:, columns]
    print(f"beta rms {np.sqrt(np.mean(beating**2, axis=1))}, ratio {np.median(ratio, axis=1)}")
    assert len(columns) == len(names)
    assert np.sqrt(np.mean(beating**2)) < 0.01
    # The standard deviation of 30 samples is good to 13 %.
    np.testing.assert_allclose(np.median(ratio, axis=1), 1.0, atol=0.3)
