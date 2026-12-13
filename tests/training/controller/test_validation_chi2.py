"""Training and held-out validation losses are both chi² per weighted point: ≈ 1 at the truth."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from accelmo.config import OptimiserConfig, TrackingDataConfig, WorkerRuntime
from accelmo.machine.machine_state import merge_machine_states
from accelmo.tracking.config.models import MeasurementConfig, MeasurementDetails
from accelmo.tracking.plans import ArcByArcTrackingPlan
from tests.support.arc_lhc import BPM_END_POINTS, BPM_START_POINTS, _start_rows
from tests.support.energy import DPP_VALUE, FLATTOP_TURNS
from tests.support.fitters import make_fitter
from tests.support.tracks import POSITION_STD_DEV, _generate_nonoise_track

if TYPE_CHECKING:
    from pathlib import Path

    from accelmo.backend.madng.session import MadInterface

pytestmark = pytest.mark.serial

#: Standard deviations of chi²/N allowed around 1 (each reading may be seen by two workers).
N_SIGMA = 5.0


def test_training_and_validation_chi2_per_point_are_one_at_the_truth(
    tmp_path: Path, loaded_interface: MadInterface
) -> None:
    """Two noise draws of one setting, the first held out. Readings carry Gaussian noise of their declared σ and the starts are exact, so at the
    true knobs both the training and the held-out file's chi² per weighted point are 1 within noise."""
    clean = tmp_path / "clean.parquet"
    corrector, _, tune_knobs = _generate_nonoise_track(
        loaded_interface, FLATTOP_TURNS, clean, DPP_VALUE
    )
    rng = np.random.default_rng(20261123)
    files = [tmp_path / "held_out.parquet", tmp_path / "trained.parquet"]
    for track in files:
        frame = pd.read_parquet(clean)
        start_rows = _start_rows(frame)
        frame.loc[start_rows, ["var_x", "var_y"]] = np.inf
        for column in ("x", "y"):
            frame.loc[~start_rows, column] += rng.normal(
                0.0, POSITION_STD_DEV, int((~start_rows).sum())
            )
        frame.to_parquet(track, index=False)
    state = merge_machine_states(corrector, tune_knobs)

    fitter = make_fitter(
        ArcByArcTrackingPlan(BPM_START_POINTS, BPM_END_POINTS),
        loaded_interface.accelerator.copy_with(optimise_energy=True),
        MeasurementConfig({track: MeasurementDetails(machine_state=state) for track in files}),
        log=tmp_path / "mad.log",
        solver=OptimiserConfig(
            max_epochs=1, warmup_epochs=0, warmup_lr_start=1e-08, max_lr=1e-08, min_lr=1e-08
        ),
        runtime=WorkerRuntime(num_workers=3),
        tracking_data=TrackingDataConfig(
            num_batches=2, optimise_momenta=False, validation_fraction=0.5
        ),
        magnet_range="BPM.9R2.B1/BPM.9L3.B1",
    )
    truth = {"pt": loaded_interface.accelerator.dp2pt(DPP_VALUE)}
    session = fitter.start_session(
        {**fitter.machine.initial_model_values, **truth}, enable_validation=True
    )
    try:
        training = sum(session.training_losses(truth)) / session.n_training_points
        validation = session.validation_loss(truth)
        n_train, n_val = session.n_training_points, session.n_validation_points
    finally:
        session.terminate()

    print(f"chi2/N training {training:.4f} (N={n_train}), validation {validation:.4f} (N={n_val})")
    assert n_val > 0
    assert training == pytest.approx(1.0, abs=N_SIGMA * np.sqrt(4.0 / n_train))
    assert validation == pytest.approx(1.0, abs=N_SIGMA * np.sqrt(4.0 / n_val))
