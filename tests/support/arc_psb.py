"""PSB ring-3 arc-by-arc points and tunes."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import pandas as pd

from accelmo.config import OptimiserConfig, WorkerRuntime
from accelmo.machine.accelerators import PSB
from accelmo.machine.machine_state import merge_machine_states
from accelmo.tracking.config.models import MeasurementConfig, MeasurementDetails
from accelmo.tracking.plans import ArcByArcTrackingPlan
from tests.support.fitters import make_fitter
from tests.support.settings import QUAD_TRACKING_DATA
from tests.support.tracks import _generate_nonoise_track

if TYPE_CHECKING:
    from pathlib import Path

    from accelmo.backend.madng.session import MadInterface
    from accelmo.optimisers.levenberg_marquardt import LevenbergMarquardtConfig
    from accelmo.tracking.fitter import InitialConditionsCallback, TrackingFitter

PSB_TARGET_QX = 0.17


PSB_TARGET_QY = 0.225


PSB_TRACK_BPM_PATTERN = r"br3\.bpm.*"


PSB_BPM_START_POINTS = ["BR3.BPM1L3", "BR3.BPM5L3", "BR3.BPM9L3"]


PSB_BPM_END_POINTS = ["BR3.BPM13L3", "BR3.BPM15L3", "BR3.BPM16L3"]


ADAM_CONFIG = OptimiserConfig(
    max_epochs=300,
    warmup_epochs=40,
    warmup_lr_start=1e-6,
    max_lr=3e-4,
    min_lr=3e-4,
    optimiser_type="adam",
)


def _build_psb_arc_quad_controller(
    *,
    tmp_path: Path,
    seq_psb: Path,
    loaded_psb_interface: MadInterface,
    flattop_turns: int = 64,
    optimiser_config: OptimiserConfig | LevenbergMarquardtConfig = ADAM_CONFIG,
    num_batches: int = 1,
    initial_conditions_callback: InitialConditionsCallback | None = None,
    shots: int = 1,
    validation_fraction: float = QUAD_TRACKING_DATA.validation_fraction,
) -> tuple[TrackingFitter, dict[str, float]]:
    """Build a PSB ring-3 arc-by-arc quadrupole fitter and its true strengths."""
    off_magnet_path = tmp_path / "track_off_magnet_psb.parquet"
    corrector_file, magnet_strengths, tune_knobs = _generate_nonoise_track(
        loaded_psb_interface,
        flattop_turns,
        off_magnet_path,
        0.0,
        perturb_quads=True,
        bpm_pattern=PSB_TRACK_BPM_PATTERN,
        apply_orbit_correction=False,
        target_qx=PSB_TARGET_QX,
        target_qy=PSB_TARGET_QY,
    )
    files = [off_magnet_path]
    if shots > 1:
        frame = pd.read_parquet(off_magnet_path)
        files = [tmp_path / f"shot{shot}.parquet" for shot in range(shots)]
        length = flattop_turns // shots
        for shot, path in enumerate(files):
            part = frame[(frame["turn"] - 1) // length == shot]
            part.assign(turn=part["turn"] - shot * length).to_parquet(path, index=False)
    state = merge_machine_states(corrector_file, tune_knobs)
    ctrl = make_fitter(
        ArcByArcTrackingPlan(PSB_BPM_START_POINTS, PSB_BPM_END_POINTS),
        PSB(
            ring=3,
            kinetic_energy=loaded_psb_interface.accelerator.kinetic_energy,
            sequence_file=seq_psb,
            errors={"quad": {"k1"}},
            dipole_fshift=False,
        ),
        MeasurementConfig({path: MeasurementDetails(machine_state=state) for path in files}),
        log=tmp_path / "controller_quad_opt_psb.log",
        solver=optimiser_config,
        runtime=WorkerRuntime(num_workers=4),
        tracking_data=dataclasses.replace(
            QUAD_TRACKING_DATA, num_batches=num_batches, validation_fraction=validation_fraction
        ),
        true_strengths=magnet_strengths,
        initial_conditions_callback=initial_conditions_callback,
        debug=False,
    )
    return ctrl, magnet_strengths
