"""A one-epoch PSB arc fit of the sextupole errors, with uncertainties."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from accelmo.config import OptimiserConfig
from accelmo.machine.accelerators import PSB
from accelmo.machine.machine_state import merge_machine_states
from accelmo.tracking.plans import ArcByArcTrackingPlan
from tests.support.arc_psb import (
    PSB_BPM_END_POINTS,
    PSB_BPM_START_POINTS,
    PSB_TARGET_QX,
    PSB_TARGET_QY,
    PSB_TRACK_BPM_PATTERN,
)
from tests.support.fitters import make_fitter
from tests.support.settings import QUAD_TRACKING_DATA
from tests.support.tracks import _generate_nonoise_track

if TYPE_CHECKING:
    from pathlib import Path

    from accelmo.backend.madng.session import MadInterface
    from accelmo.optimisers.levenberg_marquardt import LevenbergMarquardtConfig
    from accelmo.tracking.fitter import TrackingFitter

# The nominal model has its sextupoles off, so no ``knl[3]`` knob would be created.
SEXTUPOLES_ON = {"kbr3xno311l1": 0.05}
ONE_EPOCH = OptimiserConfig(
    max_epochs=1, warmup_epochs=0, warmup_lr_start=1e-06, max_lr=1e-06, min_lr=1e-06
)


def sextupole_fitter(
    tmp_path: Path,
    seq_psb: Path,
    interface: MadInterface,
    *,
    num_batches: int | None,
    solver: OptimiserConfig | LevenbergMarquardtConfig = ONE_EPOCH,
    **options,
) -> TrackingFitter:
    track = tmp_path / "track.parquet"
    corrector, _, tune_knobs = _generate_nonoise_track(
        interface,
        64,
        track,
        0.0,
        bpm_pattern=PSB_TRACK_BPM_PATTERN,
        apply_orbit_correction=False,
        target_qx=PSB_TARGET_QX,
        target_qy=PSB_TARGET_QY,
    )
    return make_fitter(
        ArcByArcTrackingPlan(PSB_BPM_START_POINTS[:1], PSB_BPM_END_POINTS[:1]),
        PSB(
            ring=3,
            kinetic_energy=interface.accelerator.kinetic_energy,
            sequence_file=seq_psb,
            errors={"sextupole": {"knl[3]"}},
        ),
        track,
        log=tmp_path / "mad.log",
        solver=solver,
        machine_state={**merge_machine_states(corrector, tune_knobs), **SEXTUPOLES_ON},
        tracking_data=dataclasses.replace(QUAD_TRACKING_DATA, num_batches=num_batches),
        include_uncertainty=True,
        **options,
    )
