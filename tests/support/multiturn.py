"""PSB multi-turn AC-dipole fits and their initial-condition setup."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from accelmo.config import OptimiserConfig, TrackingDataConfig, TrackingParameters, WorkerRuntime
from accelmo.machine.accelerators import PSB
from accelmo.machine.machine_state import merge_machine_states
from accelmo.tracking.config.helpers import single_measurement_config
from accelmo.tracking.fitter import TrackingFitter, tracking_lm_config
from accelmo.tracking.plans import ACDMultiTurnTrackingPlan
from tests.support.acd import (
    PSB_HORIZONTAL_ACD_VOLTAGE,
    PSB_VERTICAL_ACD_VOLTAGE,
    _generate_acd_track,
)
from tests.support.fitters import make_fitter

if TYPE_CHECKING:
    from pathlib import Path

    from accelmo.backend.madng.session import MadInterface
    from accelmo.optimisers.levenberg_marquardt import LevenbergMarquardtConfig
    from accelmo.tracking.ic_iteration import Step
from accelmo.tracking.config import MeasurementConfig

if TYPE_CHECKING:
    from pathlib import Path

    from accelmo.backend.madng.session import MadInterface


DRIVE_TUNES = (0.16, 0.24)  # as in _generate_acd_track


RAMP_TURNS = 3


FLATTOP_TURNS = 30


ACD_BEFORE = "HACMAP_before"


ACD_AFTER = "HACMAP_after"


START_OFFSET = {"x": 1e-4, "px": 1e-5, "y": -1e-4, "py": -1e-5}


def kick_knobs(volts, lags, suffix: str = "") -> dict[str, float]:
    """(a, b) kicker knobs of volt sin(2 pi (turn freq + lag)) per plane (h, v)."""
    knobs = {}
    for plane, volt, lag in zip(("hackicker", "vackicker"), volts, lags, strict=True):
        knobs[f"{plane}_a.volt{suffix}"] = volt * np.cos(2 * np.pi * lag)
        knobs[f"{plane}_b.volt{suffix}"] = volt * np.sin(2 * np.pi * lag)
    return knobs


def kick_error(knobs: dict[str, float], truth: dict[str, float] | None = None) -> float:
    """Max over planes of max |(a, b) - truth| / max |truth (a, b)|."""
    truth = truth or _truth_acd_knobs()
    errors = []
    for plane in ("hackicker", "vackicker"):
        names = [n for n in truth if n.startswith(plane)]
        ref = np.array([truth[n] for n in names])
        fit = np.array([knobs[n] for n in names])
        errors.append(np.max(np.abs(fit - ref)) / np.max(np.abs(ref)))
    return max(errors)


def _truth_acd_knobs(ramp_turns: int = RAMP_TURNS) -> dict[str, float]:
    """xtrack lag 0 at at_turn = ramp_turns (first flattop pass) is MAD turn 1."""
    return kick_knobs(
        (PSB_HORIZONTAL_ACD_VOLTAGE, PSB_VERTICAL_ACD_VOLTAGE),
        [(ramp_turns - 1) * freq for freq in DRIVE_TUNES],
    )


def _generate(iface: MadInterface, data: Path) -> tuple:
    """xtrack truth written to ``data``: (correctors, strengths, tune knobs)."""
    return _generate_acd_track(iface, FLATTOP_TURNS, data, dpp_value=0.0, ramp_up_turns=RAMP_TURNS)


def _build(
    tmp_path: Path,
    seq_psb: Path,
    iface: MadInterface,
    solver: OptimiserConfig | LevenbergMarquardtConfig | None = None,
    start_offset: dict[str, float] | None = None,
    backend: str = "madng",
    track_backward: bool = False,
    closure_variances: dict[tuple[str, int], float] | None = None,
    turns_per_track: int = FLATTOP_TURNS - 1,
    track: tuple | None = None,
):
    """Fitter on xtrack truth; ``start_offset`` shifts the measured starts.

    The forward start is the before-marker at turn 1; with ``track_backward`` the backward
    start is the after-marker ``turns_per_track`` turns later (fitted starts, LM, no
    uncertainty). ``closure_variances`` sets every variance column of a (marker, turn) row.
    Returns the true starts too.
    """
    data = tmp_path / "acd_multiturn.parquet"
    correctors, strengths, tune_knobs = track or _generate(iface, data)
    frame = pd.read_parquet(data)
    start_rows = [(frame["name"] == ACD_BEFORE) & (frame["turn"] == 1)]
    if track_backward:
        start_rows.append((frame["name"] == ACD_AFTER) & (frame["turn"] == FLATTOP_TURNS))
    truth_starts = np.array([frame.loc[r, list(START_OFFSET)].to_numpy()[0] for r in start_rows])
    for start_row in start_rows:
        for column, offset in (start_offset or {}).items():
            frame.loc[start_row, column] += offset
    for (name, turn), variance in (closure_variances or {}).items():
        row = (frame["name"] == name) & (frame["turn"] == turn)
        frame.loc[row, ["var_x", "var_px", "var_y", "var_py"]] = variance
    frame.to_parquet(data, index=False)
    accelerator = PSB(
        ring=3,
        kinetic_energy=iface.accelerator.kinetic_energy,
        sequence_file=seq_psb,
        errors={"acd": {"volt"}},
        acd_drive_tunes=(DRIVE_TUNES,),
        backend=backend,
        dipole_fshift=False,
    )
    start = {name: 0.9 * value for name, value in _truth_acd_knobs().items()}
    if solver is None and track_backward:
        solver = tracking_lm_config(200)
    ctrl = make_fitter(
        ACDMultiTurnTrackingPlan(accelerator.ac_dipole_name, turns_per_track, track_backward),
        accelerator,
        data,
        log=tmp_path / "mad.log",
        solver=solver
        or OptimiserConfig(
            max_epochs=200, warmup_epochs=0, warmup_lr_start=0.001, max_lr=0.001, min_lr=0.001
        ),
        machine_state=merge_machine_states(correctors, tune_knobs),
        runtime=WorkerRuntime(),  # the tests limit workers by CPU affinity
        include_uncertainty=not track_backward,
        parameters=TrackingParameters(fit_start_coords=start_offset is not None or track_backward),
        initial_knob_strengths={**strengths, **start},
    )
    return ctrl, truth_starts


IC_ERRORS = {"acd": {"volt"}}


def _setup(
    tmp_path: Path,
    seq_psb: Path,
    iface: MadInterface,
    drop_turns: int = 0,
    gains: dict[str, float] | None = None,
    gain_sigma: float | None = None,
    rolls: dict[str, float] | None = None,
    roll_sigma: float | None = None,
    group_qfo: bool = False,
    optimise_momenta: bool = False,
    kick_groups: list[list[int]] | None = None,
):
    """xtrack truth with offset measured start; returns factory, truth strengths, truth start.

    ``drop_turns`` > 0 adds a second file: the first without its first ``drop_turns`` turns.
    """
    data = tmp_path / "acd_multiturn.parquet"
    correctors, strengths, tune_knobs = _generate_acd_track(
        iface,
        FLATTOP_TURNS,
        data,
        dpp_value=0.0,
        ramp_up_turns=RAMP_TURNS,
        equal_qfo_pairs=group_qfo,
    )
    frame = pd.read_parquet(data)
    start_row = (frame["name"] == ACD_BEFORE) & (frame["turn"] == 1)
    truth_start = frame.loc[start_row, list(START_OFFSET)].to_numpy()[0]
    for column, offset in START_OFFSET.items():
        frame.loc[start_row, column] += offset
    for bpm, theta in (rolls or {}).items():  # (x, y)_read = R(theta) (x, y), R = [[c, s], [-s, c]]
        rows = frame["name"] == bpm
        x, y = frame.loc[rows, "x"].copy(), frame.loc[rows, "y"].copy()
        frame.loc[rows, "x"] = np.cos(theta) * x + np.sin(theta) * y
        frame.loc[rows, "y"] = -np.sin(theta) * x + np.cos(theta) * y
    for bpm, gain in (gains or {}).items():  # the BPMs report (1 + g) x position
        frame.loc[frame["name"] == bpm, ["x", "y"]] *= 1.0 + gain
    frame.to_parquet(data, index=False)
    measurement = single_measurement_config(
        data, machine_state=merge_machine_states(correctors, tune_knobs)
    )
    if drop_turns:
        later = tmp_path / "acd_multiturn_later.parquet"
        frame[frame["turn"] > drop_turns].to_parquet(later, index=False)
        details = next(iter(measurement.measurements.values()))
        measurement = MeasurementConfig({data: details, later: details})

    def fitter_for(step: Step) -> TrackingFitter:
        accelerator = PSB(
            ring=3,
            kinetic_energy=iface.accelerator.kinetic_energy,
            sequence_file=seq_psb,
            errors=step.errors,
            group_quadrupoles_by_cell=group_qfo and "quad" in step.errors,
            acd_drive_tunes=(DRIVE_TUNES,) * (2 if drop_turns else 1),
            dipole_fshift=False,
        )
        return make_fitter(
            ACDMultiTurnTrackingPlan(
                accelerator.ac_dipole_name, min(step.n_turns or FLATTOP_TURNS, FLATTOP_TURNS - 1)
            ),
            accelerator,
            measurement,
            log=tmp_path / "mad.log",
            solver=tracking_lm_config(200),
            runtime=WorkerRuntime(num_workers=1),
            tracking_data=TrackingDataConfig(num_batches=1, optimise_momenta=optimise_momenta),
            parameters=TrackingParameters(
                fit_start_coords=step.fit_start_coords,
                bpm_gain_sigma=gain_sigma,
                bpm_roll_sigma=roll_sigma,
                kick_groups=kick_groups,
            ),
            initial_knob_strengths=step.knobs,
            initial_starts=step.starts,
        )

    return fitter_for, strengths, truth_start


GAINS = {"BR3.BPM1L3": 0.03, "BR3.BPM4L3": -0.02, "BR3.BPM7L3": 0.05}
