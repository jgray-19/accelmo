"""Shared by the uncertainty tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from accelmo.config import TrackingDataConfig, WorkerRuntime
from accelmo.fitting.protocol import Evaluate
from accelmo.machine.machine_state import merge_machine_states
from accelmo.tracking.plans import ArcByArcTrackingPlan
from tests.support.fitters import make_fitter
from tests.support.tracks import _generate_nonoise_track

if TYPE_CHECKING:
    from accelmo.tracking.fitter import TrackingFitter


def _collect_epoch_gradient(ctrl: TrackingFitter, knob_updates: dict[str, float]) -> np.ndarray:
    """The training chi² gradient summed over all workers and batches."""
    gradient = np.zeros(len(ctrl.machine.knob_names), dtype=np.float64)
    channels = ctrl.session.training.channels
    for batch in range(ctrl.tracking_data.num_batches):
        channels.send_all(Evaluate(knob_updates, batch))
        for result in channels.recv_all():
            gradient += np.asarray(result.grad, dtype=np.float64).reshape(-1)
    return gradient


def _finite_difference_hessian(
    ctrl: TrackingFitter, base_knobs: dict[str, float], indices: np.ndarray
) -> np.ndarray:
    """Central differences of the summed training gradient in the knobs ``indices``."""
    names = ctrl.machine.knob_names
    matrix = np.zeros((indices.size, indices.size), dtype=np.float64)
    for col, knob_idx in enumerate(indices):
        name = names[knob_idx]
        step = max(1e-6, 1e-2 * max(abs(base_knobs[name]), 1e-4))
        plus_knobs = base_knobs.copy()
        minus_knobs = base_knobs.copy()
        plus_knobs[name] += step
        minus_knobs[name] -= step
        grad_plus = _collect_epoch_gradient(ctrl, plus_knobs)
        grad_minus = _collect_epoch_gradient(ctrl, minus_knobs)
        matrix[:, col] = (grad_plus[indices] - grad_minus[indices]) / (2.0 * step)
    return matrix


def _assert_matrices_close(measured: np.ndarray, predicted: np.ndarray, rel_tol: float) -> None:
    """The Frobenius norm of the difference is below ``rel_tol`` of the predicted norm."""
    scale = np.linalg.norm(predicted)
    assert scale > 0.0
    assert np.linalg.norm(measured - predicted) < rel_tol * scale


def _make_psb_fitter(
    tmp_path,
    seq_psb,
    loaded_psb_interface,
    *,
    bpm_start_points: list[str],
    bpm_end_points: list[str],
    num_workers: int,
    num_batches: int,
    exact_start_bpms: tuple[str, ...] = (),
    exact_start_columns: tuple[str, ...] = ("x", "y", "px", "py"),
    flattop_turns: int = 256,
    hessian: str = "true",
    knob_sigmas: dict[str, float] | None = None,
    bpm_gain_sigma: float | None = None,
):
    """A PSB ring-3 arc-by-arc quadrupole fitter on noise-free data, and its measurement file.

    ``exact_start_bpms`` are never observed: their declared variance is infinite.
    """
    from accelmo.config import OptimiserConfig, TrackingParameters
    from accelmo.machine.accelerators import PSB

    measurement_file = tmp_path / "track_off_magnet_psb.parquet"
    corrector_file, magnet_strengths, tune_knobs = _generate_nonoise_track(
        loaded_psb_interface,
        flattop_turns,
        measurement_file,
        0.0,
        perturb_quads=True,
        bpm_pattern=r"br3\.bpm.*",
        apply_orbit_correction=False,
        target_qx=0.17,
        target_qy=0.225,
    )
    if exact_start_bpms:
        track = pd.read_parquet(measurement_file)
        exact = track["name"].str.upper().isin([name.upper() for name in exact_start_bpms])
        track.loc[exact, [f"var_{column}" for column in exact_start_columns]] = np.inf
        track.to_parquet(measurement_file, index=False)
    optimiser_config = OptimiserConfig(
        max_epochs=1,
        warmup_epochs=0,
        warmup_lr_start=1e-6,
        max_lr=3e-4,
        min_lr=3e-4,
        optimiser_type="adam",
    )
    ctrl = make_fitter(
        ArcByArcTrackingPlan(bpm_start_points, bpm_end_points),
        PSB(
            ring=3,
            kinetic_energy=loaded_psb_interface.accelerator.kinetic_energy,
            sequence_file=seq_psb,
            errors={"quad": {"k1"}},
            dipole_fshift=False,
        ),
        measurement_file,
        log=tmp_path / "controller_psb_hessian.log",
        solver=optimiser_config,
        machine_state=merge_machine_states(corrector_file, tune_knobs),
        runtime=WorkerRuntime(num_workers=num_workers),
        tracking_data=TrackingDataConfig(num_batches=num_batches),
        true_strengths=magnet_strengths.copy(),
        parameters=TrackingParameters(
            uncertainty_hessian=hessian, knob_sigmas=knob_sigmas, bpm_gain_sigma=bpm_gain_sigma
        ),
    )
    return ctrl, measurement_file
