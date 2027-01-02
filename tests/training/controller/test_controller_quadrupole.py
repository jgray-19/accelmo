"""
Quadrupole-focused integration tests for controller logic.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import TYPE_CHECKING

import pytest

from accelmo.machine.accelerators import LHC
from accelmo.machine.machine_state import merge_machine_states
from accelmo.tracking.fitter import TrackingFitter, tracking_lm_config
from accelmo.tracking.plans import ArcByArcTrackingPlan
from tests.support.evaluation import evaluate_controller_worker_loss, relative_truth_errors
from tests.support.fitters import make_fitter
from tests.support.settings import (
    LM_TEST_ITERATIONS,
    QUAD_RUNTIME,
    QUAD_TRACKING_DATA,
    _make_optimiser_config_quad,
)
from tests.support.tracks import _generate_nonoise_track

if TYPE_CHECKING:
    from pathlib import Path

    from accelmo.backend.madng.session import MadInterface
    from accelmo.config import OptimiserConfig


logger = logging.getLogger(__name__)
pytestmark = pytest.mark.serial
# lr = 1 is the quasi-Newton step; the first step (H0 = I) is capped at the knob scale.
LBFGS_SETTINGS = {
    "lbfgs": {
        "warmup_epochs": 0,
        "warmup_lr_start": 1.0,
        "max_lr": 1.0,
        "min_lr": 1.0,
        "lbfgs_max_step_norm": 1e-5,
        "max_epochs": 600,  # one full-batch step per epoch
    }
}


def _build_lhc_quad_controller(
    *,
    tmp_path: Path,
    seq_b1: Path,
    loaded_interface: MadInterface,
    start_marker: str,
    optimiser_config: OptimiserConfig | None = None,
) -> tuple[TrackingFitter, dict[str, float]]:
    magnet_range = "BPM.13R1.B1/BPM.13L2.B1"
    bpm_start_points = [f"BPM.{i}R1.B1" for i in range(13, 14)]
    bpm_end_points = [f"BPM.{i}L2.B1" for i in range(13, 14)]

    flattop_turns = 100
    off_magnet_path = tmp_path / "track_off_magnet.parquet"

    corrector_file, magnet_strengths, tune_knobs = _generate_nonoise_track(
        loaded_interface,
        flattop_turns,
        off_magnet_path,
        0.0,
        start_marker=start_marker,
        perturb_quads=True,
    )

    ctrl = make_fitter(
        ArcByArcTrackingPlan(bpm_start_points, bpm_end_points),
        LHC(beam=1, energy=6800, sequence_file=seq_b1, errors={"quad": {"k1"}}),
        off_magnet_path,
        log=tmp_path / "engine_logfile.log",
        solver=optimiser_config or _make_optimiser_config_quad(),
        machine_state=merge_machine_states(corrector_file, tune_knobs),
        runtime=QUAD_RUNTIME,
        tracking_data=QUAD_TRACKING_DATA,
        magnet_range=magnet_range,
        true_strengths=magnet_strengths.copy(),
    )
    return ctrl, magnet_strengths.copy()


@pytest.mark.parametrize("start_marker", ["MSIA.EXIT.B1", "E.CELL.12.B1"])
def test_controller_quad_opt_simple(
    tmp_path: Path,
    seq_b1: Path,
    start_marker: str,
    loaded_interface: MadInterface,
    controller_test_mode: str,
) -> None:
    ctrl, true_values = _build_lhc_quad_controller(
        tmp_path=tmp_path,
        seq_b1=seq_b1,
        loaded_interface=loaded_interface,
        start_marker=start_marker,
        optimiser_config=tracking_lm_config(LM_TEST_ITERATIONS),
    )
    logger.info("Starting controller with logfile at %s", tmp_path / "engine_logfile.log")
    if controller_test_mode == "loss_regression":
        initial_loss = evaluate_controller_worker_loss(ctrl, ctrl.machine.initial_knobs)
        true_loss = evaluate_controller_worker_loss(ctrl, true_values)
        assert true_loss < initial_loss * 1e-6
        return
    estimate = ctrl.run().knobs
    rel_error, rel_improvement = relative_truth_errors(
        estimate, true_values, ctrl.machine.initial_knobs
    )
    # measured 2026-11-12: rel error = rel improvement = 2.8e-6 (both start markers)
    assert rel_error < 1e-5
    assert rel_improvement < 1e-5


@pytest.mark.parametrize("optimiser_type", ["adam", "lbfgs"])
def test_controller_quad_opt_simple_without_early_stopping_reaches_truth(
    tmp_path: Path,
    seq_b1: Path,
    loaded_interface: MadInterface,
    controller_test_mode: str,
    optimiser_type: str,
) -> None:
    """The Adam and L-BFGS optimisers end to end (the other controller fits use Levenberg-Marquardt)."""
    ctrl, true_values = _build_lhc_quad_controller(
        tmp_path=tmp_path,
        seq_b1=seq_b1,
        loaded_interface=loaded_interface,
        start_marker="MSIA.EXIT.B1",
        # Never stop early: run every epoch.
        optimiser_config=dataclasses.replace(
            _make_optimiser_config_quad(),
            loss_change_tolerance=0.0,
            optimiser_type=optimiser_type,
            **LBFGS_SETTINGS.get(optimiser_type, {}),
        ),
    )
    if controller_test_mode == "loss_regression":
        initial_loss = evaluate_controller_worker_loss(ctrl, ctrl.machine.initial_knobs)
        true_loss = evaluate_controller_worker_loss(ctrl, true_values)
        assert true_loss < initial_loss * 1e-6
        return

    estimate = ctrl.run().knobs
    rel_error, rel_improvement = relative_truth_errors(
        estimate, true_values, ctrl.machine.initial_knobs
    )
    # measured: adam 8.2e-3 (2026-11-12), lbfgs 2.6e-7 (2026-12-31, 4 and 8 cpus)
    limit = {"adam": 2e-2, "lbfgs": 1e-5}[optimiser_type]
    assert rel_error < limit
    assert rel_improvement < limit
