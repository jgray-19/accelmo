"""PSB quadrupole-focused integration tests for controller logic."""

from __future__ import annotations

import dataclasses
import logging
import math
from typing import TYPE_CHECKING

import psutil
import pytest

from accelmo.backend.madng.session import MadInterface
from accelmo.config import OptimiserConfig, WorkerRuntime
from accelmo.fitting.config import OutputConfig, SequenceConfig
from accelmo.machine.accelerators import PSB
from accelmo.machine.machine_state import merge_machine_states
from accelmo.tracking.config.helpers import single_measurement_config
from accelmo.tracking.fitter import ArcByArcFitter, FitterOptions, tracking_lm_config
from accelmo.tracking.lm_problem import TrackingLMProblem
from tests.training.controller_test_utils import (
    LM_TEST_ITERATIONS,
    QUAD_TRACKING_DATA,
    _generate_nonoise_track,
    evaluate_controller_worker_loss,
    relative_truth_errors,
)

if TYPE_CHECKING:
    from pathlib import Path

    from accelmo.optimisers.levenberg_marquardt import LevenbergMarquardtConfig
    from accelmo.tracking.fitter import InitialConditionsCallback


PSB_TARGET_QX = 0.17
PSB_TARGET_QY = 0.225
PSB_TRACK_BPM_PATTERN = r"br3\.bpm.*"
PSB_BPM_START_POINTS = ["BR3.BPM1L3", "BR3.BPM5L3", "BR3.BPM9L3"]
PSB_BPM_END_POINTS = ["BR3.BPM13L3", "BR3.BPM15L3", "BR3.BPM16L3"]
pytestmark = pytest.mark.serial

ADAM_CONFIG = OptimiserConfig(
    max_epochs=300,
    warmup_epochs=40,
    warmup_lr_start=1e-6,
    max_lr=3e-4,
    min_lr=3e-4,
    optimiser_type="adam",
)
# Their kicks never reach an observation point in this measurement layout.
UNOBSERVABLE = {"BR.QFO11.dk1l", "BR.QDE16.dk1l", "BR.QFO162.dk1l"}
# measured 2026-11-12: rel error = rel improvement = 1.2e-5
MAX_REL_ERROR = 5e-5


def _build_psb_arc_quad_controller(
    *,
    tmp_path: Path,
    seq_psb: Path,
    loaded_psb_interface: MadInterface,
    flattop_turns: int = 64,
    optimiser_config: OptimiserConfig | LevenbergMarquardtConfig = ADAM_CONFIG,
    num_batches: int = 1,
    initial_conditions_callback: InitialConditionsCallback | None = None,
) -> tuple[ArcByArcFitter, dict[str, float]]:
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
    ctrl = ArcByArcFitter(
        PSB(
            ring=3,
            kinetic_energy=loaded_psb_interface.accelerator.kinetic_energy,
            sequence_file=seq_psb,
            errors={"quad": {"k1"}},
            dipole_fshift=False,
        ),
        optimiser_config,
        WorkerRuntime(num_workers=4),
        dataclasses.replace(QUAD_TRACKING_DATA, num_batches=num_batches),
        SequenceConfig("$start/$end"),
        single_measurement_config(
            off_magnet_path, machine_state=merge_machine_states(corrector_file, tune_knobs)
        ),
        bpm_start_points=PSB_BPM_START_POINTS,
        bpm_end_points=PSB_BPM_END_POINTS,
        options=FitterOptions(
            output_config=OutputConfig(
                engine_logfile=tmp_path / "controller_quad_opt_psb.log",
                write_run_log=False,
            ),
            true_strengths=magnet_strengths,
            initial_conditions_callback=initial_conditions_callback,
            debug=False,
        ),
    )
    return ctrl, magnet_strengths


def test_controller_quad_psb_validation_loss_is_real_out_of_sample(
    tmp_path: Path,
    seq_psb: Path,
    loaded_psb_interface: MadInterface,
) -> None:
    """Arc-by-arc PSB fit yields a genuine held-out validation loss (not None).

    The arc-by-arc plan enables validation, so DataManager reserves a disjoint
    set of turns. TrackingSession.validation_loss evaluates the validation workers, which
    track ONLY those held-out turns, and must return a real number. Because the
    held-out turns are noise-free samples of the same machine, the out-of-sample
    loss must strongly prefer the true quadrupole strengths over the perturbed
    initial guess.
    """
    ctrl, true_values = _build_psb_arc_quad_controller(
        tmp_path=tmp_path,
        seq_psb=seq_psb,
        loaded_psb_interface=loaded_psb_interface,
    )
    assert ctrl.tracking_plan.enable_validation
    # Turns were genuinely held out, disjoint from every training batch.
    assert ctrl.data_manager.validation_turn_batches
    training_turns = {t for batch in ctrl.data_manager.turn_batches for t in batch}
    validation_turns = {t for batch in ctrl.data_manager.validation_turn_batches for t in batch}
    assert training_turns.isdisjoint(validation_turns)

    ctrl.start_session(ctrl.machine.initial_knobs, enable_validation=True)
    try:
        val_initial = ctrl.session.validation_loss(ctrl.machine.initial_knobs)
        val_true = ctrl.session.validation_loss(true_values)
    finally:
        ctrl.session.terminate()

    # A genuine out-of-sample number, never None when validation is enabled.
    assert val_initial is not None and math.isfinite(val_initial)
    assert val_true is not None and math.isfinite(val_true)
    # Held-out loss prefers the true strengths: a real overfitting signal.
    assert val_true < val_initial, (
        f"Held-out validation loss should prefer true strengths "
        f"(initial={val_initial:.3e}, true={val_true:.3e})"
    )


def _lm_fitter(tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface, **kwargs):
    """The 256-turn, 4-batch Levenberg-Marquardt quadrupole fit and its true strengths."""
    tmp_path.mkdir(exist_ok=True)
    return _build_psb_arc_quad_controller(
        tmp_path=tmp_path,
        seq_psb=seq_psb,
        loaded_psb_interface=loaded_psb_interface,
        flattop_turns=256,
        optimiser_config=tracking_lm_config(LM_TEST_ITERATIONS),
        num_batches=4,
        **kwargs,
    )


def _assert_reaches_truth(ctrl, result, magnet_strengths) -> None:
    assert set(result.knobs) == set(magnet_strengths)
    assert set(result.uncertainties) == set(magnet_strengths)
    rel_error, rel_improvement = relative_truth_errors(
        result.knobs, magnet_strengths, ctrl.machine.initial_knobs, UNOBSERVABLE
    )
    assert rel_error < MAX_REL_ERROR
    assert rel_improvement < MAX_REL_ERROR


def test_controller_quad_opt_psb_ring3(
    tmp_path: Path,
    seq_psb: Path,
    loaded_psb_interface: MadInterface,
    controller_test_mode: str,
) -> None:
    """Run a PSB ring-3 quadrupole optimisation scenario."""
    ctrl, magnet_strengths = _lm_fitter(tmp_path, seq_psb, loaded_psb_interface)
    if controller_test_mode == "loss_regression":
        initial_loss = evaluate_controller_worker_loss(ctrl, ctrl.machine.initial_knobs)
        true_loss = evaluate_controller_worker_loss(ctrl, magnet_strengths)
        assert true_loss < initial_loss * 1e-3
        return
    _assert_reaches_truth(ctrl, ctrl.run(), magnet_strengths)


def test_loss_only_trials_leave_the_lm_fit_unchanged(
    tmp_path: Path, seq_psb: Path, monkeypatch
) -> None:
    """A trial scored by plain tracking is the TPSA loss to the bit, so the fit is the same.

    Each fit generates its data on a fresh interface: generating twice on one shifts the data.
    """

    def fit(name: str):
        interface = MadInterface(accelerator=PSB(ring=3, sequence_file=seq_psb))
        return _lm_fitter(tmp_path / name, seq_psb, interface)[0].run()

    with_trials = fit("with")
    monkeypatch.setattr(TrackingLMProblem, "loss_only_trials", False)
    assert with_trials.knobs == fit("without").knobs


def test_lm_fit_survives_a_killed_mad_process(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface, caplog
) -> None:
    """SIGKILL one worker's MAD-NG after the first accepted step: its worker restarts it."""
    killed: list[int] = []

    def kill_one_mad(*_) -> None:
        if not killed:
            (mad,) = psutil.Process(ctrl.session.training.workers[0].pid).children()
            mad.kill()
            killed.append(mad.pid)

    ctrl, magnet_strengths = _lm_fitter(
        tmp_path, seq_psb, loaded_psb_interface, initial_conditions_callback=kill_one_mad
    )
    with caplog.at_level(logging.WARNING):
        result = ctrl.run()
    assert len(killed) == 1
    assert caplog.text.count("MAD-NG died and is restarted") == 1
    _assert_reaches_truth(ctrl, result, magnet_strengths)
