"""PSB quadrupole-focused integration tests for controller logic."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

import psutil
import pytest

from accelmo.backend.madng.session import MadInterface
from accelmo.machine.accelerators import PSB
from accelmo.tracking.fitter import tracking_lm_config
from accelmo.tracking.lm_problem import TrackingLMProblem
from tests.support.arc_psb import (
    _build_psb_arc_quad_controller,
)
from tests.support.evaluation import evaluate_controller_worker_loss, relative_truth_errors
from tests.support.settings import LM_TEST_ITERATIONS

if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.serial

# Their kicks never reach an observation point in this measurement layout.
UNOBSERVABLE = {"BR.QFO11.dk1l", "BR.QDE16.dk1l", "BR.QFO162.dk1l"}
# measured 2026-11-12: rel error = rel improvement = 1.2e-5
MAX_REL_ERROR = 5e-5


def test_controller_quad_psb_validation_loss_is_real_out_of_sample(
    tmp_path: Path,
    seq_psb: Path,
    loaded_psb_interface: MadInterface,
) -> None:
    """Arc-by-arc PSB fit yields a genuine held-out validation loss (not None).

    The arc-by-arc plan enables validation, so DataManager holds out one of the two
    shots. TrackingSession.validation_loss evaluates the validation workers, which
    track ONLY its turns, and must return a real number. Because the
    held-out turns are noise-free samples of the same machine, the out-of-sample
    loss must strongly prefer the true quadrupole strengths over the perturbed
    initial guess.
    """
    ctrl, true_values = _build_psb_arc_quad_controller(
        tmp_path=tmp_path,
        seq_psb=seq_psb,
        loaded_psb_interface=loaded_psb_interface,
        shots=2,
        validation_fraction=0.5,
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
