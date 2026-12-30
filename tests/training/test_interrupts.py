"""Ctrl-C in every fitter: what is returned from each point of a fit, and from a second run."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from accelmo.poco.calibrated import _CalibratedProblem
from accelmo.poco.fitter import _KnobProblem
from accelmo.tracking import fitter as fitter_module
from accelmo.tracking.fitter import tracking_lm_config
from accelmo.tracking.lm_problem import TrackingLMProblem
from accelmo.tracking.optimisation.loop import OptimisationLoop
from tests.support.arc_psb import _build_psb_arc_quad_controller
from tests.support.calibrated_orbit import _fitter, _series
from tests.support.closed_orbit import _absolute_series, _fitted, _truth
from tests.support.multiturn import _build

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.serial


def _interrupt(*args, **kwargs):
    raise KeyboardInterrupt


def _interrupt_after_one_step(monkeypatch: pytest.MonkeyPatch, problem: type) -> list:
    """Ctrl-C on the first evaluation after the start and one step are accepted."""
    evaluate, on_accept = problem.evaluate, problem.on_accept
    accepted = []

    def interrupted(self, params, iteration):
        if len(accepted) == 2:
            raise KeyboardInterrupt
        return evaluate(self, params, iteration)

    def record(self, params, point):
        accepted.append((self, params.copy()))
        on_accept(self, params, point)

    monkeypatch.setattr(problem, "evaluate", interrupted)
    monkeypatch.setattr(problem, "on_accept", record)
    return accepted


def test_lm_tracking_fit_returns_the_last_accepted_knobs(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctrl, _ = _build(tmp_path, seq_psb, loaded_psb_interface, solver=tracking_lm_config(200))
    accepted = _interrupt_after_one_step(monkeypatch, TrackingLMProblem)
    knobs = ctrl.run().knobs

    (problem, first), (_, second) = accepted
    assert problem.knobs(second) != problem.knobs(first)
    assert knobs == {name: problem.knobs(second)[name] for name in knobs}


@pytest.mark.slow
def test_closed_orbit_fit_returns_the_last_accepted_knobs(
    seq_psb: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    truth = _truth(seq_psb)
    accepted = _interrupt_after_one_step(monkeypatch, _KnobProblem)
    knobs, fitter = _fitted(seq_psb, [_absolute_series(seq_psb, truth, "nominal")])

    last = fitter.history[-1][0]
    assert len(accepted) == 2 and last != fitter.history[0][0]
    assert knobs == fitter.machine.accelerator.format_result_knobs(last)


def _calibrated_fitter(seq_k: Path):
    truth = _truth(seq_k, seed=8)
    series = [
        _series(seq_k, truth, label, "k_dhz2l4", gain=0.1)
        for label in ("nominal", "both", "opposite")
    ]
    return _fitter(seq_k, series, sigma_corrector=0.5)


@pytest.mark.slow
def test_calibrated_fit_returns_the_last_accepted_gains(
    seq_k: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fitter = _calibrated_fitter(seq_k)
    _interrupt_after_one_step(monkeypatch, _CalibratedProblem)
    try:
        result = fitter.run()
    finally:
        fitter.close()

    assert result.knobs == fitter.machine.accelerator.format_result_knobs(fitter.history[-1][0])
    assert result.extra["corrgain.DHZ2L4"] != 0.0


def test_adam_fit_interrupted_before_its_first_epoch_returns_the_start_knobs(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctrl, _ = _build_psb_arc_quad_controller(
        tmp_path=tmp_path, seq_psb=seq_psb, loaded_psb_interface=loaded_psb_interface
    )
    monkeypatch.setattr(OptimisationLoop, "_run_epoch", _interrupt)
    assert ctrl.run().knobs == ctrl.machine.worker_start_knobs


@pytest.mark.parametrize("solver", ["adam", "lm"])
def test_tracking_rerun_interrupted_during_setup_returns_the_start_knobs(
    solver: str,
    tmp_path: Path,
    seq_psb: Path,
    loaded_psb_interface,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if solver == "adam":
        ctrl, _ = _build_psb_arc_quad_controller(
            tmp_path=tmp_path, seq_psb=seq_psb, loaded_psb_interface=loaded_psb_interface
        )
    else:
        ctrl, _ = _build(tmp_path, seq_psb, loaded_psb_interface, solver=tracking_lm_config(200))
    start = ctrl.machine.worker_start_knobs
    assert ctrl.run().knobs != start

    monkeypatch.setattr(ctrl, "start_session", _interrupt)
    result = ctrl.run()
    assert result.knobs == start
    assert result.diagnostics is None


@pytest.mark.slow
def test_calibrated_rerun_interrupted_during_setup_reports_nothing_from_the_first_run(
    seq_k: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fitter = _calibrated_fitter(seq_k)
    try:
        assert fitter.run().extra["corrgain.DHZ2L4"] != 0.0
        monkeypatch.setattr(fitter, "start_workers", _interrupt)
        result = fitter.run()
    finally:
        fitter.close()

    start = fitter.machine.accelerator.format_result_knobs(fitter.machine.initial_knobs)
    assert result.knobs == start
    assert not any(result.extra.values())
    assert result.diagnostics is None
    assert result.covariance is None


def test_lm_fit_interrupted_during_uncertainty_returns_the_solved_knobs(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctrl, _ = _build(tmp_path, seq_psb, loaded_psb_interface, solver=tracking_lm_config(200))
    solve, solved = ctrl._solve_lm, []

    def record(*args):
        solved.append(solve(*args))
        return solved[-1]

    monkeypatch.setattr(ctrl, "_solve_lm", record)
    monkeypatch.setattr(fitter_module, "collect_uncertainty", _interrupt)
    knobs = ctrl.run().knobs

    assert knobs != ctrl.machine.worker_start_knobs
    assert knobs == {name: solved[0][name] for name in knobs}
