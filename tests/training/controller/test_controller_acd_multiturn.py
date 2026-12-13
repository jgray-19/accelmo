"""ACD multi-turn mode: forward multi-turn tracking through the model AC kickers vs xtrack truth."""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest

from accelmo.tracking.fitter import TrackingFitter, tracking_lm_config
from accelmo.tracking.ic_iteration import Step
from accelmo.tracking.lm_problem import TrackingLMProblem
from tests.support.acd import PSB_HORIZONTAL_ACD_VOLTAGE, PSB_VERTICAL_ACD_VOLTAGE
from tests.support.evaluation import evaluate_controller_worker_losses
from tests.support.multiturn import (
    ACD_AFTER,
    ACD_BEFORE,
    DRIVE_TUNES,
    FLATTOP_TURNS,
    RAMP_TURNS,
    START_OFFSET,
    _build,
    _generate,
    _setup,
    _truth_acd_knobs,
    kick_error,
    kick_knobs,
)
from tests.support.settings import UNIT_LOSS

if TYPE_CHECKING:
    from pathlib import Path

    from accelmo.backend.madng.session import MadInterface

pytest.importorskip("xtrack_tools")
pytestmark = pytest.mark.serial


def test_acd_multiturn_loss_minimal_at_truth(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface
) -> None:
    """Truth magnets + truth kick reproduce the xtrack data to the integrator floor."""
    ctrl, _ = _build(tmp_path, seq_psb, loaded_psb_interface)
    truth = _truth_acd_knobs()
    shifted = _truth_acd_knobs(RAMP_TURNS + 1e-3 / DRIVE_TUNES[0])
    shifted = {**truth, **{k: v for k, v in shifted.items() if k.startswith("hackicker")}}
    scaled = {k: v * 1.001 if k.startswith("vackicker") else v for k, v in truth.items()}
    loss_truth, loss_lag, loss_volt = evaluate_controller_worker_losses(
        ctrl, [truth, shifted, scaled]
    )
    # measured 2026-11-12: lag + 1e-3 is 6.7e7 x truth, volt x 1.001 is 1.5e6 x truth
    assert loss_truth < 1e-18 * UNIT_LOSS
    assert loss_lag > 1e6 * loss_truth
    assert loss_volt > 1e5 * loss_truth


@pytest.mark.parametrize("backend", ["madng", "mixed"])
def test_acd_multiturn_fit_recovers_kick(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface, backend: str
) -> None:
    """From 0.9 x truth, fitting the (a, b) kick (magnets at truth) recovers the xtrack kick."""
    ctrl, _ = _build(
        tmp_path, seq_psb, loaded_psb_interface, solver=tracking_lm_config(200), backend=backend
    )
    fitted = ctrl.run().knobs
    rel_error = kick_error(fitted)
    rel_improvement = rel_error / kick_error(ctrl.machine.initial_knobs)
    # measured 2026-11-13 (LM): kick error 6.3e-7, improvement 6.3e-6
    assert rel_error < 1e-6
    assert rel_improvement < 1e-5


def test_acd_multiturn_grouped_files_share_one_amplitude_per_plane(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface
) -> None:
    """Two files of one kick, the second starting 3 turns later: one amplitude per plane is
    fitted, and each file keeps its own drive phase."""
    drop = 3
    fitter_for, strengths, _ = _setup(
        tmp_path, seq_psb, loaded_psb_interface, drop_turns=drop, kick_groups=[[0, 1]]
    )
    volts = (PSB_HORIZONTAL_ACD_VOLTAGE, PSB_VERTICAL_ACD_VOLTAGE)
    lags = [[(RAMP_TURNS - 1 + file * drop) * q for q in DRIVE_TUNES] for file in range(2)]
    truth, start = {}, {}
    for file, lag in enumerate(lags):
        truth |= kick_knobs(volts, lag, f"_f{file}")
        start |= kick_knobs([0.9 * v for v in volts], [x + 0.02 for x in lag], f"_f{file}")

    step = Step(
        errors={"acd": {"volt"}},
        fit_start_coords=True,
        knobs={**strengths, **start},
        starts=None,
        n_turns=FLATTOP_TURNS - 1 - drop,
    )
    result = fitter_for(step).run()

    for plane, volt in zip(("hackicker", "vackicker"), volts, strict=True):
        assert result.fit_knobs[f"{plane}.amp_g0"] == pytest.approx(volt, rel=1e-6)
    np.testing.assert_allclose(
        [result.knobs[n] for n in truth], list(truth.values()), rtol=0, atol=1e-6 * max(volts)
    )
    assert set(result.uncertainties) == set(truth)
    assert list(result.covariance.index) == list(result.fit_knobs)
    sigma = np.sqrt(np.diag(result.covariance))
    assert np.all(sigma > 0)


@pytest.mark.parametrize("backend", ["madng", "mixed"])
def test_acd_multiturn_fit_recovers_start_and_kick(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface, backend: str
) -> None:
    """A wrong measured start is refitted with the kick: both return to the xtrack truth."""
    ctrl, truth_starts = _build(
        tmp_path,
        seq_psb,
        loaded_psb_interface,
        solver=tracking_lm_config(200),
        start_offset=START_OFFSET,
        backend=backend,
    )
    fitted = ctrl.run().knobs
    rel_error = kick_error(fitted)
    rel_improvement = rel_error / kick_error(ctrl.machine.initial_knobs)
    start_error = np.abs(ctrl.fitted_starts[0] - truth_starts[0])
    start_rel_error = np.max(start_error / np.abs(truth_starts[0]))
    start_rel_improvement = np.max(start_error / np.abs(list(START_OFFSET.values())))
    # measured 2026-11-12: kick 4.7e-7 / 4.7e-6, start 1.9e-5 / 8.2e-6
    assert rel_error < 1e-6
    assert rel_improvement < 1e-5
    assert start_rel_error < 5e-5
    assert start_rel_improvement < 2e-5


def test_acd_multiturn_mixed_matches_madng_knobs_and_true_hessian(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface
) -> None:
    """``mixed`` and ``madng`` fit the same data to the same knobs and true-Hessian uncertainties."""
    results = {}
    # the first fit in a process has 1.5e-3 different uncertainties from every later one
    for name, backend in (("warmup", "madng"), ("madng", "madng"), ("mixed", "mixed")):
        (tmp_path / name).mkdir()
        ctrl, _ = _build(
            tmp_path / name,
            seq_psb,
            loaded_psb_interface,
            solver=tracking_lm_config(200),
            backend=backend,
        )
        results[name] = ctrl.run()
    madng, mixed = results["madng"], results["mixed"]
    for result in results.values():
        assert result.uncertainty is not None
        assert result.uncertainty.hessian == "true"
        assert result.uncertainty.note == ""
    scale = max(abs(v) for v in _truth_acd_knobs().values())
    knob_diff = max(abs(mixed.knobs[k] - madng.knobs[k]) for k in madng.knobs) / scale
    sigma_ratio = max(abs(mixed.uncertainties[k] / madng.uncertainties[k] - 1) for k in madng.knobs)
    # measured 2026-12-01: knob difference 5.2e-12, uncertainty ratio 4.2e-6 (madng repeat 4e-6)
    assert knob_diff < 1e-10
    assert sigma_ratio < 1e-5


def _closure_problem(ctrl: TrackingFitter) -> TrackingLMProblem:
    """The fitter's LM problem on a fresh session (stop it with ``problem.session.terminate()``)."""
    return TrackingLMProblem(
        ctrl.start_session(),
        list(ctrl.knob_names),
        0,
        1,
        ctrl.parameters,
        ctrl._priors(),
        None,
        ctrl.machine.initial_model_values,
        closure=True,
    )


@pytest.mark.parametrize("backend", ["madng", "mixed"])
def test_acd_multiturn_backward_loss_and_closure_minimal_at_truth(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface, backend: str
) -> None:
    """At the truth kick and starts both tracks fit the data and the two starts close."""
    ctrl, _ = _build(tmp_path, seq_psb, loaded_psb_interface, track_backward=True, backend=backend)
    truth = _truth_acd_knobs()
    shifted = _truth_acd_knobs(RAMP_TURNS + 1e-3 / DRIVE_TUNES[0])
    shifted = {**truth, **{k: v for k, v in shifted.items() if k.startswith("hackicker")}}
    problem = _closure_problem(ctrl)
    try:
        forward, backward = problem.session.training_losses(truth)
        backward_lag = problem.session.training_losses(shifted)[1]
        closures = []
        for knobs in (truth, shifted):
            params = problem.initial_params(knobs)
            problem.trial_loss(params)
            closures.append(problem.closure_losses[params.tobytes()])
    finally:
        problem.session.terminate()
    # measured 2026-12-08: forward 3.5e-8, backward 1.5e-7 (1856 points); any other
    # backward AC-turn convention gives > 1e5
    assert forward < 1e-7
    assert backward < 5e-7
    assert backward_lag > 1e6 * backward
    # measured 2026-12-08: closure 3.6e-8 at truth (data variances 1e-4 m, 3e-6 rad: residuals
    # ~2e-9 m, the xtrack/MAD-NG floor after 29 turns), 0.28 with the lag shift
    assert closures[0] < 1e-7
    assert closures[1] > 1e6 * closures[0]


def test_acd_multiturn_closure_weights_are_the_marker_variances_where_compared(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface
) -> None:
    """r1 is weighted by the variance at before(T+N), r2 by the variance at after(T)."""
    variances = {(ACD_BEFORE, FLATTOP_TURNS): 4e-8, (ACD_AFTER, 1): 9e-8}
    ctrl, _ = _build(
        tmp_path,
        seq_psb,
        loaded_psb_interface,
        track_backward=True,
        closure_variances=variances,
    )
    problem = _closure_problem(ctrl)
    problem.session.terminate()
    assert problem.closure_weights is not None
    np.testing.assert_array_equal(problem.closure_weights[:, :4], 1 / 4e-8)
    np.testing.assert_array_equal(problem.closure_weights[:, 4:], 1 / 9e-8)


@pytest.mark.parametrize("variance", [np.inf, np.nan, 0.0])
def test_acd_multiturn_closure_refuses_a_marker_without_finite_variance(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface, variance: float
) -> None:
    """An infinite, missing or zero variance at a closure marker stops the fit."""
    ctrl, _ = _build(
        tmp_path,
        seq_psb,
        loaded_psb_interface,
        track_backward=True,
        closure_variances={(ACD_BEFORE, FLATTOP_TURNS): variance},
    )
    session = ctrl.start_session()
    try:
        with pytest.raises(ValueError, match="finite positive"):
            TrackingLMProblem(
                session,
                list(ctrl.knob_names),
                0,
                1,
                ctrl.parameters,
                ctrl._priors(),
                None,
                ctrl.machine.initial_model_values,
                closure=True,
            )
    finally:
        session.terminate()


@pytest.mark.parametrize("backend", ["madng", "mixed"])
def test_acd_multiturn_backward_fit_recovers_starts_and_kick(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface, backend: str
) -> None:
    """Wrong forward and backward starts are refitted with the kick and the closure."""
    ctrl, truth_starts = _build(
        tmp_path,
        seq_psb,
        loaded_psb_interface,
        start_offset=START_OFFSET,
        track_backward=True,
        backend=backend,
    )
    fitted = ctrl.run().knobs
    rel_error = kick_error(fitted)
    rel_improvement = rel_error / kick_error(ctrl.machine.initial_knobs)
    start_error = np.abs(ctrl.fitted_starts - truth_starts)
    start_rel_error = np.max(start_error / np.abs(truth_starts))
    start_rel_improvement = np.max(start_error / np.abs(list(START_OFFSET.values())))
    # measured 2026-12-08: kick 7.8e-7 / 7.8e-6, starts (forward, backward) 1.7e-5 / 1.2e-5
    assert rel_error < 1e-6
    assert rel_improvement < 1e-5
    assert start_rel_error < 3e-5
    assert start_rel_improvement < 2e-5


#: Five windows of the 30 flattop turns.
WINDOW_TURNS = 5


@contextmanager
def _cpus(count: int):
    """Run on ``count`` CPUs: the worker limit, so windows share workers."""
    available = os.sched_getaffinity(0)
    os.sched_setaffinity(0, sorted(available)[:count])  # at most the available ones
    try:
        yield
    finally:
        os.sched_setaffinity(0, available)


@pytest.mark.parametrize("backend", ["madng", "mixed"])
def test_acd_multiturn_windows_sharing_a_worker_match_one_worker_each(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface, backend: str
) -> None:
    """Loss, gradient and Hessian do not depend on how the windows are spread over workers."""
    knobs = {name: 0.9 * value for name, value in _truth_acd_knobs().items()}
    points, workers = [], []
    track = _generate(loaded_psb_interface, tmp_path / "acd_multiturn.parquet")
    available = len(os.sched_getaffinity(0))
    for cpus in (available, 2):
        with _cpus(cpus):
            ctrl, _ = _build(
                tmp_path,
                seq_psb,
                loaded_psb_interface,
                track_backward=True,
                backend=backend,
                turns_per_track=WINDOW_TURNS,
                track=track,
            )
            problem = _closure_problem(ctrl)
            try:
                params = problem.initial_params(knobs)
                point = problem.evaluate(params, 0)
                trial = problem.trial_loss(params)
                windows = problem.session.particle_windows
                workers.append(len(problem.session.training))
            finally:
                problem.session.terminate()
        # particles in (file, window, direction) order
        order = np.array(sorted(range(len(windows)), key=windows.__getitem__))
        k = len(knobs)
        index = np.r_[np.arange(k), (k + 4 * order[:, None] + np.arange(4)).ravel()]
        points.append((point.loss, trial, point.grad[index], point.hessian[np.ix_(index, index)]))
    assert workers == [min(available, 10), 2]
    (loss, trial, grad, hessian), (loss2, trial2, grad2, hessian2) = points
    assert loss2 == pytest.approx(loss, rel=1e-12)
    assert trial2 == pytest.approx(trial, rel=1e-12)
    np.testing.assert_allclose(grad2, grad, rtol=0, atol=1e-12 * np.abs(grad).max())
    np.testing.assert_allclose(hessian2, hessian, rtol=0, atol=1e-12 * np.abs(hessian).max())


def test_acd_multiturn_windows_sharing_a_worker_match_true_hessian_uncertainties(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface
) -> None:
    """The second-order pass sets each window's kicker phase too."""
    available = len(os.sched_getaffinity(0))
    results, workers = [], []
    # the first fit in a process has 1.5e-3 different uncertainties from every later one
    track = _generate(loaded_psb_interface, tmp_path / "acd_multiturn.parquet")
    for cpus in (64, 64, 2):
        with _cpus(cpus):
            ctrl, _ = _build(
                tmp_path,
                seq_psb,
                loaded_psb_interface,
                solver=tracking_lm_config(200),
                turns_per_track=WINDOW_TURNS,
                track=track,
            )
            workers.append(len(ctrl.data_manager.turn_batches))
            results.append(ctrl.run())
    assert workers == [min(available, 5), min(available, 5), 2]
    _, each, shared = results
    for result in (each, shared):
        assert result.uncertainty is not None
        assert result.uncertainty.hessian == "true"
        assert kick_error(result.knobs) < 1e-6
    sigma_ratio = max(abs(shared.uncertainties[k] / each.uncertainties[k] - 1) for k in each.knobs)
    assert sigma_ratio < 1e-5


def test_lm_fit_reports_every_accepted_iteration_to_the_loss_callback(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface
) -> None:
    ctrl, _ = _build(tmp_path, seq_psb, loaded_psb_interface, solver=tracking_lm_config(200))
    losses = []
    ctrl.options = replace(
        ctrl.options, loss_callback=lambda _iteration, loss, *_: losses.append(loss)
    )
    result = ctrl.run()

    assert len(losses) == result.diagnostics.accepted_evaluations > 1
    assert losses == sorted(losses, reverse=True)
    n_points = ctrl.session.n_training_points
    assert losses[-1] == pytest.approx(result.diagnostics.best_loss / n_points, rel=1e-12)
