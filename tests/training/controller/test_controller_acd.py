"""ACD-focused integration tests for controller logic."""

from __future__ import annotations

import time
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from accelmo.config import OptimiserConfig, TrackingDataConfig, TrackingParameters, WorkerRuntime
from accelmo.machine.accelerators import PSB
from accelmo.machine.machine_state import merge_machine_states
from accelmo.runlog import find_stages
from accelmo.tracking.config.models import MeasurementConfig, MeasurementDetails
from accelmo.tracking.fitter import TrackingFitter, tracking_lm_config
from accelmo.tracking.plans import ACDTrackingPlan
from tests.support.acd import _generate_acd_track, logger
from tests.support.evaluation import evaluate_controller_worker_loss, relative_truth_errors
from tests.support.fitters import make_fitter
from tests.support.settings import LM_TEST_ITERATIONS, QUAD_RUNTIME, QUAD_TRACKING_DATA, UNIT_LOSS

if TYPE_CHECKING:
    from pathlib import Path

    from accelmo.backend.madng.session import MadInterface


pytestmark = pytest.mark.serial


def _build_acd_controller(
    *,
    tmp_path: Path,
    seq_psb: Path,
    loaded_psb_interface: MadInterface,
    flattop_turns: int = 10,
) -> tuple[TrackingFitter, dict[str, float]]:
    magnet_range = "$start/$end"
    off_magnet_path = tmp_path / "track_acd_off_magnet.parquet"

    corrector_file, magnet_strengths, tune_knobs = _generate_acd_track(
        loaded_psb_interface,
        flattop_turns,
        off_magnet_path,
        dpp_value=0.0,
        bpm_pattern=r"(?i)br3\.bpm.*",
    )

    optimiser_config = tracking_lm_config(LM_TEST_ITERATIONS)

    accelerator = PSB(
        ring=3,
        kinetic_energy=loaded_psb_interface.accelerator.kinetic_energy,
        sequence_file=seq_psb,
        errors={"quad": {"k1"}},
        dipole_fshift=False,
    )
    ctrl = make_fitter(
        ACDTrackingPlan(accelerator.ac_dipole_name),
        accelerator,
        off_magnet_path,
        log=tmp_path / "engine_logfile_acd.log",
        solver=optimiser_config,
        machine_state=merge_machine_states(corrector_file, tune_knobs),
        runtime=QUAD_RUNTIME,
        tracking_data=QUAD_TRACKING_DATA,
        magnet_range=magnet_range,
        true_strengths=magnet_strengths.copy(),
    )
    return ctrl, magnet_strengths.copy()


def test_controller_quad_opt_with_acd(
    tmp_path: Path,
    seq_psb: Path,
    loaded_psb_interface: MadInterface,
    controller_test_mode: str,
) -> None:
    loss_regression = controller_test_mode == "loss_regression"
    ctrl, magnet_strengths = _build_acd_controller(
        tmp_path=tmp_path,
        seq_psb=seq_psb,
        loaded_psb_interface=loaded_psb_interface,
        flattop_turns=4 if loss_regression else 10,
    )
    logger.info(
        "Starting ACD controller with logfile at %s",
        tmp_path / "engine_logfile_acd.log",
    )

    initial_loss = evaluate_controller_worker_loss(ctrl, ctrl.machine.initial_knobs)

    if loss_regression:
        true_loss = evaluate_controller_worker_loss(ctrl, magnet_strengths)
        assert true_loss < 5e-15 * UNIT_LOSS, (
            "True-strength ACD loss should be near the xsuite/MAD-NG integrator floor (~5e-15), "
            f"got {true_loss:.3e} (initial={initial_loss:.3e})"
        )
        assert true_loss < initial_loss * 1e-3, (
            "ACD loss should strongly prefer the true quadrupole strengths "
            f"(initial={initial_loss:.3e}, true={true_loss:.3e})"
        )
        return

    estimate = ctrl.run().knobs
    rel_error, rel_improvement = relative_truth_errors(
        estimate, magnet_strengths, ctrl.machine.initial_knobs
    )
    # measured 2026-11-12: rel error = rel improvement = 2.5e-6 (knobs start at 0)
    assert rel_error < 1e-5
    assert rel_improvement < 1e-5


GAINS = {"BR3.BPM1L3": 0.03, "BR3.BPM4L3": -0.02}


def test_lm_gain_prior_does_not_depend_on_particles_per_worker(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface
) -> None:
    """Same noise-free ACD data and gain prior on 2 workers (40 training turns each) or 8 workers
    (10 each, an even split): the chi-square is the same, so the fitted gains must be too."""
    data = tmp_path / "track_acd_gains.parquet"
    corrector_file, strengths, tune_knobs = _generate_acd_track(
        loaded_psb_interface, 42, data, dpp_value=0.0, bpm_pattern=r"(?i)br3\.bpm.*"
    )
    frame = pd.read_parquet(data)
    for bpm, gain in GAINS.items():  # the BPMs report (1 + g) x position
        frame.loc[frame["name"] == bpm, ["x", "y"]] *= 1.0 + gain
    frame.to_parquet(data, index=False)

    def fitted_gains(num_workers: int) -> dict[str, float]:
        accelerator = PSB(
            ring=3,
            kinetic_energy=loaded_psb_interface.accelerator.kinetic_energy,
            sequence_file=seq_psb,
            errors={"quad": {"k1"}},
        )
        ctrl = make_fitter(
            ACDTrackingPlan(accelerator.ac_dipole_name),
            accelerator,
            data,
            log=tmp_path / "mad.log",
            solver=tracking_lm_config(LM_TEST_ITERATIONS),
            machine_state=merge_machine_states(corrector_file, tune_knobs),
            runtime=WorkerRuntime(num_workers=num_workers),
            tracking_data=TrackingDataConfig(num_batches=1, validation_fraction=0.0),
            parameters=TrackingParameters(bpm_gain_sigma=0.01),
            initial_knob_strengths=strengths,
        )
        return ctrl.run().extra

    few, many = fitted_gains(2), fitted_gains(8)
    for plane in ("x", "y"):
        for bpm, gain in GAINS.items():
            name = f"bpmgain.{plane}.{bpm}"
            print(
                f"{name}: truth {gain:+.4e} 2 workers {few[name]:+.6e} 8 workers {many[name]:+.6e}"
            )
            assert few[name] == pytest.approx(many[name], rel=1e-6)


#: Turns of one beat of the driven (0.16, 0.24) with the natural (0.17, 0.23) tunes.
BEAT_TURNS = 100


def test_lm_logs_held_out_validation_loss_on_the_training_scale(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface
) -> None:
    """Noise-free ACD data with BPM gains fitted from zero, two acquisitions of one machine (two
    halves of a track, one beat each): the first is held out, and at every accepted iteration its chi-square per point is logged next to
    the training one. Both start at the same large value, fall by >1e3 and the fitted state is no
    worse on the held-out file."""
    data = tmp_path / "track_acd_both.parquet"
    corrector_file, strengths, tune_knobs = _generate_acd_track(
        loaded_psb_interface, 2 * BEAT_TURNS, data, dpp_value=0.0, bpm_pattern=r"(?i)br3\.bpm.*"
    )
    frame = pd.read_parquet(data)
    for bpm, gain in GAINS.items():
        frame.loc[frame["name"] == bpm, ["x", "y"]] *= 1.0 + gain
    files = [tmp_path / "track_acd_held_out.parquet", tmp_path / "track_acd_trained.parquet"]
    frame[frame["turn"] <= BEAT_TURNS].to_parquet(files[0], index=False)
    later = frame[frame["turn"] > BEAT_TURNS]
    later.assign(turn=later["turn"] - BEAT_TURNS).to_parquet(files[1], index=False)
    state = merge_machine_states(corrector_file, tune_knobs)
    accelerator = PSB(
        ring=3,
        kinetic_energy=loaded_psb_interface.accelerator.kinetic_energy,
        sequence_file=seq_psb,
        errors={"quad": {"k1"}},
    )
    ctrl = make_fitter(
        ACDTrackingPlan(accelerator.ac_dipole_name),
        accelerator,
        MeasurementConfig({data: MeasurementDetails(machine_state=state) for data in files}),
        log=tmp_path / "mad.log",
        solver=tracking_lm_config(LM_TEST_ITERATIONS),
        tracking_data=TrackingDataConfig(num_batches=1, validation_fraction=0.5),
        run_log_root=tmp_path / "runs",
        parameters=TrackingParameters(bpm_gain_sigma=1.0),
        initial_knob_strengths=strengths,
    )
    reported = []
    ctrl.options = replace(
        ctrl.options,
        loss_callback=lambda _iteration, loss, validation, *_: reported.append((loss, validation)),
    )
    ctrl.run()
    (stage,) = find_stages(tmp_path / "runs")
    history = stage.history()
    assert history["validation_loss"].notna().all()
    # The callback gets both losses per point, so they compare directly.
    loss, validation = reported[0]
    assert validation == pytest.approx(loss, rel=0.01)
    first, last = history.iloc[0], history.iloc[-1]
    print(history[["loss", "train_data_loss", "validation_loss"]])
    for row in (first, last):
        assert row["validation_loss"] == pytest.approx(row["train_data_loss"], rel=0.01)
    assert last["validation_loss"] < 1e-3 * first["validation_loss"]
    assert last["train_data_loss"] < 1e-3 * first["train_data_loss"]

    time.sleep(1.1)  # run log directories are named to the second
    ctrl.run()
    runs = sorted((tmp_path / "runs").iterdir())
    assert len(runs) == 2
    assert all(list((run / "workers").glob("python*.log")) for run in runs)


COMMON_Y_GAIN = 0.05


@pytest.mark.parametrize("solver", ["lm", "adam"])
def test_zero_mean_y_gain_holds_the_fitted_y_gain_mean_at_zero(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface, solver: str
) -> None:
    """Every BPM reads y 5% high: the free fit has a y gain mean of order 1e-2 (the common scale is
    partly degenerate with the ACD starts), the zero-mean fit holds it at 0. With the magnets held
    (Adam at a tiny rate) the x gains do not move."""
    data = tmp_path / "track_acd_common_gain.parquet"
    corrector_file, strengths, tune_knobs = _generate_acd_track(
        loaded_psb_interface, 42, data, dpp_value=0.0, bpm_pattern=r"(?i)br3\.bpm.*"
    )
    frame = pd.read_parquet(data)
    frame["y"] *= 1.0 + COMMON_Y_GAIN
    for bpm, gain in GAINS.items():
        frame.loc[frame["name"] == bpm, ["x", "y"]] *= 1.0 + gain
    frame.to_parquet(data, index=False)
    config = (
        tracking_lm_config(LM_TEST_ITERATIONS)
        if solver == "lm"
        else OptimiserConfig(
            max_epochs=2, warmup_epochs=0, warmup_lr_start=1e-12, max_lr=1e-12, min_lr=1e-12
        )
    )

    def fitted_gains(planes: tuple[str, ...]) -> dict[str, np.ndarray]:
        accelerator = PSB(
            ring=3,
            kinetic_energy=loaded_psb_interface.accelerator.kinetic_energy,
            sequence_file=seq_psb,
            errors={"quad": {"k1"}},
        )
        ctrl = make_fitter(
            ACDTrackingPlan(accelerator.ac_dipole_name),
            accelerator,
            data,
            log=tmp_path / "mad.log",
            solver=config,
            machine_state=merge_machine_states(corrector_file, tune_knobs),
            tracking_data=TrackingDataConfig(num_batches=1, validation_fraction=0.0),
            parameters=TrackingParameters(bpm_gain_sigma=0.1, zero_mean_gain_planes=planes),
            initial_knob_strengths=strengths,
        )
        extra = ctrl.run().extra
        return {
            plane: np.array(
                [v for k, v in sorted(extra.items()) if k.startswith(f"bpmgain.{plane}.")]
            )
            for plane in ("x", "y")
        }

    free, held = fitted_gains(()), fitted_gains(("y",))
    x_shift = np.abs(held["x"] - free["x"]).max()
    print(
        f"{solver}: y gain mean free {free['y'].mean():+.6e} held {held['y'].mean():+.3e}; "
        f"max |x - x_free| {x_shift:.3e}"
    )
    # measured 2026-12-04: free 2.2e-2 / 2.4e-2, held 1.5e-7 / 5.7e-7 (lm / adam)
    assert abs(free["y"].mean()) > 1e-2
    assert abs(held["y"].mean()) < 1e-4 * abs(free["y"].mean())
    if solver == "adam":
        assert x_shift < 1e-12


def test_lm_knob_prior_shifts_a_knob_by_the_gaussian_posterior_mean(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface
) -> None:
    """Gaussian posterior: a zero-centred prior of width s on a knob fitted at v0 with data width
    h = sqrt((A^-1)_kk) (A = J^T W J in chi-square units) shifts it by v0 h^2 / (s^2 + h^2).
    s = 30 h keeps the shift (0.4 h) linear. Checks the prior is in the data's chi-square units,
    on 2 and 8 workers."""
    data = tmp_path / "track_acd_prior.parquet"
    corrector_file, strengths, tune_knobs = _generate_acd_track(
        loaded_psb_interface, 42, data, dpp_value=0.0, bpm_pattern=r"(?i)br3\.bpm.*"
    )

    def fitter(num_workers: int, prior: dict[str, float] | None) -> TrackingFitter:
        accelerator = PSB(
            ring=3,
            kinetic_energy=loaded_psb_interface.accelerator.kinetic_energy,
            sequence_file=seq_psb,
            errors={"quad": {"k1"}},
        )
        return make_fitter(
            ACDTrackingPlan(accelerator.ac_dipole_name),
            accelerator,
            data,
            log=tmp_path / "mad.log",
            solver=tracking_lm_config(LM_TEST_ITERATIONS),
            machine_state=merge_machine_states(corrector_file, tune_knobs),
            runtime=WorkerRuntime(num_workers=num_workers),
            tracking_data=TrackingDataConfig(num_batches=1, validation_fraction=0.0),
            parameters=TrackingParameters(knob_sigmas=prior),
            initial_knob_strengths=strengths,
        )

    knobs = fitter(2, None).run().knobs
    normal, names = fitter(2, None).build_initial_normal_matrix(knobs)  # A at the fit
    widths = np.sqrt(np.diag(np.linalg.inv(normal)))
    k = max(range(len(names)), key=lambda i: abs(knobs[names[i]]) / widths[i])
    name, v0, h = names[k], knobs[names[k]], float(widths[k])
    sigma = 30.0 * h
    expected = v0 * h**2 / (sigma**2 + h**2)
    for workers in (2, 8):
        shift = v0 - fitter(workers, {name: sigma}).run().knobs[name]
        print(
            f"{name}: v0 {v0:+.6e} h {h:.3e}, {workers} workers shift {shift:+.6e} expected {expected:+.6e}"
        )
        assert shift == pytest.approx(expected, rel=1e-3)


def test_adam_and_lm_give_the_same_gain_uncertainties(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface
) -> None:
    """Same noise-free data, gain prior and start at the true magnets: the Adam fit (magnets held by
    a tiny learning rate, gains at their least-squares values) and the LM fit report the same gain
    uncertainties, the prior included in both."""
    data = tmp_path / "track_acd_adam_gains.parquet"
    corrector_file, strengths, tune_knobs = _generate_acd_track(
        loaded_psb_interface, 42, data, dpp_value=0.0, bpm_pattern=r"(?i)br3\.bpm.*"
    )
    frame = pd.read_parquet(data)
    for bpm, gain in GAINS.items():
        frame.loc[frame["name"] == bpm, ["x", "y"]] *= 1.0 + gain
    frame.to_parquet(data, index=False)
    adam = OptimiserConfig(
        max_epochs=2, warmup_epochs=0, warmup_lr_start=1e-12, max_lr=1e-12, min_lr=1e-12
    )

    def gain_widths(solver) -> dict[str, float]:
        accelerator = PSB(
            ring=3,
            kinetic_energy=loaded_psb_interface.accelerator.kinetic_energy,
            sequence_file=seq_psb,
            errors={"quad": {"k1"}},
        )
        ctrl = make_fitter(
            ACDTrackingPlan(accelerator.ac_dipole_name),
            accelerator,
            data,
            log=tmp_path / "mad.log",
            solver=solver,
            machine_state=merge_machine_states(corrector_file, tune_knobs),
            tracking_data=TrackingDataConfig(num_batches=1, validation_fraction=0.0),
            parameters=TrackingParameters(bpm_gain_sigma=0.0001),
            initial_knob_strengths=strengths,
        )
        widths = ctrl.run().extra_uncertainties
        return {k: v for k, v in widths.items() if k.startswith("bpmgain.")}

    from_adam, from_lm = gain_widths(adam), gain_widths(tracking_lm_config(LM_TEST_ITERATIONS))
    ratio = np.array([from_adam[k] / from_lm[k] for k in from_lm])
    print(f"Adam / LM gain uncertainty: {ratio.min():.9f}..{ratio.max():.9f}")
    assert set(from_adam) == set(from_lm)
    # measured 2026-12-04: within 7e-6 (the LM also refits the magnets; Adam holds them)
    np.testing.assert_allclose(ratio, 1.0, rtol=2e-5)
