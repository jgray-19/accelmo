"""``JointFitter``: linking rules, and joint fits of closed-orbit and tracking members.

One member must reproduce its own fitter (priors and closure included); members that share a
BPM readout across working points must recover it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from accelmo.fitting.lm_loop import LMProblem
from accelmo.fitting.objective import FitObjective
from accelmo.fitting.priors import mean_prior
from accelmo.joint import JointFitter, JointMember
from accelmo.joint.fitter import _JointProblem
from accelmo.poco import ClosedOrbitMeasurement, ClosedOrbitSeries, LevenbergMarquardtConfig
from accelmo.tracking.fitter import tracking_lm_config

from .test_closed_orbit_calibrated import _fitter, _series, seq_kv  # noqa: F401
from .test_closed_orbit_machine_state import STATES, _orbit, _quad_globals, _truth

if TYPE_CHECKING:
    from pathlib import Path

    from accelmo.backend.madng.interface import MadInterface

pytestmark = [pytest.mark.serial, pytest.mark.slow]

CORRECTORS = ("kbr3dhz2l4", "kbr3dhz8l1", "kbr3dvt2l4")
KICKS = ((1e-3, -8e-4, 6e-4), (-6e-4, 1e-3, -9e-4))
GAIN_ERRORS = {plane: np.random.default_rng(3).uniform(-0.03, 0.03, 16) for plane in ("x", "y")}


def test_linking_rules_and_priors() -> None:
    names = ["quad", "bpmgain.y.A", "kick"]

    def objective(width: float) -> FitObjective:
        return FitObjective(
            LMProblem(),
            names,
            np.zeros(3),
            np.array([width, width, 0.0]),
            [mean_prior("BPM y gain mean", np.array([1]), 3, 1e-5)],
            frozenset({"kick"}),
        )

    problem = _JointProblem(
        {"a": objective(0.5), "b": objective(0.25), "c": objective(0.1)},
        {"a": "wp1", "b": "wp1", "c": "wp2"},
        link=("bpmgain.*",),
    )

    assert problem.names == ["wp1:quad", "bpmgain.y.A", "a:kick", "b:kick", "wp2:quad", "c:kick"]
    # The linked gain's mean constraint and width apply once, with the first member's width.
    _, _, hessian = problem.priors.terms(np.zeros(6))
    np.testing.assert_allclose(
        np.diag(hessian), [2 / 0.5**2, 2 / 0.5**2 + 2 / 1e-5**2, 0, 0, 2 / 0.1**2, 0]
    )
    with pytest.raises(ValueError, match="matching no linkable"):
        _JointProblem({"a": objective(0.5)}, {"a": "wp1"}, link=("kick",))


def _orbit_fitter(seq: Path, labels: list[str], **kwargs):
    """Absolute orbits of a perfect machine read with ``GAIN_ERRORS``."""
    truth = dict.fromkeys(_truth(seq), 0.0)
    series = []
    for label in labels:
        for kick in KICKS:
            state = {
                **_quad_globals(seq, STATES[label]),
                **dict(zip(CORRECTORS, kick, strict=True)),
            }
            orbit = _orbit(seq, truth, state)
            orbit["X"] *= 1.0 + GAIN_ERRORS["x"]
            orbit["Y"] *= 1.0 + GAIN_ERRORS["y"]
            orbit[["ERRX", "ERRY"]] = 1e-6
            series.append(
                ClosedOrbitSeries(
                    (ClosedOrbitMeasurement(orbit),),
                    machine_state=state,
                    absolute_planes=("x", "y"),
                    label=f"{label}{kick[0]:+g}",
                )
            )
    return _fitter(
        seq,
        series,
        fit_corrector_gains=False,
        sigma_bpm=0.1,
        knob_sigmas={"dx": 1e-9, "dy": 1e-9},
        kick_prefix="kbr3",
        **kwargs,
    )


def test_one_closed_orbit_member_keeps_the_zero_mean_gain(seq_kv: Path) -> None:  # noqa: F811
    """Both vertical correctors kick 10% high: only the zero-mean y gain fixes their common scale."""
    truth = _truth(seq_kv, seed=8)
    labels = ("nominal", "both", "opposite", "focusing-up", "defocusing-down")
    series = [
        _series(seq_kv, truth, label, corrector, gain=0.1)
        for label in labels
        for corrector in ("k_dvt2l4", "k_dvt8l1")
    ]
    fitter = _fitter(
        seq_kv, series, sigma_corrector=0.5, sigma_bpm=0.5, zero_mean_gain_planes=("y",)
    )
    try:
        alone = fitter.run()
        result = JointFitter(
            {"poco": JointMember(fitter, "wp")}, LevenbergMarquardtConfig(max_iterations=40)
        ).run()
    finally:
        fitter.close()

    joint = result.values("poco")
    gains = list(alone.extra)
    np.testing.assert_allclose(
        [joint[n] for n in gains], [alone.extra[n] for n in gains], rtol=0, atol=1e-5
    )
    bpm_y = [joint[n] for n in gains if n.startswith("bpmgain.y.")]
    assert np.mean(bpm_y) == pytest.approx(0.0, abs=1e-6)
    assert joint["corrgain.DVT2L4"] == pytest.approx(0.1, abs=0.02)


def test_bpm_gains_linked_across_working_points(seq_psb: Path) -> None:
    labels = list(STATES)
    first = _orbit_fitter(seq_psb, labels[:2])
    second = _orbit_fitter(seq_psb, labels[2:4])
    try:
        result = JointFitter(
            {"a": JointMember(first, "wp1"), "b": JointMember(second, "wp2")},
            LevenbergMarquardtConfig(max_iterations=40),
            link=("bpmgain.*",),
        ).run()
    finally:
        first.close()
        second.close()

    bpms = first.calibration_spec.readout.bpms
    for plane in ("x", "y"):
        names = [f"bpmgain.{plane}.{bpm}" for bpm in bpms]
        assert [result.members["a"][n] for n in names] == names
        assert [result.members["b"][n] for n in names] == names
        fitted = np.array([result.params[n] for n in names])
        assert fitted == pytest.approx(GAIN_ERRORS[plane], abs=2e-3)
    magnet = first.machine.knob_names[0]
    assert result.members["a"][magnet] == f"wp1:{magnet}"
    assert result.members["b"][magnet] == f"wp2:{magnet}"
    np.testing.assert_allclose(
        sum(result.normals.values()).to_numpy(),
        np.linalg.inv(result.covariance.to_numpy()),
        rtol=1e-3,
        atol=1e-3 * np.abs(sum(result.normals.values()).to_numpy()).max(),
    )


def test_closed_orbit_and_multiturn_members_together(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface
) -> None:
    """A multi-turn member with the start closure reproduces its own fit next to a closed-orbit one."""
    pytest.importorskip("xtrack_tools")
    from tests.training.controller.test_controller_acd_multiturn import (
        START_OFFSET,
        _build,
        kick_error,
    )

    tracking, truth_starts = _build(
        tmp_path, seq_psb, loaded_psb_interface, track_backward=True, start_offset=START_OFFSET
    )
    alone = tracking.run()
    alone_starts = tracking.fitted_starts
    orbit = _orbit_fitter(seq_psb, list(STATES)[:3])
    try:
        result = JointFitter(
            {"mt": JointMember(tracking, "wp1"), "poco": JointMember(orbit, "wp2")},
            tracking_lm_config(200),
        ).run()
    finally:
        orbit.close()

    joint = result.values("mt")
    starts = np.array([joint[f"start_param{i}"] for i in range(alone_starts.size)])
    np.testing.assert_allclose(starts.reshape(-1, 4), alone_starts, rtol=0, atol=1e-9)
    np.testing.assert_allclose(starts.reshape(-1, 4), truth_starts, rtol=0, atol=1e-8)
    assert kick_error(joint) < max(2 * kick_error(alone.knobs), 1e-6)
    gains = result.values("poco")
    for bpm, error in zip(orbit.calibration_spec.readout.bpms, GAIN_ERRORS["x"], strict=True):
        assert gains[f"bpmgain.x.{bpm}"] == pytest.approx(error, abs=2e-3)


def test_members_with_different_bpms_hold_the_mean_gain_once() -> None:
    """Two mean constraints on overlapping BPM sets would pin the extra BPM's gain to 0."""

    def objective(names: list[str]) -> FitObjective:
        n = len(names)
        return FitObjective(
            LMProblem(),
            names,
            np.zeros(n),
            np.zeros(n),
            [mean_prior("BPM y gain mean", np.arange(n), n, 1e-5)],
        )

    gains = ["bpmgain.y.A", "bpmgain.y.B", "bpmgain.y.C"]
    problem = _JointProblem(
        {"all": objective(gains), "bad_c": objective(gains[:2])},
        {"all": "wp", "bad_c": "wp"},
        link=(),
    )

    assert problem.priors.loss(np.array([0.01, 0.01, -0.02])) == pytest.approx(0.0, abs=1e-12)
