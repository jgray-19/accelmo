"""Tracking and joint fits score themselves when given measured optics."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from accelmo.analysis.optics_comparison import FittedModel
from accelmo.joint import JointFitter, JointMember
from accelmo.machine.accelerators import PSB
from accelmo.optimisers.levenberg_marquardt import LevenbergMarquardtConfig
from tests.support.calibrated_orbit import orbit_fitter
from tests.support.closed_orbit import STATES
from tests.support.closed_twiss import _knob_names
from tests.support.measured_optics import write_optics
from tests.support.sextupole import sextupole_fitter

if TYPE_CHECKING:
    from pathlib import Path

    from accelmo.backend.madng import MadInterface

pytestmark = [pytest.mark.slow, pytest.mark.serial]

QUAD_ERROR = 5e-4


def _measured_optics(directory: Path, seq_psb: Path) -> Path:
    """Optics of a machine with one quadrupole error, in omc3's layout."""
    kwargs = {"errors": {"quad": {"k1"}}}
    name = _knob_names(seq_psb, kwargs)[0]
    directory.mkdir()
    accelerator = PSB(ring=3, sequence_file=seq_psb, **kwargs)
    truth = FittedModel("truth", directory, {}, pd.Series({name: QUAD_ERROR}))
    write_optics(directory, accelerator, truth)
    return directory


def _assert_scored(folder: Path) -> None:
    scores = pd.read_csv(folder / "scores.csv")
    assert set(scores.model) == {"Base model", "Fit"}
    assert set(scores.quantity) == {"phase", "beta", "tune"}
    values = scores[["rms", "rms_sigma", "rms_percent", "rms_percent_sigma"]].to_numpy()
    assert np.isfinite(values).all() and (values >= 0).all()


def test_tracking_fit_scores_itself(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface
) -> None:
    fitter = sextupole_fitter(tmp_path, seq_psb, loaded_psb_interface, num_batches=1)
    fitter.machine.output_config.measured_optics = _measured_optics(tmp_path / "optics", seq_psb)
    fitter.machine.output_config.score_dir = tmp_path / "scores"

    fitter.run()

    (folder,) = (tmp_path / "scores").iterdir()
    _assert_scored(folder)


def test_joint_fit_scores_every_member(tmp_path: Path, seq_psb: Path) -> None:
    labels = list(STATES)
    optics = _measured_optics(tmp_path / "optics", seq_psb)
    fitters = {"a": orbit_fitter(seq_psb, labels[:2]), "b": orbit_fitter(seq_psb, labels[2:4])}
    for fitter in fitters.values():
        fitter.machine.output_config.measured_optics = optics
        fitter.machine.output_config.score_dir = tmp_path / "scores"
    try:
        JointFitter(
            {label: JointMember(fitter, label) for label, fitter in fitters.items()},
            LevenbergMarquardtConfig(max_iterations=40),
        ).run()
    finally:
        for fitter in fitters.values():
            fitter.close()

    folders = sorted((tmp_path / "scores").iterdir(), key=lambda path: path.name[-1])
    assert [folder.name[-1] for folder in folders] == ["a", "b"]
    for folder in folders:
        _assert_scored(folder)


def test_a_failed_score_keeps_the_fit_result(
    tmp_path: Path, seq_psb: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A measured optics folder without optics files costs the score, not the fit."""
    fitter = orbit_fitter(seq_psb, list(STATES)[:2])
    try:
        expected = fitter.run().knobs
        fitter.machine.output_config.measured_optics = tmp_path
        fitter.machine.output_config.score_dir = tmp_path / "scores"
        result = fitter.run()
    finally:
        fitter.close()
    assert result.knobs == pytest.approx(expected, rel=1e-9, abs=1e-15)
    assert result.covariance is not None
    assert "NOT SCORED" in caplog.text
    assert "FileNotFoundError" in caplog.text
