"""Starts solved from the near BPMs (start_bpms) on xtrack truth with known gains."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest

from accelmo.tracking.ic_iteration import Step
from tests.support.multiturn import DRIVE_TUNES, GAINS, IC_ERRORS, _setup, _truth_acd_knobs
from tests.support.settings import UNIT_LOSS

if TYPE_CHECKING:
    from pathlib import Path

    from accelmo.backend.madng.session import MadInterface

pytest.importorskip("xtrack_tools")
pytestmark = pytest.mark.serial

GAIN_TOLERANCE = 1e-6
ROLLS = {"BR3.BPM1L3": 0.01, "BR3.BPM4L3": -0.015, "BR3.BPM7L3": 0.02}
ROLL_TOLERANCE = 2e-7  # measured 2026-11-30: roll errors <= 7e-8
#: BPMs that set the start.
START_BPMS = 8
LOSS_FLOOR = 1e-17  # x UNIT_LOSS; measured 2026-11-23: gain errors <= 2e-7


def _solving_starts(fitter):
    return replace(fitter.parameters, start_bpms=START_BPMS, start_drive_tunes=(DRIVE_TUNES,))


def test_solved_starts_recover_gains(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface
) -> None:
    """Noise-free data, knobs at truth, offset measured start: the gains come back only if the
    start is solved from the near BPMs and follows them."""
    make_fitter, strengths, _ = _setup(
        tmp_path,
        seq_psb,
        loaded_psb_interface,
        gains=GAINS,
        gain_sigma=10.0,
        optimise_momenta=True,  # positions alone stall at 5e-6 gain error
    )
    knobs = {**strengths, **_truth_acd_knobs()}
    fitter = make_fitter(Step(IC_ERRORS, fit_start_coords=False, knobs=knobs, starts=None))
    fitter.parameters = _solving_starts(fitter)
    result = fitter.run()

    for plane in ("x", "y"):
        for bpm, gain in GAINS.items():
            fitted = result.extra[f"bpmgain.{plane}.{bpm}"]
            print(f"{plane} {bpm}: fitted {fitted:.6e} truth {gain:.6e}")
            assert fitted == pytest.approx(gain, abs=GAIN_TOLERANCE)
    assert fitter.diagnostics.best_loss / fitter.session.n_training_points < LOSS_FLOOR * UNIT_LOSS


def test_follow_gains_recovers_gains_and_rolls(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface
) -> None:
    """As above with rolls in the readings and fitted: the solved start follows both."""
    make_fitter, strengths, _ = _setup(
        tmp_path,
        seq_psb,
        loaded_psb_interface,
        gains=GAINS,
        gain_sigma=10.0,
        rolls=ROLLS,
        roll_sigma=10.0,
        optimise_momenta=True,
    )
    knobs = {**strengths, **_truth_acd_knobs()}
    fitter = make_fitter(Step(IC_ERRORS, fit_start_coords=False, knobs=knobs, starts=None))
    fitter.parameters = _solving_starts(fitter)
    true = np.array(
        [
            ROLLS.get(name.split(".", 1)[1], 0.0)
            if name.startswith("bpmroll.")
            else GAINS.get(name.split(".", 2)[2], 0.0)
            for name in fitter.readout_names
        ]
    )
    result = fitter.run()

    for name, value in zip(fitter.readout_names, true, strict=True):
        tolerance = ROLL_TOLERANCE if name.startswith("bpmroll.") else GAIN_TOLERANCE
        print(f"{name}: fitted {result.extra[name]:.6e} truth {value:.6e}")
        assert result.extra[name] == pytest.approx(value, abs=tolerance)
    assert fitter.diagnostics.best_loss / fitter.session.n_training_points < LOSS_FLOOR * UNIT_LOSS


def test_recomputed_uncertainties_use_the_solved_starts(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface
) -> None:
    """At the fitted parameters the recomputation reproduces the run's uncertainties."""
    make_fitter, strengths, _ = _setup(
        tmp_path,
        seq_psb,
        loaded_psb_interface,
        gains=GAINS,
        gain_sigma=10.0,
        optimise_momenta=True,
    )
    knobs = {**strengths, **_truth_acd_knobs()}
    fitter = make_fitter(Step(IC_ERRORS, fit_start_coords=False, knobs=knobs, starts=None))
    fitter.parameters = _solving_starts(fitter)
    result = fitter.run()

    hessian = fitter.parameters.uncertainty_hessian
    sigmas = fitter.recompute_uncertainties({**result.knobs, **result.extra}, (hessian,))

    expected = {**result.uncertainties, **result.extra_uncertainties}
    assert expected
    assert sigmas[hessian] == pytest.approx(expected, rel=1e-9)
