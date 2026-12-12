"""Starts that follow the BPM gains (starts_follow_gains) on xtrack truth with known gains."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest

from accelmo.tracking.ic_iteration import Step
from accelmo.tracking.lm_problem import StartGainMap
from tests.training.controller.test_controller_acd_multiturn import _truth_acd_knobs
from tests.training.controller.test_ic_iteration import GAINS, IC_ERRORS, _setup
from tests.training.controller_test_utils import UNIT_LOSS

if TYPE_CHECKING:
    from pathlib import Path

    from accelmo.backend.madng.session import MadInterface

pytest.importorskip("xtrack_tools")
pytestmark = pytest.mark.serial

GAIN_TOLERANCE = 1e-6
ROLLS = {"BR3.BPM1L3": 0.01, "BR3.BPM4L3": -0.015, "BR3.BPM7L3": 0.02}
ROLL_TOLERANCE = 2e-7  # measured 2026-11-30: roll errors <= 7e-8
LOSS_FLOOR = 1e-17  # x UNIT_LOSS; measured 2026-11-23: gain errors <= 2e-7


@pytest.mark.parametrize("slope_scale", [0.0, 1e-3])
def test_follow_gains_recovers_gains_when_the_map_passes_through_truth(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface, slope_scale: float
) -> None:
    """Noise-free data, knobs at truth, a start map with s(g_true) = truth start: gains come back.

    The map's slope is arbitrary and the measured start is offset, so the fit only
    reaches loss 0 at the true gains if the start follows them through the callback.
    """
    make_fitter, strengths, truth_start = _setup(
        tmp_path,
        seq_psb,
        loaded_psb_interface,
        gains=GAINS,
        gain_sigma=10.0,
        optimise_momenta=True,  # positions alone stall at 5e-6 gain error
    )
    knobs = {**strengths, **_truth_acd_knobs()}
    fitter = make_fitter(Step(IC_ERRORS, fit_start_coords=False, knobs=knobs, starts=None))
    fitter.parameters = replace(fitter.parameters, starts_follow_gains=True)
    true_gains = np.array([GAINS.get(name.split(".", 2)[2], 0.0) for name in fitter.readout_names])
    slope = slope_scale * np.random.default_rng(0).standard_normal((1, 4, len(true_gains)))
    start_map = StartGainMap(truth_start[None, :], slope, true_gains)
    fitter.options = replace(fitter.options, initial_conditions_callback=lambda *_: start_map)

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
    """As above with rolls in the readings and fitted: starts follow gains and rolls together."""
    make_fitter, strengths, truth_start = _setup(
        tmp_path,
        seq_psb,
        loaded_psb_interface,
        gains=GAINS,
        gain_sigma=10.0,
        rolls=ROLLS,
        roll_sigma=10.0,
    )
    knobs = {**strengths, **_truth_acd_knobs()}
    fitter = make_fitter(Step(IC_ERRORS, fit_start_coords=False, knobs=knobs, starts=None))
    fitter.parameters = replace(fitter.parameters, starts_follow_gains=True)
    true = np.array(
        [
            ROLLS.get(name.split(".", 1)[1], 0.0)
            if name.startswith("bpmroll.")
            else GAINS.get(name.split(".", 2)[2], 0.0)
            for name in fitter.readout_names
        ]
    )
    slope = 1e-3 * np.random.default_rng(0).standard_normal((1, 4, len(true)))
    start_map = StartGainMap(truth_start[None, :], slope, true)
    fitter.options = replace(fitter.options, initial_conditions_callback=lambda *_: start_map)

    result = fitter.run()

    for name, value in zip(fitter.readout_names, true, strict=True):
        tolerance = ROLL_TOLERANCE if name.startswith("bpmroll.") else GAIN_TOLERANCE
        print(f"{name}: fitted {result.extra[name]:.6e} truth {value:.6e}")
        assert result.extra[name] == pytest.approx(value, abs=tolerance)
    assert fitter.diagnostics.best_loss / fitter.session.n_training_points < LOSS_FLOOR * UNIT_LOSS
