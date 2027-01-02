"""With start_bpms an accepted point applies its start step, and trials are compared there."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from accelmo.tracking.ic_iteration import Step
from tests.support.multiturn import GAINS, IC_ERRORS, _setup, _truth_acd_knobs
from tests.support.starts import solving_starts

if TYPE_CHECKING:
    from pathlib import Path

    from accelmo.backend.madng.session import MadInterface

pytest.importorskip("xtrack_tools")
pytestmark = pytest.mark.serial

#: Plain and derivative tracking round differently.
LOSS_RTOL = 1e-9
#: Gain change far outside the linear range of the starts.
GAIN_MOVE = 0.3


def test_trial_loss_is_the_loss_of_the_evaluated_point(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface
) -> None:
    """Gains moved far enough that the linear start is inexact: the trial and the evaluation of
    the same parameters still use the same starts."""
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
    fitter.parameters = solving_starts(fitter)
    session = fitter.start_session()
    try:
        problem = fitter._lm_problem(session, fitter._priors())
        first = problem.initial_params(fitter.with_readout(fitter.machine.initial_knobs))
        point = problem.evaluate(first, 0)
        tracked = point.loss
        problem.on_accept(first, point)
        applied = problem.trial_loss(first)
        second = first.copy()
        for name in fitter.readout_names:
            second[problem.names.index(name)] += GAIN_MOVE
        trial = problem.trial_loss(second)
        evaluated = problem.evaluate(second, 1).loss
    finally:
        session.terminate()

    print(f"trial {trial:.12e} evaluated {evaluated:.12e}")
    assert point.loss == applied < tracked
    assert trial == pytest.approx(evaluated, rel=LOSS_RTOL)
