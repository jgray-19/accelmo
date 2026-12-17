"""ACD multi-turn fit modes (ic_iteration) on xtrack truth."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from accelmo.machine.accelerators import PSB
from accelmo.tracking.ic_iteration import State, Step, cold_joint, fit_step, joint
from tests.support.acd import (
    PSB_HORIZONTAL_ACD_VOLTAGE,
    PSB_VERTICAL_ACD_VOLTAGE,
)
from tests.support.multiturn import (
    DRIVE_TUNES,
    FLATTOP_TURNS,
    GAINS,
    IC_ERRORS,
    RAMP_TURNS,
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

K_ERRORS = {"quad": {"k1"}}
WINDOW = 10
DROP_TURNS = 7


def _kick_start(scale: float = 0.9) -> dict[str, float]:
    return {name: scale * value for name, value in _truth_acd_knobs().items()}


def test_ic_step_recovers_start_and_kick_at_truth_k(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface
) -> None:
    """IC step with truth k: start and kick back to xtrack truth."""
    make_fitter, strengths, truth_start = _setup(tmp_path, seq_psb, loaded_psb_interface)
    state = fit_step(
        make_fitter,
        State({**strengths, **_kick_start()}, None, np.inf),
        IC_ERRORS,
        fit_start_coords=True,
    )
    kick_err = kick_error(state.knobs)
    start_error = np.max(np.abs(state.starts[0] - truth_start) / np.abs(truth_start))
    print(f"loss {state.loss:.3e} kick {kick_err:.3e} start {start_error:.3e}")
    assert state.loss < 1e-18 * UNIT_LOSS
    assert kick_err < 1e-6
    assert start_error < 5e-5


def test_windowed_ic_step_recovers_kick(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface
) -> None:
    """Windows of 10 turns (starts at turns 1 and 11, one worker each) share one kick."""
    make_fitter, strengths, truth_start = _setup(tmp_path, seq_psb, loaded_psb_interface)
    state = fit_step(
        make_fitter,
        State({**strengths, **_kick_start()}, None, np.inf),
        IC_ERRORS,
        fit_start_coords=True,
        n_turns=WINDOW,
    )
    kick_err = kick_error(state.knobs)
    # session order is worker order, not turn order: the turn-1 window is the closest row
    start_error = np.min(np.max(np.abs(state.starts - truth_start) / np.abs(truth_start), axis=1))
    print(f"windows {len(state.starts)} loss {state.loss:.3e} kick {kick_err:.3e}")
    assert len(state.starts) == (FLATTOP_TURNS - 1) // WINDOW
    assert state.loss < 1e-18 * UNIT_LOSS
    assert kick_err < 1e-6
    assert start_error < 5e-5


def test_kick_per_file(tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface) -> None:
    """Two files (the second starts DROP_TURNS later): one (a, b) kick per file."""
    make_fitter, strengths, _ = _setup(
        tmp_path, seq_psb, loaded_psb_interface, drop_turns=DROP_TURNS
    )
    volts = (PSB_HORIZONTAL_ACD_VOLTAGE, PSB_VERTICAL_ACD_VOLTAGE)
    truth_per_file = [
        kick_knobs(volts, [(RAMP_TURNS - 1 + drop) * f for f in DRIVE_TUNES], f"_f{i}")
        for i, drop in enumerate((0, DROP_TURNS))
    ]
    start = {n: 0.9 * v for truth in truth_per_file for n, v in truth.items()}
    state = fit_step(
        make_fitter,
        State({**strengths, **start}, None, np.inf),
        IC_ERRORS,
        fit_start_coords=True,
        n_turns=WINDOW,
    )
    errors = [kick_error(state.knobs, truth) for truth in truth_per_file]
    print(f"starts {len(state.starts)} loss {state.loss:.3e} kick errors {errors}")
    assert len(state.starts) == 4
    # measured 2026-11-23: chi²/point 1.2e-10, kick 3.3e-7 (file 0), 1.4e-6 (file 1)
    assert state.loss < 1e-18 * UNIT_LOSS
    assert max(errors) < 2e-6


def test_k_step_keeps_fixed_kick(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface
) -> None:
    """Quads fitted with the kick fixed at truth (not a knob): truth loss is kept."""
    make_fitter, strengths, truth_start = _setup(tmp_path, seq_psb, loaded_psb_interface)
    knobs = {**strengths, **_truth_acd_knobs()}
    state = fit_step(
        make_fitter, State(knobs, truth_start[None, :], np.inf), K_ERRORS, fit_start_coords=False
    )
    print(f"loss {state.loss:.3e}")
    assert state.loss < 1e-18 * UNIT_LOSS


def _loss_at(make_fitter, state: State, errors, *, fit_start_coords: bool) -> float:
    """Worker loss of ``state`` in a fitter with free set ``errors`` (no fitting)."""
    fitter = make_fitter(Step(errors, fit_start_coords, state.knobs, state.starts))
    session = fitter.start_session(fitter.machine.worker_start_knobs)
    try:
        session.send_init_condition_updates(state.starts)
        return sum(session.training_losses(fitter.machine.initial_knobs))
    finally:
        session.terminate()


def test_handoff_preserves_loss(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface
) -> None:
    """The state after an IC step has the same loss whichever free set evaluates it."""
    make_fitter, _, _ = _setup(tmp_path, seq_psb, loaded_psb_interface)
    state = fit_step(
        make_fitter, State(_kick_start(), None, np.inf), IC_ERRORS, fit_start_coords=True
    )
    loss_ic = _loss_at(make_fitter, state, IC_ERRORS, fit_start_coords=True)
    loss_k = _loss_at(make_fitter, state, K_ERRORS, fit_start_coords=False)
    print(f"fit {state.loss:.9e} ic {loss_ic:.9e} k {loss_k:.9e}")
    assert loss_k == pytest.approx(loss_ic, rel=1e-9)


def test_joint_recovers_quads(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface
) -> None:
    """IC + kick at design quads, then one joint fit (quads, kick, start), returns to truth.

    QFO pairs share one dk1l per cell (truth and fit), as in production: from positions alone
    the split between the two QFOs of a cell is barely constrained.

    A joint fit straight from design quads stalls (loss 4.6e-8): Qy moves 0.12 from the
    drive tune and the vertical kick grows 10x (tune / kick-amplitude degeneracy).
    """
    make_fitter, strengths, truth_start = _setup(
        tmp_path, seq_psb, loaded_psb_interface, group_qfo=True
    )
    ic = fit_step(make_fitter, State(_kick_start(), None, np.inf), IC_ERRORS, fit_start_coords=True)
    final = joint(make_fitter, ic, IC_ERRORS, K_ERRORS)[-1]
    fitted = PSB(ring=3, sequence_file="unused.seq", group_quadrupoles_by_cell=True).expand_knobs(
        final.knobs
    )
    assert set(strengths) <= set(fitted)
    k_error = max(abs(fitted[n] - strengths[n]) / abs(strengths[n]) for n in strengths)
    kick_err = kick_error(final.knobs)
    start_error = np.max(np.abs(final.starts[0] - truth_start) / np.abs(truth_start))
    print(
        f"joint loss {final.loss:.3e} k {k_error:.3e} kick {kick_err:.3e} start {start_error:.3e}"
    )
    # measured 2026-12-02, x/y only, grouped QFOs: loss 7e-13, k 1.1e-5, kick 7.1e-7, start 2.9e-6
    assert final.loss < 1e-20 * UNIT_LOSS
    assert k_error < 2e-5
    assert kick_err < 2e-6
    assert start_error < 1e-5


def test_cold_joint_recovers_quads(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface
) -> None:
    """Turn continuation (10 turns, then all 29) from design quads returns to xtrack truth."""
    make_fitter, strengths, truth_start = _setup(
        tmp_path, seq_psb, loaded_psb_interface, group_qfo=True
    )
    history = cold_joint(make_fitter, State(_kick_start(), None, np.inf), IC_ERRORS, K_ERRORS)
    final = history[-1]
    fitted = PSB(ring=3, sequence_file="unused.seq", group_quadrupoles_by_cell=True).expand_knobs(
        final.knobs
    )
    assert set(strengths) <= set(fitted)
    k_error = max(abs(fitted[n] - strengths[n]) / abs(strengths[n]) for n in strengths)
    kick_err = kick_error(final.knobs)
    start_error = np.max(np.abs(final.starts[0] - truth_start) / np.abs(truth_start))
    print(
        f"cold losses {[f'{s.loss:.2e}' for s in history[1:]]} "
        f"k {k_error:.3e} kick {kick_err:.3e} start {start_error:.3e}"
    )
    # measured 2026-12-02, x/y only, grouped QFOs: loss 7e-13, k 1.1e-5, kick 7.1e-7, start 2.9e-6
    assert final.loss < 1e-20 * UNIT_LOSS
    assert k_error < 2e-5
    assert kick_err < 2e-6
    assert start_error < 1e-5


def test_lm_recovers_bpm_gains(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface
) -> None:
    """Known gains on three BPMs, noise-free data, quads and kick at truth: LM returns them.

    Positions alone fix the gains only up to a common scale (degenerate with kick and start),
    so each plane's gains are compared relative to their mean over all BPMs.
    """
    make_fitter, strengths, _ = _setup(
        tmp_path, seq_psb, loaded_psb_interface, gains=GAINS, gain_sigma=10.0
    )
    knobs = {**strengths, **_truth_acd_knobs()}
    fitter = make_fitter(Step(IC_ERRORS, fit_start_coords=True, knobs=knobs, starts=None))
    result = fitter.run()
    for plane in ("x", "y"):
        prefix = f"bpmgain.{plane}."
        fitted = {
            k.removeprefix(prefix): v for k, v in result.extra.items() if k.startswith(prefix)
        }
        truth = {bpm: GAINS.get(bpm, 0.0) for bpm in fitted}
        fitted_scale = 1.0 + np.mean(list(fitted.values()))
        truth_scale = 1.0 + np.mean(list(truth.values()))
        for bpm, value in fitted.items():
            relative = (1.0 + value) / fitted_scale
            expected = (1.0 + truth[bpm]) / truth_scale
            print(f"{plane} {bpm}: relative gain {relative:.9f} truth {expected:.9f}")
            assert relative == pytest.approx(expected, abs=1e-6)
