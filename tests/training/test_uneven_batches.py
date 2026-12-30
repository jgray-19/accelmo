"""Splitting the turns into batches of different sizes changes no loss, derivative or uncertainty."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
import pytest

from accelmo.config import TrackingParameters
from accelmo.fitting.protocol import Evaluate
from accelmo.machine.accelerators import PSB
from accelmo.machine.machine_state import merge_machine_states
from accelmo.optimisers.levenberg_marquardt import LevenbergMarquardtConfig
from accelmo.tracking.plans import ACDTrackingPlan
from tests.support.acd import _generate_acd_track
from tests.support.fitters import make_fitter
from tests.support.sextupole import sextupole_fitter

if TYPE_CHECKING:
    from pathlib import Path

    from accelmo.backend.madng.session import MadInterface
    from accelmo.fitting.protocol import TrackingReply
    from accelmo.tracking.fitter import TrackingFitter

pytestmark = [pytest.mark.serial]

#: Rounding of sums taken in a different order.
RTOL = 1e-11
#: Knob step that gives the fit non-zero residuals.
KNOB_STEP = 1e-3
#: Size (m, rad) of the random starts.
START_SCALE = 1e-3
#: Start x (m) beyond the 100 m aperture.
LOST_X = 200.0
HESSIANS = ("gauss_newton", "true")
LM = LevenbergMarquardtConfig(max_iterations=1)
#: Fitted gains and rolls, and starts with derivatives (fitted, or solved at AC-dipole markers).
PARAMETERS = TrackingParameters(
    bpm_gain_sigma=1e-2,
    bpm_roll_sigma=1e-2,
    start_bpms=8,
    start_drive_tunes=((0.16, 0.24),),
)
ARC_PARAMETERS = TrackingParameters(bpm_gain_sigma=1e-2, bpm_roll_sigma=1e-2, fit_start_coords=True)


@dataclass
class Totals:
    """Everything the workers return, summed or joined over the batches."""

    loss: float
    plain_loss: float
    arrays: dict[str, np.ndarray]


def _join(replies: list[list[TrackingReply]]) -> dict[str, np.ndarray]:
    """Sums over ``replies[batch][worker]``; per-particle blocks in session particle order."""
    flat = [reply for batch in replies for reply in batch]
    by_worker = [reply for worker in zip(*replies, strict=True) for reply in worker]
    return {
        "grad": sum(r.grad for r in flat),
        "normal": sum(r.normal for r in flat),
        "start": np.concatenate([r.starts.start for r in by_worker]),
        "start_grad": np.concatenate([r.starts.grad for r in by_worker]),
        "knob_start": np.concatenate([r.starts.knob_start for r in by_worker], axis=1),
        "start_start": np.concatenate([r.starts.start_start for r in by_worker]),
    }


def _totals(fitter: TrackingFitter, *, starts_seed: int | None = None) -> Totals:
    """Evaluate every batch off the start knobs, then the uncertainty with both Hessians.

    ``starts_seed`` first moves every particle to its own random start.
    """
    start = fitter.with_readout(fitter.machine.worker_start_knobs)
    knobs = {name: value + KNOB_STEP for name, value in start.items()}
    session = fitter.start_session(start, enable_validation=False)
    try:
        if starts_seed is not None:
            n = sum(session.training.particle_counts)
            coords = START_SCALE * np.random.default_rng(starts_seed).normal(size=(n, 4))
            session.send_init_condition_updates(coords)
        channels = session.training.channels
        batches = range(fitter.tracking_data.num_batches)
        full = [channels.request_all(Evaluate(knobs, b, curvature=True)) for b in batches]
        plain = [channels.request_all(Evaluate(knobs, b, loss_only=True)) for b in batches]
        session.set_training_knobs(knobs)
        names = [*fitter.machine.knob_names, *fitter.readout_names]
        collection = session.stop_and_collect_uncertainty(len(names), HESSIANS)
    except BaseException:
        session.terminate()
        raise
    assert not collection.skipped
    arrays = _join(full)
    for kind, matrices in collection.matrices.items():
        arrays[f"{kind}_normal"], arrays[f"{kind}_noise"] = matrices
    return Totals(
        sum(r.loss for batch in full for r in batch),
        sum(r.loss for batch in plain for r in batch),
        arrays,
    )


def _arc_fitter(tmp_path: Path, seq_psb: Path, interface: MadInterface) -> TrackingFitter:
    """A MAD-NG sextupole fit of 62 turns over one arc."""
    return sextupole_fitter(
        tmp_path, seq_psb, interface, num_batches=1, solver=LM, parameters=ARC_PARAMETERS
    )


def _acd_fitter(tmp_path: Path, seq_psb: Path, interface: MadInterface) -> TrackingFitter:
    """A mixed-backend AC-dipole quadrupole fit over the full ring, forward and backward."""
    data = tmp_path / "track_acd.parquet"
    corrector, _, tune_knobs = _generate_acd_track(
        interface, 26, data, dpp_value=0.0, bpm_pattern=r"(?i)br3\.bpm.*"
    )
    accelerator = PSB(
        ring=3,
        kinetic_energy=interface.accelerator.kinetic_energy,
        sequence_file=seq_psb,
        errors={"quad": {"k1"}},
        backend="mixed",
    )
    return make_fitter(
        ACDTrackingPlan(accelerator.ac_dipole_name),
        accelerator,
        data,
        log=tmp_path / "mad.log",
        solver=LM,
        machine_state=merge_machine_states(corrector, tune_knobs),
        parameters=PARAMETERS,
    )


FITTERS = {"madng_arc": _arc_fitter, "mixed_acd": _acd_fitter}


def _split(fitter: TrackingFitter, num_batches: int) -> None:
    """Load the data again in ``num_batches`` batches."""
    fitter.tracking_data = replace(
        fitter.tracking_data, num_batches=num_batches, validation_fraction=0.0
    )
    fitter.data_manager = fitter._load_data()


def _assert_same(split: Totals, whole: Totals) -> None:
    assert split.loss == pytest.approx(whole.loss, rel=RTOL)
    assert split.plain_loss == pytest.approx(whole.plain_loss, rel=RTOL)
    assert split.arrays.keys() == whole.arrays.keys()
    for name, expected in whole.arrays.items():
        assert split.arrays[name].shape == expected.shape, name
        error = np.linalg.norm(split.arrays[name] - expected) / np.linalg.norm(expected)
        print(f"{name}: relative difference {error:.1e}")
        assert error < RTOL, name


@pytest.mark.parametrize("fit", FITTERS)
def test_every_particle_counts_once_however_the_turns_are_split(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface, fit: str
) -> None:
    """Loss, gradient, Hessians, start derivatives and noise matrices of 5 and 7 batches, neither
    a divisor of the turns, are those of one batch; every particle has its own start."""
    fitter = FITTERS[fit](tmp_path, seq_psb, loaded_psb_interface)
    _split(fitter, 1)
    whole = _totals(fitter, starts_seed=1)
    for num_batches in (5, 7):
        _split(fitter, num_batches)
        assert all(len(chunk) % num_batches for chunk in fitter.data_manager.turn_batches)
        assert fitter.tracking_data.num_batches == num_batches
        _assert_same(_totals(fitter, starts_seed=1), whole)


def test_a_lost_particle_rejects_its_own_batch_only(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface
) -> None:
    """The last particle of a short batch, the one repeated to fill it, is lost: that batch alone
    is rejected, and the fit goes on once its start is back."""
    fitter = _arc_fitter(tmp_path, seq_psb, loaded_psb_interface)
    _split(fitter, 5)
    start = fitter.with_readout(fitter.machine.worker_start_knobs)
    session = fitter.start_session(start, enable_validation=False)
    channels = session.training.channels
    n_first = session.training.particle_counts[0]
    sizes = [len(rows) for rows in np.array_split(np.arange(n_first), 5)]
    assert sizes[-1] < sizes[0]
    coords = np.zeros((sum(session.training.particle_counts), 4))
    lost = coords.copy()
    lost[n_first - 1, 0] = LOST_X
    try:
        for starts, expected in ((lost, [False] * 4 + [True]), (coords, [False] * 5)):
            session.send_init_condition_updates(starts)
            for flags in ({"curvature": True}, {"loss_only": True}):
                replies = [channels.request_all(Evaluate(start, b, **flags)) for b in range(5)]
                assert [bool(np.isnan(batch[0].loss)) for batch in replies] == expected
    finally:
        session.terminate()
