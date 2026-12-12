"""A tracking worker rejects a loss-only trial that dies or errors MAD-NG, and fails any other."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from accelmo.backend import get_backend
from accelmo.backend.protocol import TrackGeometry
from accelmo.config import TrackingDataConfig, TrackingParameters, WorkerRuntime
from accelmo.fitting.protocol import Evaluate, UpdateInitCoords
from accelmo.machine.accelerators import PSB
from accelmo.tracking.dispatch.setup import TrackingWorkerConfig
from accelmo.tracking.worker import PrecomputedTrackingWeights, TrackingData, TrackingWorker

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.serial

KNOB_SCALE = 2e-3
N_PARTICLES = 2
START_SHIFT = 1e-4
#: A start px this large is no momentum: MAD-NG hits an invsqrt domain error.
UNPHYSICAL_PX = 1.0


def _worker(seq_psb: Path):
    """A started in-process worker on PSB ring 3, and two random knob sets."""
    accelerator = PSB(ring=3, sequence_file=seq_psb, errors={"quad": {"k1"}})
    model = get_backend("madng").open_model(accelerator, magnet_range="$start/$end")
    names, bpms = list(model.knob_names), list(model.all_bpms)
    model.close()
    rng = np.random.default_rng(1)
    knobs = [{n: float(rng.uniform(-KNOB_SCALE, KNOB_SCALE)) for n in names} for _ in range(2)]
    shape = (N_PARTICLES, len(bpms))
    coords = np.zeros((N_PARTICLES, 6))
    coords[:, :4] = [[1e-3, 1e-4, -1e-3, 5e-5], [-5e-4, 0, 2e-4, -1e-4]]
    data = TrackingData(
        position_comparisons=np.zeros((*shape, 2)),
        momentum_comparisons=np.zeros((*shape, 2)),
        position_variances=np.ones((*shape, 2)),
        momentum_variances=np.ones((*shape, 2)),
        init_coords=coords,
        init_pts=np.zeros(N_PARTICLES),
        reading_ids=np.zeros(shape, dtype=np.int64),
        init_reading_ids=np.zeros(N_PARTICLES, dtype=np.int64),
        init_variances=np.ones((N_PARTICLES, 4)),
        start_turn_offsets=np.zeros(N_PARTICLES, dtype=np.int64),
        precomputed_weights=PrecomputedTrackingWeights(
            x=np.ones(shape), y=np.ones(shape), px=np.ones(shape), py=np.ones(shape)
        ),
    )
    config = TrackingWorkerConfig(
        accelerator=accelerator,
        magnet_range="$start/$end",
        kick_plane="x",
        geometry=TrackGeometry(start_bpm=bpms[0], end_bpm=bpms[-1]),
        file_idx=0,
        bpm_names=bpms,
    )
    worker = TrackingWorker(
        None, 0, data, config, WorkerRuntime(1), TrackingDataConfig(1), TrackingParameters()
    )
    worker.start_knobs = knobs[0]
    worker.on_start(knobs[0])
    return worker, knobs[1]


def _die(worker: TrackingWorker) -> None:
    worker.engine.session.mad.send("os.exit(1)")


def _start_coords(worker: TrackingWorker, px: float | None = None) -> np.ndarray:
    """The worker's start x, px, y, py; with ``px`` they are replaced by it first."""
    coords = worker._init_coords_np[:, :4].copy()
    if px is not None:
        coords[:, 1] = px
        worker.handle_command(UpdateInitCoords(coords))
    return coords


def test_dead_mad_is_restarted_and_the_trial_rejected(seq_psb: Path) -> None:
    worker, knobs = _worker(seq_psb)
    trial, full = Evaluate(knobs, 0, loss_only=True), Evaluate(knobs, 0, curvature=True)
    loss = worker.evaluate_or_reject(trial).loss
    reference = worker.evaluate_or_reject(full)
    assert loss == reference.loss > 0.0

    engine = worker.engine
    _die(worker)
    assert np.isnan(worker.evaluate_or_reject(trial).loss)
    assert worker.engine is not engine

    assert worker.evaluate_or_reject(trial).loss == loss
    after = worker.evaluate_or_reject(full)
    assert after.loss == reference.loss
    assert np.array_equal(after.grad, reference.grad)
    assert np.array_equal(after.normal, reference.normal)
    worker.engine.close()


def test_restart_keeps_the_moved_start_coordinates(seq_psb: Path) -> None:
    worker, knobs = _worker(seq_psb)
    trial = Evaluate(knobs, 0, loss_only=True)
    original = worker.evaluate_or_reject(trial).loss
    worker.handle_command(UpdateInitCoords(_start_coords(worker) + START_SHIFT))
    loss = worker.evaluate_or_reject(trial).loss
    assert abs(loss - original) > 1e-6 * original

    _die(worker)
    assert np.isnan(worker.evaluate_or_reject(trial).loss)
    assert worker.evaluate_or_reject(trial).loss == loss
    worker.engine.close()


def test_mad_error_rejects_the_trial_and_leaves_the_engine_usable(seq_psb: Path) -> None:
    worker, knobs = _worker(seq_psb)
    trial, full = Evaluate(knobs, 0, loss_only=True), Evaluate(knobs, 0, curvature=True)
    loss = worker.evaluate_or_reject(trial).loss
    reference = worker.evaluate_or_reject(full)

    engine, good = worker.engine, _start_coords(worker)
    _start_coords(worker, UNPHYSICAL_PX)
    assert np.isnan(worker.evaluate_or_reject(trial).loss)
    assert np.isnan(worker.evaluate_or_reject(trial).loss)
    assert worker.engine is engine

    worker.handle_command(UpdateInitCoords(good))
    assert worker.evaluate_or_reject(trial).loss == loss
    after = worker.evaluate_or_reject(full)
    assert after.loss == reference.loss
    assert np.array_equal(after.grad, reference.grad)
    worker.engine.close()


@pytest.mark.parametrize("failure", ["dies", "errors"])
def test_full_evaluation_with_a_failed_engine_fails(seq_psb: Path, failure: str) -> None:
    worker, knobs = _worker(seq_psb)
    if failure == "dies":
        _die(worker)
    else:
        worker.engine.session.mad.send("error('injected failure')")
    expected = BrokenPipeError if failure == "dies" else RuntimeError
    with pytest.raises(expected):
        worker.evaluate_or_reject(Evaluate(knobs, 0, curvature=True))
