"""A tracking fit plans its workers and batches from the worker limit and the free memory."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from accelmo.config import OptimiserConfig, TrackingDataConfig, WorkerRuntime
from accelmo.tracking import memory
from accelmo.tracking.memory import BATCH_OVERHEAD_FRACTION, WORKER_BASE_BYTES, derivative_bytes
from tests.support.settings import ONE_STEP_LM
from tests.support.sextupole import sextupole_fitter

if TYPE_CHECKING:
    from pathlib import Path

    from accelmo.backend.madng.session import MadInterface
    from accelmo.tracking.fitter import TrackingFitter

pytestmark = pytest.mark.serial

LIMIT = 6


@pytest.fixture
def fitter(
    tmp_path: Path,
    seq_psb: Path,
    loaded_psb_interface: MadInterface,
    monkeypatch: pytest.MonkeyPatch,
) -> TrackingFitter:
    """An LM fit of one file with automatic batches and at most ``LIMIT`` workers."""
    # Plan as on a host with enough cores, whatever runs the test.
    monkeypatch.setattr("accelmo.config.machine_worker_limit", lambda: (LIMIT, "cpus"))
    return sextupole_fitter(
        tmp_path,
        seq_psb,
        loaded_psb_interface,
        num_batches=None,
        solver=ONE_STEP_LM,
        runtime=WorkerRuntime(LIMIT),
    )


def _plan(fitter: TrackingFitter, monkeypatch: pytest.MonkeyPatch, budget: float) -> tuple:
    """``(workers, batches, turns)`` planned with ``budget`` bytes free."""
    monkeypatch.setattr(memory, "memory_budget", lambda: budget)
    fitter.tracking_data = TrackingDataConfig(validation_fraction=0.0)
    data = fitter._load_data()
    turns = sorted(turn for batch in data.turn_batches for turn in batch)
    workers = sum(len(fitter.worker_plans[data.file_map[b[0]]]) for b in data.turn_batches)
    return workers, fitter.tracking_data.num_batches, turns


def test_workers_reach_the_limit_and_batches_absorb_the_memory(
    fitter: TrackingFitter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ample memory: every worker, one batch. Less: the same workers in more batches. Less than
    their base memory: fewer workers. Every turn is planned once each time."""
    workers, batches, turns = _plan(fitter, monkeypatch, 1e15)
    assert (workers, batches) == (LIMIT, 1)

    bpms = sum(len(plan.bpm_names) for plan in fitter.worker_plans[0])
    derivatives = derivative_bytes(len(turns) * bpms, len(fitter.machine.knob_names), "madng")
    tight = LIMIT * WORKER_BASE_BYTES + (0.4 + BATCH_OVERHEAD_FRACTION) * derivatives
    workers, batches, planned = _plan(fitter, monkeypatch, tight)
    assert workers == LIMIT
    assert batches > 1
    assert planned == turns

    workers, _, planned = _plan(fitter, monkeypatch, 5.5 * WORKER_BASE_BYTES)
    assert workers == 4  # forward and backward workers come in pairs
    assert planned == turns

    with pytest.raises(MemoryError, match="Fit fewer turns, knobs or workers"):
        _plan(fitter, monkeypatch, 0.5 * WORKER_BASE_BYTES)


def test_adam_needs_a_batch_count(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface
) -> None:
    """Its steps per epoch must not depend on the free memory of the host."""
    solver = OptimiserConfig(1, 0, 1e-6, 1e-6, 1e-6)
    with pytest.raises(ValueError, match="Adam steps once per batch"):
        sextupole_fitter(tmp_path, seq_psb, loaded_psb_interface, num_batches=None, solver=solver)
