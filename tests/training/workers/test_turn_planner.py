"""Turn planning raises when the worker cap cannot give every file a batch."""

from __future__ import annotations

import pytest

from accelmo.config import TrackingDataConfig
from accelmo.tracking.dispatch.turn_planner import WorkerTurnPlanner


class _Plan:
    """A tracking plan with one batch per group of workers."""

    one_start_per_worker = False


def _plan(num_workers: int, num_files: int, turns_per_file: int = 50):
    file_map = {}
    for f in range(num_files):
        for t in range(turns_per_file):
            file_map[f * turns_per_file + t] = f
    planner = WorkerTurnPlanner(
        _Plan(),
        TrackingDataConfig(num_batches=1),
        num_workers,
        shuffle_turns=lambda _turns: None,
    )
    batches = planner.build_turn_batches(
        available_turns=list(file_map),
        file_map=file_map,
        num_files=num_files,
        workers_per_batch=2,  # ACD markers: forward + backward
    )
    trained = {file_map[batch[0]] for batch in batches}
    return batches, trained


def test_worker_cap_below_file_count_raises():
    # 15 files at 2 workers per batch need 30 workers.
    with pytest.raises(ValueError, match="need num_workers >= 30"):
        _plan(num_workers=8, num_files=15)


def test_worker_cap_boundary_is_one_batch_per_file():
    with pytest.raises(ValueError, match="need num_workers >= 60"):
        _plan(num_workers=59, num_files=30)
    batches, trained = _plan(num_workers=60, num_files=30)
    assert trained == set(range(30))
    assert len(batches) == 30
    assert sum(len(b) for b in batches) == 30 * 50


def test_worker_cap_above_file_count_is_unchanged():
    batches, trained = _plan(num_workers=60, num_files=10)
    assert trained == set(range(10))
    assert len(batches) == 30
