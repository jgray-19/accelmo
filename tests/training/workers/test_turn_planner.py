"""One batch per file at least, otherwise as many as keep ``num_workers`` busy."""

from __future__ import annotations

import pytest

from accelmo.tracking.dispatch.turn_planner import plan_turn_batches


def _plan(num_workers: int, turns_per_file: list[int]):
    file_map = {}
    for file_idx, count in enumerate(turns_per_file):
        start = len(file_map)
        file_map |= dict.fromkeys(range(start, start + count), file_idx)
    batches = plan_turn_batches(
        list(file_map),
        file_map,
        num_workers=num_workers,
        workers_per_batch=2,  # ACD markers: forward + backward
        shuffle_turns=lambda _turns: None,
    )
    assert sorted(t for batch in batches for t in batch) == list(file_map)
    assert all(len({file_map[t] for t in batch}) == 1 for batch in batches)
    return [file_map[batch[0]] for batch in batches]


@pytest.mark.parametrize("num_workers", [1, 8, 59, 60])
def test_every_file_gets_a_batch_whatever_the_worker_cap(num_workers):
    assert _plan(num_workers, [50] * 30) == list(range(30))


def test_spare_workers_split_files_into_more_batches():
    assert len(_plan(60, [50] * 10)) == 30


def test_a_short_file_still_gets_its_own_batch():
    assert _plan(4, [100, 5]) == [0, 1]


def test_every_turn_is_planned_when_the_turns_are_not_a_multiple_of_a_batch_count():
    """498 training turns, as in the inj_rdt fit, split over two workers' worth of one chunk."""
    turns = list(range(498))
    batches = plan_turn_batches(
        turns,
        dict.fromkeys(turns, 0),
        num_workers=2,
        workers_per_batch=2,
        shuffle_turns=lambda _turns: None,
    )
    assert sorted(t for batch in batches for t in batch) == turns
