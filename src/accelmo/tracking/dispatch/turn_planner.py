"""Turn-batch planning for tracking workers.

Every batch comes from one measurement file and each batch fans out over the file's ranges.
There are as many batches as keep ``num_workers`` workers busy, and at least one per file.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

LOGGER = logging.getLogger(__name__)


def group_turns_by_file(
    available_turns: list[int], file_map: dict[int, int]
) -> dict[int, list[int]]:
    """Group available turns by measurement file index."""
    turns_by_file: dict[int, list[int]] = {}
    for turn in available_turns:
        turns_by_file.setdefault(file_map[turn], []).append(turn)
    return turns_by_file


def allocate_batches_per_file(
    turns_by_file: dict[int, list[int]], num_turn_batches: int
) -> dict[int, int]:
    """One batch per file, then each further one to the file with the most turns per batch."""
    counts = dict.fromkeys(sorted(turns_by_file), 1)
    total = min(num_turn_batches, sum(len(turns) for turns in turns_by_file.values()))
    for _ in range(total - len(counts)):
        chosen = max(
            (f for f in counts if counts[f] < len(turns_by_file[f])),
            key=lambda f: (len(turns_by_file[f]) / (counts[f] + 1), -f),
        )
        counts[chosen] += 1
    return counts


def _split_even(turns: list[int], num_chunks: int) -> list[list[int]]:
    """Split ``turns`` into ``num_chunks`` contiguous, near-even chunks."""
    base, remainder = divmod(len(turns), num_chunks)
    chunks: list[list[int]] = []
    start = 0
    for i in range(num_chunks):
        size = base + (1 if i < remainder else 0)
        chunks.append(turns[start : start + size])
        start += size
    return chunks


def plan_turn_batches(
    turns: list[int],
    file_map: dict[int, int],
    *,
    num_workers: int,
    workers_per_batch: int,
    num_batches: int,
    shuffle_turns: Callable[[list[int]], None],
) -> list[list[int]]:
    """Batches of the training ``turns``; ``workers_per_batch`` is the largest fan-out of one.

    ``num_batches`` is the MAD-NG sub-batching: a larger chunk is trimmed to a multiple of it.
    """
    turns_by_file = group_turns_by_file(turns, file_map)
    if not turns_by_file:
        return []
    for group in turns_by_file.values():
        shuffle_turns(group)
    per_file = allocate_batches_per_file(turns_by_file, num_workers // workers_per_batch)

    turn_batches: list[list[int]] = []
    for file_idx, count in sorted(per_file.items()):
        for chunk in _split_even(turns_by_file[file_idx], count):
            if len(chunk) >= num_batches:
                chunk = chunk[: (len(chunk) // num_batches) * num_batches]
            turn_batches.append(chunk)
    LOGGER.debug(
        "%d turn batches x up to %d workers for %d turns in %d files",
        len(turn_batches),
        workers_per_batch,
        len(turns),
        len(turns_by_file),
    )
    return turn_batches
