"""A block of shared memory: its creator deletes it, every other process only maps it."""

from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from multiprocessing import resource_tracker, shared_memory
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

#: Summing matrices is memory-bound; more threads than this gain little.
SUM_THREADS = 16


class SharedBlock:
    """Shared memory of one process (:meth:`create`), mapped by others under its name (:meth:`attach`)."""

    def __init__(self, memory: shared_memory.SharedMemory, *, owner: bool) -> None:
        self._memory = memory
        self._owner = owner

    @classmethod
    def create(cls, size: int) -> SharedBlock:
        """A new block of at least ``size`` bytes, deleted by :meth:`close`."""
        return cls(shared_memory.SharedMemory(create=True, size=size), owner=True)

    @classmethod
    def attach(cls, name: str) -> SharedBlock:
        """Map the existing block ``name`` without taking over its deletion."""
        # Before Python 3.13 the resource tracker also registers readers and warns of a leak at their exit.
        if sys.version_info >= (3, 13):
            return cls(shared_memory.SharedMemory(name=name, track=False), owner=False)
        memory = shared_memory.SharedMemory(name=name)
        resource_tracker.unregister(memory._name, "shared_memory")  # ty: ignore[missing-attribute]
        return cls(memory, owner=False)

    @property
    def name(self) -> str:
        """The name other processes attach to."""
        return self._memory.name

    @property
    def buf(self) -> memoryview:
        """The block's bytes."""
        return self._memory.buf

    def close(self) -> None:
        """Unmap the block (no array may still view it) and delete it if this process created it."""
        self._memory.close()
        if self._owner:
            self._memory.unlink()


@dataclass(frozen=True)
class SharedMatrix:
    """A ``size`` x ``size`` float matrix left in its sender's block: what a reply carries for it."""

    name: str
    size: int


def add_shared(matrices: Sequence[SharedMatrix], total: np.ndarray) -> None:
    """Add the matrices, in order, to ``total``; no sender may have written its block since replying."""
    blocks, views = [], []
    threads = min(SUM_THREADS, len(os.sched_getaffinity(0)))
    bounds = np.linspace(0, len(total), 4 * threads + 1, dtype=int)

    def add_rows(start: int, stop: int) -> None:
        for view in views:
            total[start:stop] += view[start:stop]

    try:
        for matrix in matrices:
            blocks.append(SharedBlock.attach(matrix.name))
            count = matrix.size * matrix.size
            views.append(
                np.frombuffer(blocks[-1].buf, np.float64, count).reshape(matrix.size, matrix.size)
            )
        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(add_rows, bounds[:-1], bounds[1:]))
    finally:
        views.clear()
        for block in blocks:
            block.close()
