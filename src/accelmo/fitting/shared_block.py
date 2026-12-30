"""A block of shared memory: its creator deletes it, every other process only maps it."""

from __future__ import annotations

import sys
from multiprocessing import resource_tracker, shared_memory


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
