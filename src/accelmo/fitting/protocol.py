"""The parent <-> worker protocol: typed messages and the parent-side channels that carry them.

A worker receives :class:`Start` once, then any number of :class:`Evaluate` and
:class:`Command` messages, then :class:`Stop`. Each :class:`Evaluate` is answered
with a :class:`GradReply`, each :class:`Command` with an :class:`Ack` or a
:class:`LossReply`. A failure is answered with an :class:`ErrorReply`, which the
receiving :class:`WorkerChannels` raises.
"""

from __future__ import annotations

from dataclasses import dataclass
from multiprocessing.connection import wait
from multiprocessing.reduction import ForkingPickler
from typing import TYPE_CHECKING, Any, NoReturn, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from multiprocessing import Process
    from multiprocessing.connection import Connection

    import numpy as np

    from accelmo.fitting.shared_reference import SharedReference


# ---------------------------------------------------------------------------
# Parent -> worker
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Start:
    """The first message: the model values the worker builds its MAD-NG session with."""

    knobs: dict[str, float]


@dataclass(frozen=True)
class Evaluate:
    """Evaluate the loss and, unless ``loss_only``, its knob derivatives at ``knobs``.

    ``batch`` selects a tracking worker's particle batch. ``loss_only`` asks a
    closed-orbit worker for the loss alone, from plain closed-orbit solves without
    knob derivatives (about 6x cheaper); the LM fit uses it for trial points.
    ``curvature`` asks a tracking worker for the Gauss-Newton matrix ``JᵀWJ`` too (the
    tracking LM fit); loss and gradient are the chi-square sums either way.
    """

    knobs: dict[str, float]
    batch: int = 0
    loss_only: bool = False
    curvature: bool = False
    #: Also the per-BPM sums that the closed-orbit errors need (:class:`OrbitSums`).
    orbit: bool = False


@dataclass(frozen=True)
class NearStarts:
    """The ``near`` start blocks of every batch at ``knobs``; answered with a :class:`NearReply`."""

    knobs: dict[str, float]


@dataclass(frozen=True)
class TotalChi2:
    """Chi-square of every batch at ``knobs``; answered with a :class:`LossReply`."""

    knobs: dict[str, float]


@dataclass(frozen=True)
class SetKnobs:
    """Load ``knobs`` into the model without evaluating."""

    knobs: dict[str, float]


@dataclass(frozen=True)
class UpdateInitCoords:
    """Replace the start coordinates; ``coords`` has shape ``(particles, 4)``: x, px, y, py."""

    coords: np.ndarray


@dataclass(frozen=True)
class SetUncertaintyMode:
    """The Hessians (``"true"``, ``"gauss_newton"``) to compute on :class:`Stop`; none disables it."""

    hessians: tuple[str, ...]


#: Control commands a tracking worker answers between evaluations with an :class:`Ack`
#: or, for :class:`TotalChi2`, a :class:`LossReply`.
Command = TotalChi2 | NearStarts | SetKnobs | UpdateInitCoords | SetUncertaintyMode


@dataclass(frozen=True)
class Stop:
    """End the worker. A tracking worker first answers with its uncertainty part."""


STOP = Stop()


# ---------------------------------------------------------------------------
# Worker -> parent
# ---------------------------------------------------------------------------


@dataclass
class LossReply:
    """A loss without derivatives.

    ``loss`` is NaN when the worker lost its particles or its closed orbit, and the
    caller rejects the step.
    """

    worker_id: int
    loss: float


@dataclass
class GradReply(LossReply):
    """One evaluation's loss and gradient.

    ``normal`` is ``JᵀWJ`` (the chi² Gauss-Newton Hessian is twice it), sent only when
    curvature is asked for.
    """

    grad: np.ndarray
    normal: np.ndarray | None = None


@dataclass
class StartBlocks:
    """Derivatives of a tracking batch's start coordinates (x, px, y, py), per particle."""

    grad: np.ndarray  # (particles, 4)
    knob_start: np.ndarray  # (knobs, particles, 4)
    start_start: np.ndarray  # (particles, 4, 4)
    start: np.ndarray  # (particles, 4), the current start coordinates


@dataclass
class ClosureStates:
    """A tracking batch's first-pass state at its closure marker, per particle."""

    states: np.ndarray  # (particles, 4)
    dk: np.ndarray | None = None  # (particles, 4, knobs)
    dc0: np.ndarray | None = None  # (particles, 4, 4)


@dataclass
class OrbitSums:
    """Sums over a tracking batch's readings of each BPM and plane (x, y), see :mod:`accelmo.tracking.orbit_errors`."""

    weight: np.ndarray  # (bpms, 2), sum(w)
    residual: np.ndarray  # (bpms, 2), sum(w r)
    knobs: np.ndarray | None = None  # (bpms, 2, knobs), sum(w dr/dk)
    starts: np.ndarray | None = None  # (bpms, 2, particles, 4), sum(w dr/dc0)


@dataclass
class TrackingReply(GradReply):
    """A tracking batch: ``readout_sums`` without curvature, ``starts`` and ``closure`` if asked."""

    #: Per BPM ``Jᵀ W r`` and ``Jᵀ W J`` of the readout parameters, ``(bpms, k, 1 + k)``.
    readout_sums: np.ndarray | None = None
    starts: StartBlocks | None = None
    #: ``starts`` of the readings at each particle's first ``start_bpms`` BPMs only.
    near: StartBlocks | None = None
    closure: ClosureStates | None = None
    orbit: OrbitSums | None = None


@dataclass
class NearReply:
    """A validation worker's ``near`` start blocks, one per batch."""

    worker_id: int
    blocks: list[StartBlocks]


@dataclass
class CalibratedReply(LossReply):
    """A calibrated worker's full evaluation; its arrays are in shared memory."""

    #: Sizes of the blocks and the shared-memory name; ``None`` if the orbit was lost.
    blocks: dict[str, Any] | None = None


@dataclass
class ReferenceReply(LossReply):
    """The reference worker's published orbit; ``None`` if the orbit was lost."""

    reference: SharedReference | None = None


@dataclass(frozen=True)
class Ack:
    """A control command was applied."""

    worker_id: int


@dataclass(frozen=True)
class UncertaintyProgress:
    """One more batch of the second-order pass is done; sent before the final reply."""

    worker_id: int


@dataclass(frozen=True)
class ErrorReply:
    """The worker failed during ``phase``."""

    worker_id: int
    phase: str
    error_type: str
    error: str
    traceback: str

    def raise_error(self, worker: Process | None = None) -> NoReturn:
        """Raise this failure in the parent."""
        tb_section = f"\n\nWorker traceback:\n{self.traceback}" if self.traceback else ""
        exitcode = None if worker is None else worker.exitcode
        raise RuntimeError(
            f"Worker {self.worker_id} failed during {self.phase} (exitcode={exitcode}): "
            f"{self.error_type}: {self.error}{tb_section}"
        )


# ---------------------------------------------------------------------------
# Parent-side channels
# ---------------------------------------------------------------------------


class WorkerChannels:
    """Reusable worker communication state for fast send/receive rounds."""

    __slots__ = ("_count", "max_busy", "parent_conns", "workers")

    def __init__(
        self, parent_conns: list[Connection], workers: list[Process], max_busy: int | None = None
    ) -> None:
        if len(parent_conns) != len(workers):
            raise ValueError(
                f"Connection/worker count mismatch: {len(parent_conns)} != {len(workers)}"
            )
        self.parent_conns = tuple(parent_conns)
        self.workers = tuple(workers)
        self._count = len(self.parent_conns)
        #: Most workers :meth:`request_each` lets compute at once.
        self.max_busy = max_busy or self._count

    def send_all(self, message: object) -> None:
        """Send one message to every worker."""
        payload = ForkingPickler.dumps(message)
        for conn in self.parent_conns:
            conn.send_bytes(payload)

    @staticmethod
    def _recv(conn: Connection, worker: Process) -> object:
        try:
            payload = conn.recv()
        except EOFError as exc:
            raise RuntimeError(
                f"Worker process {worker.pid} closed its pipe before sending a response "
                f"(exitcode={worker.exitcode})"
            ) from exc
        if isinstance(payload, ErrorReply):
            payload.raise_error(worker)
        return payload

    def recv_all(
        self, on_progress: Callable[[UncertaintyProgress], None] | None = None
    ) -> list[Any]:
        """Receive one message from each worker, preserving connection order."""
        return self.recv_some(range(self._count), on_progress)

    def recv_some(
        self,
        indices: Iterable[int],
        on_progress: Callable[[UncertaintyProgress], None] | None = None,
    ) -> list[Any]:
        """Receive one message from each listed worker, in the order of ``indices``.

        :class:`UncertaintyProgress` messages are passed to ``on_progress`` and are not replies.
        """
        indices = list(indices)
        if not indices:
            return []
        if len(indices) == 1:
            conn = self.parent_conns[indices[0]]
            while True:
                wait([conn])
                payload = self._recv(conn, self.workers[indices[0]])
                if not isinstance(payload, UncertaintyProgress):
                    return [payload]
                if on_progress is not None:
                    on_progress(payload)

        position = {
            self.parent_conns[i]: k for k, i in enumerate(indices)
        }  # connection -> slot in results
        results: list[object] = [None] * len(indices)
        seen = bytearray(len(indices))
        remaining = len(indices)

        while remaining:
            for conn in cast("list[Connection]", wait(list(position))):
                k = position[conn]
                if seen[k]:
                    continue
                payload = self._recv(conn, self.workers[indices[k]])
                if isinstance(payload, UncertaintyProgress):
                    if on_progress is not None:
                        on_progress(payload)
                    continue
                results[k] = payload
                seen[k] = 1
                remaining -= 1

        return results

    def request_each(
        self,
        messages: list[object],
        leader: int | None = None,
        relay: Callable[[Any], object] | None = None,
    ) -> list[Any]:
        """One message and reply per worker, at most ``max_busy`` computing; replies in order.

        A ``leader`` starts first, and ``relay(its reply)`` is then sent to every other worker.
        """
        if len(messages) != self._count:
            raise ValueError(f"{len(messages)} messages for {self._count} workers")
        results: list[object] = [None] * self._count
        order = sorted(range(self._count), key=lambda i: i != leader)
        waiting = iter(order)
        busy: dict[Connection, int] = {}
        relayed: list[object] = []

        def dispatch() -> None:
            index = next(waiting, None)
            if index is not None:
                conn = self.parent_conns[index]
                conn.send(messages[index])
                busy[conn] = index
                if relayed and index != leader:
                    conn.send(relayed[0])

        for _ in range(self.max_busy):
            dispatch()
        while busy:
            for conn in cast("list[Connection]", wait(list(busy))):
                index = busy.pop(conn)
                results[index] = self._recv(conn, self.workers[index])
                if index == leader and relay is not None:
                    relayed.append(relay(results[index]))
                    for other in busy:
                        other.send(relayed[0])
                dispatch()
        return results

    def request_all(self, message: object) -> list[Any]:
        """:meth:`request_each` with the same message for every worker."""
        return self.request_each([message] * self._count)

    def ack_all(self, command: Command) -> None:
        """Send ``command`` to every worker and require an :class:`Ack` from each."""
        for reply in self.request_all(command):
            if not isinstance(reply, Ack):
                raise RuntimeError(f"Unexpected reply to {type(command).__name__}: {reply!r}")


def distribute(costs: list[int], n_groups: int) -> list[list[int]]:
    """Split item indices into ``n_groups`` of near-equal total cost (longest first)."""
    groups: list[list[int]] = [[] for _ in range(n_groups)]
    totals = [0] * n_groups
    for index in sorted(range(len(costs)), key=lambda i: -costs[i]):
        target = totals.index(min(totals))
        groups[target].append(index)
        totals[target] += costs[index]
    return [sorted(group) for group in groups if group]
