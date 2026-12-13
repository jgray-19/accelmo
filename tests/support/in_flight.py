"""Count the workers holding an unanswered ``Evaluate``."""

from __future__ import annotations

import pickle

from accelmo.fitting.protocol import Evaluate, WorkerChannels


class _Counted:
    def __init__(self, conn, busy: set, peaks: list[int]) -> None:
        self.conn, self.busy, self.peaks = conn, busy, peaks

    def _count(self, message: object) -> None:
        if isinstance(message, Evaluate):
            self.busy.add(id(self.conn))
            self.peaks.append(len(self.busy))

    def send(self, message: object) -> None:
        self._count(message)
        self.conn.send(message)

    def send_bytes(self, payload: bytes) -> None:
        self._count(pickle.loads(payload))
        self.conn.send_bytes(payload)

    def recv(self) -> object:
        message = self.conn.recv()
        self.busy.discard(id(self.conn))
        return message

    def __getattr__(self, name: str) -> object:
        return getattr(self.conn, name)


def evaluations_in_flight(monkeypatch) -> list[int]:
    """The number of workers evaluating at once, appended at every ``Evaluate`` sent."""
    busy: set[int] = set()
    peaks: list[int] = []
    init = WorkerChannels.__init__

    def counted(self, parent_conns, workers, max_busy=None):
        init(self, [_Counted(c, busy, peaks) for c in parent_conns], workers, max_busy)

    monkeypatch.setattr(WorkerChannels, "__init__", counted)
    return peaks
