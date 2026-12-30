"""MAD-NG engines, except that tracking trial points run in plain xtrack.

Derivatives, second derivatives and every closed-orbit solve stay on MAD-NG; the xtrack
engine holds the same knobs and start coordinates and answers :meth:`track_plain` only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from accelmo.backend.madng import engines as madng
from accelmo.backend.madng.engines import (
    SECOND_DERIVATIVES,
    ClosedOrbitEngine,
    OpticsEngine,
    closed_orbit_table,
    open_model,
)
from accelmo.backend.xtrack.plain import PlainTrackingEngine

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    import numpy as np

    from accelmo.backend.protocol import SecondOrderBlocks, TrackRequest, TrackResult
    from accelmo.fitting.worker import WorkerConfig

__all__ = [
    "SECOND_DERIVATIVES",
    "ClosedOrbitEngine",
    "OpticsEngine",
    "TrackingEngine",
    "closed_orbit_table",
    "open_model",
]


class TrackingEngine:
    """A MAD-NG tracking engine and an xtrack plain engine kept at the same knobs and starts."""

    def __init__(
        self,
        config: WorkerConfig,
        plan: TrackRequest,
        init_knobs: Mapping[str, float],
        *,
        worker_id: int,
        logfile: Path | None = None,
    ) -> None:
        self.madng = madng.TrackingEngine(
            config, plan, init_knobs, worker_id=worker_id, logfile=logfile
        )
        self.plain = PlainTrackingEngine(config, plan, init_knobs, worker_id=worker_id)
        self.knob_names = self.madng.knob_names
        self.nbpms = self.madng.nbpms
        if self.plain.nbpms != self.nbpms:
            raise ValueError(f"MAD-NG observes {self.nbpms} BPMs, xtrack {self.plain.nbpms}")

    def set_knobs(self, knobs: Mapping[str, float]) -> None:
        """See :meth:`accelmo.backend.protocol.TrackingEngine.set_knobs`."""
        self.madng.set_knobs(knobs)
        self.plain.set_knobs(knobs)

    def load_particles(
        self, init_coords: list[list[list[float]]], init_pts: list[list[float]]
    ) -> None:
        """See :meth:`accelmo.backend.protocol.TrackingEngine.load_particles`."""
        self.madng.load_particles(init_coords, init_pts)
        self.plain.load_particles(init_coords, init_pts)

    def set_pts(self, pt: float, first_batch: int, last_batch: int) -> None:
        """See :meth:`accelmo.backend.protocol.TrackingEngine.set_pts`."""
        self.madng.set_pts(pt, first_batch, last_batch)
        self.plain.set_pts(pt, first_batch, last_batch)

    def set_start_coords(
        self, x: np.ndarray, px: np.ndarray, y: np.ndarray, py: np.ndarray
    ) -> None:
        """See :meth:`accelmo.backend.protocol.TrackingEngine.set_start_coords`."""
        self.madng.set_start_coords(x, px, y, py)
        self.plain.set_start_coords(x, px, y, py)

    def set_turn_offset(self, turn_offset: int) -> None:
        """See :meth:`accelmo.backend.protocol.TrackingEngine.set_turn_offset`."""
        self.madng.set_turn_offset(turn_offset)
        self.plain.set_turn_offset(turn_offset)

    def preflight(self) -> dict[str, int | bool]:
        """MAD-NG's dry run."""
        return self.madng.preflight()

    def track(self, batch: int, *, start_derivatives: bool) -> TrackResult:
        """MAD-NG's derivative track."""
        return self.madng.track(batch, start_derivatives=start_derivatives)

    def track_plain(self, batch: int) -> TrackResult:
        """The xtrack loss-only track."""
        return self.plain.track_plain(batch)

    def begin_second_order(self) -> None:
        """MAD-NG's order-2 maps."""
        self.madng.begin_second_order()

    def second_order(
        self, batch: int, weighted_residuals: dict[str, np.ndarray]
    ) -> SecondOrderBlocks:
        """MAD-NG's second derivatives."""
        return self.madng.second_order(batch, weighted_residuals)

    def close(self) -> None:
        """Close both engines."""
        self.madng.close()
        self.plain.close()
