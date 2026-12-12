"""Start coordinates and ``pt`` of the particles of one xtrack tracking engine."""

from __future__ import annotations

import numpy as np


class ParticleStarts:
    """``[batch][particle]`` start coordinates ``(x, px, y, py)`` and momentum offsets ``pt``."""

    def load_particles(
        self, init_coords: list[list[list[float]]], init_pts: list[list[float]]
    ) -> None:
        """See :meth:`accelmo.backend.protocol.TrackingEngine.load_particles`."""
        self.coords = [np.asarray(batch, dtype=float) for batch in init_coords]
        self.offsets = [np.asarray(batch, dtype=float) for batch in init_pts]
        self.pts = [np.array(batch) for batch in self.offsets]

    def set_pts(self, pt: float, first_batch: int, last_batch: int) -> None:
        """See :meth:`accelmo.backend.protocol.TrackingEngine.set_pts`."""
        for batch in range(first_batch, last_batch + 1):
            self.pts[batch] = pt + self.offsets[batch]

    def set_start_coords(
        self, x: np.ndarray, px: np.ndarray, y: np.ndarray, py: np.ndarray
    ) -> None:
        """See :meth:`accelmo.backend.protocol.TrackingEngine.set_start_coords`."""
        flat = np.column_stack([np.ravel(v) for v in (x, px, y, py)])
        first = 0
        for batch in self.coords:
            batch[:, :4] = flat[first : first + len(batch)]
            first += len(batch)
