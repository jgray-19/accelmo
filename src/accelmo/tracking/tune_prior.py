"""Gaussian prior of the natural tunes of the fitted lattice at the measured ones.

The driven amplitude goes as one over the distance of the natural from the drive tune, so free
natural tunes trade off against the fitted kicks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

#: Knob suffixes that move the linear optics; bends and quadrupole offsets do so by the orbit in the sextupoles.
OPTICS_KNOBS = (".dk1l", ".tilt", ".dk1sl", ".dk0l", ".dx", ".dy")


class TunePrior:
    """``Q(knobs) ~ N(measured, sigma²)`` (accelmo ``Prior`` protocol)."""

    name = "natural tunes"
    per_working_point = True

    def __init__(
        self,
        ring_tunes: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
        columns: Sequence[int],
        n_params: int,
        tunes: tuple[float, float],
        sigma: float,
    ) -> None:
        """``columns`` are the parameters that ``ring_tunes`` takes."""
        self.ring_tunes, self.columns = ring_tunes, np.asarray(columns)
        self.n_params, self.tunes, self.sigma = n_params, np.asarray(tunes, float), sigma
        self._last: tuple | None = None

    def residual(self, params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Whitened tune differences and their derivative in all parameters."""
        values = np.asarray(params, dtype=float)[self.columns]
        if self._last is None or not np.array_equal(values, self._last[0]):
            self._last = (values.copy(), *self.ring_tunes(values))
        _, tunes, slopes = self._last
        rows = np.zeros((2, self.n_params))
        rows[:, self.columns] = slopes / self.sigma
        return ((tunes - self.tunes + 0.5) % 1 - 0.5) / self.sigma, rows
