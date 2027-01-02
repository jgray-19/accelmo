"""Closed-orbit errors of a file: one unknown offset per BPM and plane, the same on every turn.

A mean orbit is known far better within a file than it repeats between files, and a
variance per reading averages away over the turns. The offsets ``o ~ N(0, tau^2)`` are
integrated out of the chi-square: with ``S = sum(w r)``, ``W = sum(w)`` and ``G = dS/dp`` over the
readings of one file, BPM and plane it falls by ``S^2 / (W + 1/tau^2)``, and its Gauss-Newton
Hessian by ``2 G G^T / (W + 1/tau^2)``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from accelmo.fitting.bpm_readout import PLANES
from accelmo.fitting.protocol import OrbitSums

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd


def orbit_sums(
    results: dict[str, np.ndarray],
    weights: dict[str, np.ndarray],
    residuals: dict[str, np.ndarray],
    n_bpms: int,
    *,
    derivatives: bool,
) -> OrbitSums:
    """Sums over the turns of one batch; its points are ``n_bpms`` BPMs, turn after turn."""
    planes = [(a, o) for a, o in enumerate(PLANES) if o in weights]
    n_particles = len(weights[planes[0][1]])

    def per_bpm(values: np.ndarray) -> np.ndarray:
        return values.reshape(*values.shape[:-1], -1, n_bpms).sum(-2)

    weight, residual = np.zeros((n_bpms, 2)), np.zeros((n_bpms, 2))
    for a, o in planes:
        weight[:, a] = per_bpm(weights[o]).sum(0)
        residual[:, a] = per_bpm(weights[o] * residuals[o]).sum(0)
    if not derivatives:
        return OrbitSums(weight, residual)
    knobs = np.zeros((n_bpms, 2, results[f"d{planes[0][1]}_dk"].shape[1]))
    starts = np.zeros((n_bpms, 2, n_particles, 4))
    for a, o in planes:
        w = weights[o][:, None, :]
        knobs[:, a] = per_bpm(results[f"d{o}_dk"] * w).sum(0).T
        if f"d{o}_dc0" in results:
            starts[:, a] = per_bpm(results[f"d{o}_dc0"] * w).transpose(2, 0, 1)
    return OrbitSums(weight, residual, knobs, starts)


class OrbitErrors:
    """The offsets' widths of every file, for the workers' BPMs and files."""

    def __init__(
        self,
        errors: Sequence[pd.DataFrame | None],
        worker_files: Sequence[int],
        worker_bpms: Sequence[Sequence[str]],
    ) -> None:
        """``errors`` per file: ``x`` and ``y`` (m, one standard deviation) by upper-case BPM name."""
        bpms = sorted({b.upper() for names in worker_bpms for b in names})
        at = {bpm: i for i, bpm in enumerate(bpms)}
        self.shape = (len(errors), len(bpms), 2)
        self.variances = np.zeros(self.shape)
        for file, table in enumerate(errors):
            if table is None:
                continue
            if missing := [b for b in bpms if b not in table.index]:
                raise ValueError(f"No orbit error for {missing[:5]} of file {file}")
            sigma = table.loc[bpms, list(PLANES)].to_numpy(float)
            if not np.all(np.isfinite(sigma) & (sigma >= 0)):
                raise ValueError(f"The orbit errors of file {file} must be finite and >= 0")
            self.variances[file] = sigma**2
        self.files = list(worker_files)
        self.rows = [np.array([at[b.upper()] for b in names]) for names in worker_bpms]

    def _factor(self, weight: np.ndarray) -> np.ndarray:
        """``1 / (W + 1/tau^2)``, 0 without an error."""
        return self.variances / (1.0 + weight * self.variances)

    def loss(self, per_batch: list) -> float:
        """What the offsets take off the chi-square."""
        weight, residual = np.zeros(self.shape), np.zeros(self.shape)
        for replies in per_batch:
            for file, rows, reply in zip(self.files, self.rows, replies, strict=True):
                weight[file, rows] += reply.orbit.weight
                residual[file, rows] += reply.orbit.residual
        return -float(np.sum(self._factor(weight) * residual**2))

    def terms(
        self, per_batch: list, slots: list[list[slice]], n_knobs: int, n_starts: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """``(R, r)``: the offsets add ``-r.r``, ``-2 R^T r`` and ``-2 R^T R`` over knobs, then starts."""
        weight, residual = np.zeros(self.shape), np.zeros(self.shape)
        rows_of = np.zeros((*self.shape, n_knobs + 4 * n_starts))
        for replies, row in zip(per_batch, slots, strict=True):
            for file, rows, reply, at in zip(self.files, self.rows, replies, row, strict=True):
                sums = reply.orbit
                weight[file, rows] += sums.weight
                residual[file, rows] += sums.residual
                rows_of[file, rows, :, :n_knobs] += sums.knobs
                columns = slice(n_knobs + 4 * at.start, n_knobs + 4 * at.stop)
                rows_of[file, rows, :, columns] += sums.starts.reshape(len(rows), 2, -1)
        scale = np.sqrt(self._factor(weight))
        return (rows_of * scale[..., None]).reshape(-1, rows_of.shape[-1]), (
            scale * residual
        ).ravel()
