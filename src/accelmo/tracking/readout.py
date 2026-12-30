"""The BPM readout ``M m`` on a tracking worker's results, and its derivatives.

Results are ``{o: (particles, points), d{o}_dk: (particles, knobs, points),
d{o}_dc0: (particles, 4, points)}``. See :mod:`accelmo.fitting.bpm_readout` for ``M``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from accelmo.fitting.bpm_readout import PLANES, is_bpm_readout, readout_matrices

if TYPE_CHECKING:
    from accelmo.backend.protocol import SecondOrderBlocks
    from accelmo.fitting.bpm_readout import ReadoutLayout

#: Result keys of the tracked ``m``, ``∂m/∂k`` and ``∂m/∂c0`` of x and y at the read points.
TRACKED = "tracked"
TRACKED_DK = "tracked_dk"
TRACKED_DC0 = "tracked_dc0"


class TrackingReadout:
    """One worker's BPM readout parameters, applied where its points are read by a fitted BPM."""

    def __init__(
        self,
        layout: ReadoutLayout,
        observables: tuple[str, ...],
        point_index: np.ndarray | None,
    ) -> None:
        self.layout = layout
        self.observables = tuple(observables)
        self.fitted = bool(layout.bpms)
        self.names = layout.names
        self.size = layout.size
        self.params = np.zeros((len(layout.bpms), layout.per_bpm))
        #: What the engine tracks: a roll mixes the planes, so both are tracked.
        self.tracked = self.observables
        if layout.rolls:
            self.tracked += tuple(o for o in PLANES if o not in self.observables)
        if self.fitted:
            index = np.asarray(point_index)
            self.read_points = np.flatnonzero(index >= 0)
            self.read_bpms = index[self.read_points]
            self._update_matrices()

    def _update_matrices(self) -> None:
        m, dm, d2m = readout_matrices(self.params[:, : self.layout.n_matrix])
        self.point_m, self.point_dm, self.point_d2m = (a[self.read_bpms] for a in (m, dm, d2m))
        self.point_offset = self.layout.offsets(self.params)[self.read_bpms]

    def update(self, knobs: dict[str, float]) -> None:
        """Take the readout parameters among ``knobs``; the others keep their values."""
        if not self.fitted or not any(is_bpm_readout(name) for name in knobs):
            return
        current = dict(zip(self.names, self.params.ravel(), strict=True))
        self.params = self.layout.params({**current, **knobs})
        self._update_matrices()

    def _positions(self, results: dict[str, np.ndarray], key: str) -> np.ndarray | None:
        """``key`` (``{o}``, ``d{o}_dk`` or ``d{o}_dc0``) of x and y at the read points, stacked last.

        A plane that is not tracked is zero; ``None`` when neither plane has ``key``.
        """
        names = [key.format(o=o) for o in PLANES]
        present = [results[n] for n in names if n in results]
        if not present:
            return None
        zeros = np.zeros_like(present[0])
        return np.stack([results.get(n, zeros)[..., self.read_points] for n in names], -1)

    def apply(
        self, results: dict[str, np.ndarray], *, columns: bool = False
    ) -> dict[str, np.ndarray]:
        """Turn tracked positions into BPM readings ``M m``.

        The knob and start derivatives map through ``M`` too. The tracked ``m`` and its
        derivatives at the read points are kept under ``TRACKED*`` keys for :meth:`sums`
        and :meth:`residual_blocks`. ``columns`` appends ``∂M/∂p m`` to the knob Jacobian
        (knobs first, then the readout), for the uncertainty and the LM fit.
        """
        if not self.fitted:
            return results
        compared = [o for o in PLANES if o in self.observables]
        m = self._positions(results, "{o}")
        results[TRACKED] = m
        for key, name in (("d{o}_dk", TRACKED_DK), ("d{o}_dc0", TRACKED_DC0)):
            jac = self._positions(results, key)
            if jac is None:
                continue
            results[name] = jac
            mapped = np.einsum("nab,pknb->pkna", self.point_m, jac)
            for a, o in enumerate(PLANES):
                if o in compared:
                    out = results[key.format(o=o)].copy()
                    out[..., self.read_points] = mapped[..., a]
                    results[key.format(o=o)] = out
        reading = np.einsum("nab,pnb->pna", self.point_m, m) + self.point_offset
        for a, o in enumerate(PLANES):
            if o in compared:
                out = results[o].copy()
                out[:, self.read_points] = reading[..., a]
                results[o] = out
        if not columns or TRACKED_DK not in results:
            return results
        derivatives = self._derivatives(m)  # (particles, read points, k, 2)
        per_bpm = self.layout.per_bpm
        rows = self.read_bpms[:, None] * per_bpm + np.arange(per_bpm)
        for observable in self.observables:
            key = f"d{observable}_dk"
            n_particles, _, n_points = results[key].shape
            extra = np.zeros((n_particles, self.size, n_points))
            if observable in PLANES:
                a = PLANES.index(observable)
                extra[:, rows, self.read_points[:, None]] = derivatives[..., a]
            results[key] = np.concatenate([results[key], extra], axis=1)
        return results

    def _derivatives(self, m: np.ndarray) -> np.ndarray:
        """``∂(M m + o)/∂p`` at each read point: ``(particles, read points, k, 2)``."""
        out = np.einsum("njab,pnb->pnja", self.point_dm, m)
        if not self.layout.offset_planes:
            return out
        unit = np.eye(2)[[PLANES.index(p) for p in self.layout.offset_planes]]
        return np.concatenate([out, np.broadcast_to(unit, (*out.shape[:2], *unit.shape))], 2)

    def read_residuals(
        self,
        results: dict[str, np.ndarray],
        weights: dict[str, np.ndarray],
        residuals: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Weights and residuals of x and y at the read points, ``(particles, read points, 2)``.

        A plane this worker does not compare has zero weight.
        """
        shape = results[TRACKED].shape
        w, r = np.zeros(shape), np.zeros(shape)
        for a, o in enumerate(PLANES):
            if o in self.observables:
                w[..., a] = weights[o][:, self.read_points]
                r[..., a] = residuals[o][:, self.read_points]
        return w, r

    def sums(self, results: dict[str, np.ndarray], w: np.ndarray, r: np.ndarray) -> np.ndarray:
        """Per BPM ``Jᵀ W r`` and ``Jᵀ W J`` of the readout parameters over one batch.

        Shape ``(n_bpms, k, 1 + k)``: column 0 the gradient half, the rest the normal block.
        Summed over every worker they give a Gauss-Newton step of each BPM's parameters
        at the current magnets (exact for the gains, which enter linearly).
        """
        c = self._derivatives(results[TRACKED])  # (p, n, k, 2)
        grad = np.einsum("pna,pna,pnja->nj", w, r, c)
        normal = np.einsum("pna,pnja,pnla->njl", w, c, c)
        k = self.layout.per_bpm
        sums = np.zeros((len(self.layout.bpms), k, 1 + k))
        np.add.at(sums, self.read_bpms, np.concatenate([grad[..., None], normal], -1))
        return sums

    def back_project(self, terms: dict[str, np.ndarray], w: np.ndarray, r: np.ndarray) -> None:
        """Replace ``terms`` ``w r`` at the read points by ``Mᵀ (w r)``, for every tracked plane."""
        back = np.einsum("nab,pna->pnb", self.point_m, w * r)
        for b, o in enumerate(PLANES):
            if o in terms:
                terms[o][:, self.read_points] = back[..., b]

    def _add_second_order(
        self,
        kk: np.ndarray,
        start: np.ndarray,
        results: dict[str, np.ndarray],
        w: np.ndarray,
        r: np.ndarray,
        n_knobs: int,
    ) -> None:
        """Add the readout's second derivatives, ``Σ w r ∂²(M m)``, to ``kk`` and ``start``.

        ``kk`` and ``start`` cover the ``n_knobs`` magnet knobs, then the readout. The mixed
        derivatives are ``∂M/∂p ∂m/∂k`` and ``∂M/∂p ∂m/∂c0``; the own block is ``∂²M/∂p∂q m``.
        """
        wr = w * r  # (p, n, 2)
        per_bpm = self.layout.per_bpm
        # Offsets enter linearly, so only the columns of M have second derivatives.
        first = self.read_bpms[:, None] * per_bpm
        columns = n_knobs + first + np.arange(self.layout.n_matrix)  # (n, k)
        # v[p, n, j, b] = Σ_a w r_a ∂M_ab/∂p_j
        v = np.einsum("pna,njab->pnjb", wr, self.point_dm)
        cross = np.einsum("pknb,pnjb->knj", results[TRACKED_DK][:, :n_knobs], v)
        knobs = np.arange(n_knobs)
        np.add.at(kk, (knobs[:, None, None], columns[None]), cross)
        np.add.at(kk, (columns[None], knobs[:, None, None]), cross)
        own = np.einsum("pna,njlab,pnb->njl", wr, self.point_d2m, results[TRACKED])
        np.add.at(kk, (columns[:, :, None], columns[:, None, :]), own)
        start_cross = np.einsum("pcnb,pnjb->pcnj", results[TRACKED_DC0], v)
        np.add.at(start, (slice(None), slice(None), columns), start_cross)

    def residual_blocks(
        self,
        blocks: SecondOrderBlocks,
        results: dict[str, np.ndarray],
        weights: dict[str, np.ndarray],
        residuals: dict[str, np.ndarray],
        n_reply_knobs: int,
        n_params: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``Σ w r ∂²(M m)`` of one batch over (knobs, readout): ``(kk, start, start_start)``.

        The knob and start blocks are the engine's (it was sent ``Mᵀ w r``); the readout's
        second derivatives are added here.
        """
        k = n_reply_knobs
        kk = np.zeros((n_params, n_params))
        kk[:k, :k] = blocks.knob_knob
        start = np.zeros((len(blocks.start_start), 4, n_params))
        start[:, :, :k] = blocks.knob_start.transpose(0, 2, 1)
        if self.fitted:
            w, r = self.read_residuals(results, weights, residuals)
            self._add_second_order(kk, start, results, w, r, k)
        return kk, start, blocks.start_start
