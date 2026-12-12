"""Particle tracking worker for multi-turn beam dynamics simulations.

A :class:`TrackingWorker` tracks its particles through its BPM range and returns
the weighted least-squares loss and its knob gradient. Constructed with
``validation=True`` it instead scores held-out turns: no knob parameters, no
gradients, only the loss.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, fields
from functools import partial
from typing import TYPE_CHECKING

import numpy as np

from accelmo.backend.protocol import SecondOrderBlocks, TrackRequest, TrackResult
from accelmo.fitting.bpm_readout import (
    NO_READOUT,
    PLANES,
    ReadoutLayout,
    is_bpm_readout,
    readout_matrices,
    without_bpm_readout,
)
from accelmo.fitting.protocol import (
    Ack,
    GradReply,
    LossReply,
    SetKnobs,
    SetUncertaintyMode,
    TotalChi2,
    UncertaintyProgress,
    UpdateInitCoords,
)
from accelmo.fitting.worker import AbstractWorker
from accelmo.tracking.dispatch.setup import TrackingWorkerConfig
from accelmo.tracking.uncertainty import UncertaintyPart, eliminate_fitted_starts

if TYPE_CHECKING:
    from collections.abc import Callable
    from multiprocessing.connection import Connection

    from accelmo.backend.protocol import TrackingEngine
    from accelmo.config import TrackingDataConfig, TrackingParameters, WorkerRuntime
    from accelmo.fitting.protocol import Command, Evaluate

LOGGER = logging.getLogger(__name__)


@dataclass
class PrecomputedTrackingWeights:
    """Per-observable inverse-variance weights ``1/σ²`` (0 drops a point)."""

    x: np.ndarray
    y: np.ndarray
    px: np.ndarray
    py: np.ndarray


@dataclass
class TrackingData:
    """Reference data for a tracking-loss evaluation.

    Position and momentum comparison arrays use shape
    ``(n_particles, n_data_points, 2)``, with the last axis storing the two
    transverse components for each observable family.

    Reading ids identify one measured grid cell (file, turn, marker) across all
    workers, so the uncertainty propagation can add up every use of the same noisy
    reading -- as an observation or as a start coordinate.
    """

    position_comparisons: np.ndarray  # Shape: (n_particles, n_data_points, 2)
    momentum_comparisons: np.ndarray  # Shape: (n_particles, n_data_points, 2)
    position_variances: np.ndarray  # Shape: (n_particles, n_data_points, 2)
    momentum_variances: np.ndarray  # Shape: (n_particles, n_data_points, 2)
    init_coords: np.ndarray  # Shape: (n_particles, 6)
    init_pts: np.ndarray  # Shape: (n_particles,)
    reading_ids: np.ndarray  # Shape: (n_particles, n_data_points)
    init_reading_ids: np.ndarray  # Shape: (n_particles,)
    init_variances: np.ndarray  # Shape: (n_particles, 4), var of the start x, px, y, py
    #: Start turn minus the file's first turn (AC-kicker phase). Shape: (n_particles,)
    start_turn_offsets: np.ndarray
    precomputed_weights: PrecomputedTrackingWeights | None
    #: The fitted BPM readout parameters; no BPMs when none are fitted.
    readout: ReadoutLayout = NO_READOUT
    #: Index of each point's BPM in ``readout.bpms``, -1 for none. Shape: (n_data_points,)
    point_readout_index: np.ndarray | None = None
    #: Variance of x, px, y, py at the closure marker in the start row (inf: none).
    #: Shape: (n_particles, 4)
    closure_variances: np.ndarray | None = None


class ParticleLostError(Exception):
    """Raised when the backend reports lost particles."""


OBSERVABLE_SPECS: dict[str, tuple[str, int]] = {
    "x": ("position_comparisons", 0),
    "y": ("position_comparisons", 1),
    "px": ("momentum_comparisons", 0),
    "py": ("momentum_comparisons", 1),
}

#: Last digit of a reading id: which number in a (file, turn, marker) grid cell was
#: read. The start coordinates x0, px0, y0, py0 are the readings of their cell.
READING_CODES: dict[str, int] = {"x": 0, "y": 1, "px": 2, "py": 3}
#: Reading codes in the order of the start coordinates, the rows of ``d{o}_dc0``.
START_CODES = np.array([READING_CODES[name] for name in ("x", "px", "y", "py")])


def active_observables(kick_plane: str, include_momentum: bool) -> tuple[str, ...]:
    """Observables a worker of this kick plane compares."""
    if kick_plane == "xy":
        return ("x", "y", "px", "py") if include_momentum else ("x", "y")
    if kick_plane == "x":
        return ("x", "px") if include_momentum else ("x",)
    if kick_plane == "y":
        return ("y", "py") if include_momentum else ("y",)
    raise ValueError(f"Unsupported kick plane {kick_plane!r}")


def _largest_divisor_at_most(value: int, limit: int) -> int:
    """Return the largest positive divisor of ``value`` not exceeding ``limit``."""
    if value <= 0:
        return 0
    for candidate in range(min(value, limit), 0, -1):
        if value % candidate == 0:
            return candidate
    return 1


def join_particles(results: list[TrackResult]) -> TrackResult:
    """One result over the particles of ``results``; the lost counts add up."""
    joined = {}
    for field in fields(TrackResult):
        values = [getattr(r, field.name) for r in results]
        if field.name in ("n_lost", "n_total"):
            joined[field.name] = sum(values)
        elif values[0] is None:
            joined[field.name] = None
        elif isinstance(values[0], dict):
            joined[field.name] = {k: np.concatenate([v[k] for v in values]) for k in values[0]}
        else:
            joined[field.name] = np.concatenate(values)
    return TrackResult(**joined)


class TrackingWorker(AbstractWorker[TrackingData, TrackingWorkerConfig]):
    """Worker for particle tracking simulations.

    Tracks every particle of a batch through the worker's range, compares the
    observed positions (and, with ``TrackingDataConfig.optimise_momenta``, momenta)
    with the measurement, and returns the loss and its knob gradient from the
    differential-algebra map.
    """

    engine: TrackingEngine

    def __init__(
        self,
        conn: Connection,
        worker_id: int,
        data: TrackingData,
        config: TrackingWorkerConfig,
        runtime: WorkerRuntime,
        tracking_data: TrackingDataConfig,
        parameters: TrackingParameters,
        validation: bool = False,
    ) -> None:
        self.validation = validation
        self.tracking_data = tracking_data
        self.parameters = parameters
        super().__init__(conn, worker_id, data, config, runtime)

    def prepare_data(self, data: TrackingData) -> None:
        """Split the measurement and start coordinates into batches."""
        self.observables = active_observables(
            self.config.kick_plane, self.tracking_data.optimise_momenta
        )
        n_init = len(data.init_coords)
        if self.validation:
            # Every batch has one fixed ``batch_size``, so a divisor batch count keeps
            # every held-out turn.
            num_batches = _largest_divisor_at_most(n_init, self.tracking_data.num_batches)
        else:
            num_batches = min(self.tracking_data.num_batches, n_init)
        if num_batches <= 0:
            raise ValueError(f"Worker {self.worker_id}: No initial coordinates available")
        LOGGER.debug(
            f"Worker {self.worker_id}: Processing {n_init} particles in {num_batches} batches"
        )

        init_coords = data.init_coords
        if np.isnan(init_coords).any():
            raise ValueError(f"Worker {self.worker_id}: NaNs found in initial coordinates")
        if data.precomputed_weights is None:
            raise ValueError("Precomputed weights must be provided for TrackingWorker")

        self.comparisons: dict[str, list[np.ndarray]] = {}
        self.weights: dict[str, list[np.ndarray]] = {}
        for observable in self.observables:
            source_attr, plane_idx = OBSERVABLE_SPECS[observable]
            values = getattr(data, source_attr)[:n_init][:, :, plane_idx]
            weights = getattr(data.precomputed_weights, observable)[:n_init]
            self.comparisons[observable] = np.array_split(values, num_batches)
            self.weights[observable] = np.array_split(weights, num_batches)
        self._prepare_readout(data)

        # Flat copy kept in sync with the engine by per-epoch start-coordinate updates.
        self._init_coords_np = np.ascontiguousarray(init_coords, dtype=np.float64)
        self.init_coords = [batch.tolist() for batch in np.array_split(init_coords, num_batches)]
        self.init_pts = [batch.tolist() for batch in np.array_split(data.init_pts, num_batches)]
        self.batch_size = len(self.init_coords[0])
        self.num_batches = num_batches
        self.turn_offsets = data.start_turn_offsets[:n_init].tolist()
        # Reading ids carry the file index in their high 32 bits; a worker holds one file.
        self.file_index = int(data.init_reading_ids[0] >> 32)

        self.uncertainty_hessians = (self.parameters.uncertainty_hessian,)

        if not self.validation:
            self._prepare_uncertainty_batches(data, n_init, num_batches)

    def _prepare_readout(self, data: TrackingData) -> None:
        """Readout bookkeeping: names in reply order, parameters and each point's BPM."""
        self.readout = data.readout
        self.fit_readout = bool(self.readout.bpms)
        self.readout_params = np.zeros((len(self.readout.bpms), self.readout.per_bpm))
        #: What the engine tracks: a roll mixes the planes, so both are tracked.
        self.tracked = tuple(self.observables)
        if self.readout.rolls:
            self.tracked += tuple(o for o in PLANES if o not in self.observables)
        if self.fit_readout:
            index = np.asarray(data.point_readout_index)
            self.read_points = np.flatnonzero(index >= 0)
            self.read_bpms = index[self.read_points]
            self._readout_matrices()

    def _readout_matrices(self) -> None:
        m, dm, d2m = readout_matrices(self.readout_params)
        self.point_m, self.point_dm, self.point_d2m = (a[self.read_bpms] for a in (m, dm, d2m))

    def _update_readout(self, knobs: dict[str, float]) -> None:
        if not self.fit_readout or not any(is_bpm_readout(name) for name in knobs):
            return
        current = dict(zip(self.readout.names, self.readout_params.ravel(), strict=True))
        self.readout_params = self.readout.params({**current, **knobs})
        self._readout_matrices()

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

    def _apply_readout(
        self, results: dict[str, np.ndarray], *, readout_columns: bool = False
    ) -> dict[str, np.ndarray]:
        """Turn tracked positions into BPM readings ``M m`` (:mod:`accelmo.fitting.bpm_readout`).

        The knob and start derivatives map through ``M`` too. The tracked ``m`` and its
        derivatives at the read points are kept under ``tracked*`` keys for the readout sums
        and the second-order blocks. ``readout_columns`` appends ``∂M/∂p m`` to the knob
        Jacobian (knobs first, then the readout), for the uncertainty and the LM fit.
        """
        if not self.fit_readout:
            return results
        compared = [o for o in PLANES if o in self.observables]
        m = self._positions(results, "{o}")
        results["tracked"] = m
        for key, name in (("d{o}_dk", "tracked_dk"), ("d{o}_dc0", "tracked_dc0")):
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
        reading = np.einsum("nab,pnb->pna", self.point_m, m)
        for a, o in enumerate(PLANES):
            if o in compared:
                out = results[o].copy()
                out[:, self.read_points] = reading[..., a]
                results[o] = out
        if not readout_columns or "tracked_dk" not in results:
            return results
        columns = self._readout_derivatives(m)  # (particles, read points, k, 2)
        rows = self.read_bpms[:, None] * self.readout.per_bpm + np.arange(self.readout.per_bpm)
        for observable in self.observables:
            key = self._gradient_key(observable)
            n_particles, _, n_points = results[key].shape
            extra = np.zeros((n_particles, self.readout.size, n_points))
            if observable in PLANES:
                a = PLANES.index(observable)
                extra[:, rows, self.read_points[:, None]] = columns[..., a]
            results[key] = np.concatenate([results[key], extra], axis=1)
        return results

    def _readout_derivatives(self, m: np.ndarray) -> np.ndarray:
        """``∂(M m)/∂p`` at each read point: ``(particles, read points, k, 2)``."""
        return np.einsum("njab,pnb->pnja", self.point_dm, m)

    def _read_residuals(
        self, results: dict[str, np.ndarray], batch: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Weights and residuals of x and y at the read points, ``(particles, read points, 2)``.

        A plane this worker does not compare has zero weight.
        """
        weights = self._batch_weights(batch)
        residuals = self._residuals(results, batch)
        shape = results["tracked"].shape
        w, r = np.zeros(shape), np.zeros(shape)
        for a, o in enumerate(PLANES):
            if o in self.observables:
                w[..., a] = weights[o][:, self.read_points]
                r[..., a] = residuals[o][:, self.read_points]
        return w, r

    def _readout_sums(self, results: dict[str, np.ndarray], batch: int) -> np.ndarray:
        """Per BPM ``Jᵀ W r`` and ``Jᵀ W J`` of the readout parameters over this batch.

        Shape ``(n_bpms, k, 1 + k)``: column 0 the gradient half, the rest the normal block.
        Summed over every worker they give a Gauss-Newton step of each BPM's parameters
        at the current magnets (exact for the gains, which enter linearly).
        """
        w, r = self._read_residuals(results, batch)
        c = self._readout_derivatives(results["tracked"])  # (p, n, k, 2)
        grad = np.einsum("pna,pna,pnja->nj", w, r, c)
        normal = np.einsum("pna,pnja,pnla->njl", w, c, c)
        k = self.readout.per_bpm
        sums = np.zeros((len(self.readout.bpms), k, 1 + k))
        np.add.at(sums, self.read_bpms, np.concatenate([grad[..., None], normal], -1))
        return sums

    def _prepare_uncertainty_batches(
        self, data: TrackingData, n_init: int, num_batches: int
    ) -> None:
        """Split reading ids and variances like the comparisons, for the uncertainty part."""
        self.variances = {}
        for observable in self.observables:
            source_attr, plane_idx = OBSERVABLE_SPECS[observable]
            variances = getattr(data, source_attr.replace("comparisons", "variances"))
            self.variances[observable] = np.array_split(
                variances[:n_init, :, plane_idx], num_batches
            )
        self.reading_ids = np.array_split(data.reading_ids[:n_init], num_batches)
        self.init_reading_ids = np.array_split(data.init_reading_ids[:n_init], num_batches)
        self.init_variances = np.array_split(data.init_variances[:n_init], num_batches)

    def on_start(self, knobs: dict[str, float]) -> None:
        """Build the tracking engine, load the particles and check the observation geometry."""
        self._update_readout(knobs)
        init_knobs = without_bpm_readout(knobs)
        #: AC-kicker phase of every window, when each needs its own track; else empty.
        self.windows: list[int] = []
        turn_offset = 0
        if self.config.accelerator.has_ac_kickers:
            turn_offset = self.turn_offsets[0]
            if len(set(self.turn_offsets)) > 1:
                if self.num_batches != 1:
                    raise ValueError(f"Worker {self.worker_id}: several windows need num_batches=1")
                self.windows = self.turn_offsets
        coords, pts = self.init_coords, self.init_pts
        if self.windows:
            coords, pts = [[c] for c in coords[0]], [[p] for p in pts[0]]
        self.engine_batches = len(coords)
        plan = TrackRequest(
            geometry=self.config.geometry,
            observables=self.tracked,
            batch_size=len(coords[0]),
            num_batches=self.engine_batches,
            validation=self.validation,
            file_index=self.file_index,
            turn_offset=turn_offset,
        )
        self.engine = self.backend.TrackingEngine(
            self.config, plan, init_knobs, worker_id=self.worker_id, logfile=self.engine_logfile
        )
        knob_names = set(self.engine.knob_names)
        # Non-optimised pt is not an element strength: a fixed tracking scalar.
        self.fixed_pt = float(init_knobs.get("pt", 0.0)) if "pt" not in knob_names else 0.0
        # Replies carry one gradient entry per fitted knob (not the fixed model values).
        self.n_reply_knobs = len(knob_names)
        self.engine.load_particles(coords, pts)
        self.run_preflight_check()
        LOGGER.debug(
            f"Worker {self.worker_id}: Ready for computation with {self.engine.nbpms} BPMs"
        )

    def run_preflight_check(self) -> None:
        """Validate the observation geometry once with a single-particle dry run.

        Tracks one particle through the configured range and turns and confirms the
        engine observes exactly ``nbpms * n_turns`` points, the size every real
        run fills. A mis-scoped observe/range (e.g. an off-plane BPM left observed
        outside the range) then fails here with a clear message instead of deep in
        the optimisation loop.
        """
        report = self.engine.preflight()
        if report.get("lost"):
            # A lost particle is handled the same way at runtime (the epoch is
            # rejected); a truncated track gives a misleading observation count.
            LOGGER.warning(
                "Worker %d: preflight particle lost; skipping observation-count check "
                "(range=%s sdir=%d)",
                self.worker_id,
                self.config.geometry.tracking_range,
                self.config.geometry.sdir,
            )
            return
        observed = int(report["observed"])
        expected = int(report["expected"])
        if observed != expected:
            raise ValueError(
                f"Worker {self.worker_id}: preflight observed {observed} BPM points per run "
                f"but the result vectors hold {expected} (nbpms={self.engine.nbpms} x n_turns). "
                f"An observe/range mismatch would overflow tracking; check the observe "
                f"pattern and bad_bpms for plane {self.config.kick_plane!r} "
                f"(range={self.config.geometry.tracking_range!r}, sdir={self.config.geometry.sdir})."
            )
        LOGGER.debug(
            "Worker %d: preflight OK (%d observed == %d allocated)",
            self.worker_id,
            observed,
            expected,
        )

    # ------------------------------------------------------------------
    # Tracking
    # ------------------------------------------------------------------

    def _run_tracking_batch(
        self,
        knob_updates: dict[str, float],
        batch: int,
        *,
        readout_columns: bool = False,
        plain: bool = False,
    ) -> dict[str, np.ndarray]:
        """Track one batch at ``knob_updates`` and return all outputs.

        ``readout_columns`` appends the readout derivatives to the knob Jacobian
        (see :meth:`_apply_readout`). ``plain`` tracks without derivatives (the loss alone).
        """
        machine_pt = knob_updates.get("pt", self.fixed_pt)
        self._update_readout(knob_updates)
        self.engine.set_knobs(knob_updates)
        first, last = (0, self.engine_batches - 1) if self.windows else (batch, batch)
        self.engine.set_pts(machine_pt, first, last)
        if plain:
            return self._results(self._track(self.engine.track_plain, batch), plain=True)
        start_derivatives = self.parameters.start_derivatives and not self.validation
        track = partial(self.engine.track, start_derivatives=start_derivatives)
        return self._results(self._track(track, batch), readout_columns=readout_columns)

    def _track(self, track: Callable[[int], TrackResult], batch: int) -> TrackResult:
        """``track`` of one batch; several windows are tracked one by one and joined."""
        if not self.windows:
            return track(batch)
        results = []
        for window, turn_offset in enumerate(self.windows):
            self.engine.set_turn_offset(turn_offset)
            results.append(track(window))
        return join_particles(results)

    def _second_order(self, batch: int, weighted: dict[str, np.ndarray]) -> SecondOrderBlocks:
        """``second_order`` of one batch, summed and joined over its windows."""
        if not self.windows:
            return self.engine.second_order(batch, weighted)
        blocks = []
        for window, turn_offset in enumerate(self.windows):
            self.engine.set_turn_offset(turn_offset)
            terms = {o: values[window : window + 1] for o, values in weighted.items()}
            blocks.append(self.engine.second_order(window, terms))
        return SecondOrderBlocks(
            sum(b.knob_knob for b in blocks),
            np.concatenate([b.knob_start for b in blocks]),
            np.concatenate([b.start_start for b in blocks]),
        )

    def _results(
        self, result: TrackResult, *, readout_columns: bool = False, plain: bool = False
    ) -> dict[str, np.ndarray]:
        """Flatten a :class:`TrackResult` into ``{o, d{o}_dk, d{o}_dc0}`` and apply the readout.

        A validation worker gets the observables alone. Lost particles raise
        :class:`ParticleLostError`.
        """
        results: dict[str, np.ndarray] = dict(result.obs)
        if self.validation:
            return self._apply_readout(results)
        for key in ("closure", "closure_dk", "closure_dc0"):
            if (value := getattr(result, key)) is not None:
                results[key] = value
        if not plain:
            if result.d_dk is None:
                raise ValueError(
                    f"Worker {self.worker_id}: the engine returned no knob derivatives"
                )
            for observable in self.tracked:
                results[self._gradient_key(observable)] = result.d_dk[observable]
            if result.d_dc0 is not None:
                for observable in self.tracked:
                    results[f"d{observable}_dc0"] = result.d_dc0[observable]
        if result.n_lost > 0:
            pct = 100.0 * result.n_lost / result.n_total
            raise ParticleLostError(
                f"Worker {self.worker_id}: {result.n_lost}/{result.n_total} particles lost "
                f"({pct:.1f}%) during tracking"
            )
        return self._apply_readout(results, readout_columns=readout_columns)

    @staticmethod
    def _gradient_key(observable: str) -> str:
        """Return the gradient result key for an observable."""
        return f"d{observable}_dk"

    def _batch_weights(self, batch: int) -> dict[str, np.ndarray]:
        """Return the weights of one batch for each observable."""
        return {observable: self.weights[observable][batch] for observable in self.observables}

    def _residuals(self, results: dict[str, np.ndarray], batch: int) -> dict[str, np.ndarray]:
        """Return residual arrays for the current batch."""
        return {
            observable: results[observable] - self.comparisons[observable][batch]
            for observable in self.observables
        }

    def _compute_loss(self, results: dict[str, np.ndarray], batch: int) -> float:
        """Weighted least-squares loss of one batch."""
        weights = self._batch_weights(batch)
        residuals = self._residuals(results, batch)
        return float(
            sum(
                np.sum(weights[observable] * residuals[observable] ** 2)
                for observable in self.observables
            )
        )

    def _compute_loss_and_gradients(
        self, results: dict[str, np.ndarray], batch: int
    ) -> tuple[np.ndarray, float]:
        """Weighted least-squares loss and its knob gradient for one batch."""
        weights = self._batch_weights(batch)
        residuals = self._residuals(results, batch)
        gradient_shape = results[self._gradient_key(self.observables[0])].shape[1]
        grad = np.zeros(gradient_shape, dtype=np.float64)
        for observable in self.observables:
            grad += np.einsum(
                "pkm,pm->k",
                results[self._gradient_key(observable)],
                weights[observable] * residuals[observable],
            )
        return 2.0 * grad, self._compute_loss(results, batch)

    def _gauss_newton(self, results: dict[str, np.ndarray], batch: int) -> np.ndarray:
        """The normal matrix ``JᵀWJ`` of one batch."""
        weights = self._batch_weights(batch)
        terms = []
        for observable in self.observables:
            jacobian = results[self._gradient_key(observable)]  # (particles, knobs, points)
            terms.append(
                np.einsum("pkm,pjm->kj", jacobian * weights[observable][:, None, :], jacobian)
            )
        return np.sum(terms, axis=0)

    def _start_blocks(self, results: dict[str, np.ndarray], batch: int) -> dict[str, np.ndarray]:
        """Gradient and Gauss-Newton blocks of the batch's start coordinates (x, px, y, py).

        ``grad`` (particles, 4), ``knob_start`` (knobs, particles, 4) and ``start_start``
        (particles, 4, 4): one particle's start only moves its own track. ``start`` holds
        the current start coordinates.
        """
        weights = self._batch_weights(batch)
        residuals = self._residuals(results, batch)
        n_particles, n_knobs = residuals[self.observables[0]].shape[0], self.n_uncertainty_params
        grad = np.zeros((n_particles, 4))
        knob_start = np.zeros((n_knobs, n_particles, 4))
        start_start = np.zeros((n_particles, 4, 4))
        for observable in self.observables:
            dstart = results[f"d{observable}_dc0"]  # (particles, 4, points)
            weighted = dstart * weights[observable][:, None, :]
            grad += np.einsum("pcm,pm->pc", weighted, residuals[observable])
            knob_start += np.einsum(
                "pkm,pcm->kpc", results[self._gradient_key(observable)], weighted
            )
            start_start += np.einsum("pcm,pdm->pcd", weighted, dstart)
        first = sum(len(b) for b in self.init_coords[:batch])
        return {
            "grad": 2.0 * grad,
            "knob_start": 2.0 * knob_start,
            "start_start": 2.0 * start_start,
            "start": self._init_coords_np[first : first + n_particles, :4].copy(),
        }

    def evaluate(self, message: Evaluate) -> GradReply:
        """Chi-square of one batch and its gradient (and Gauss-Newton blocks with ``curvature``)."""
        if self.validation:
            raise ValueError(
                f"Worker {self.worker_id}: validation workers do not evaluate gradients"
            )
        full = message.curvature or message.loss_only
        n_cols = self.n_uncertainty_params if full else self.n_reply_knobs
        zeros = np.zeros(n_cols)
        zero_curvature = np.zeros((n_cols, n_cols)) if message.curvature else None
        batch = int(message.batch)
        try:
            results = self._run_tracking_batch(
                message.knobs,
                batch,
                readout_columns=bool(message.curvature),
                plain=message.loss_only,
            )
            if message.loss_only:
                return GradReply(
                    self.worker_id,
                    self._compute_loss(results, batch),
                    zeros,
                    extra=self._closure_extra(results, n_cols, derivatives=False),
                )
        except ParticleLostError as exc:
            LOGGER.warning(
                "Worker %d: %s — sending zero contribution; epoch update will be rejected",
                self.worker_id,
                exc,
            )
            # NaN loss signals the aggregator to reject this epoch's knob updates.
            return GradReply(self.worker_id, float("nan"), zeros, zero_curvature)
        grad, loss = self._compute_loss_and_gradients(results, batch)
        if message.curvature:
            normal = self._gauss_newton(results, batch)
            extra = (
                self._start_blocks(results, batch) if self.parameters.start_derivatives else None
            )
            if closure := self._closure_extra(results, n_cols, derivatives=True):
                extra = {**(extra or {}), **closure}
            return GradReply(self.worker_id, loss, grad, normal, extra)
        return GradReply(
            self.worker_id,
            loss,
            grad,
            extra=self._readout_sums(results, batch) if self.fit_readout else None,
        )

    @staticmethod
    def _closure_extra(
        results: dict[str, np.ndarray], n_cols: int, *, derivatives: bool
    ) -> dict[str, np.ndarray] | None:
        """The closure states (and derivatives, knob columns padded to ``n_cols``); none without."""
        if "closure" not in results:
            return None
        extra = {"closure": results["closure"]}
        if derivatives:
            dk = results["closure_dk"]
            padded = np.zeros((*dk.shape[:-1], n_cols))
            padded[..., : dk.shape[-1]] = dk
            extra |= {"closure_dk": padded, "closure_dc0": results["closure_dc0"]}
        return extra

    def total_chi2(self, knobs: dict[str, float]) -> float:
        """Chi-square of every batch at ``knobs``."""
        return sum(
            self._compute_loss(self._run_tracking_batch(knobs, batch), batch)
            for batch in range(self.num_batches)
        )

    # ------------------------------------------------------------------
    # Commands
    # ------------------------------------------------------------------

    def handle_command(self, command: Command) -> Ack | LossReply:
        """Answer a validation, diagnose, knob or start-coordinate command."""
        match command:
            case TotalChi2(knobs):
                return LossReply(self.worker_id, self.total_chi2(knobs))
            case SetKnobs(knobs):
                self._update_readout(knobs)
                self.engine.set_knobs(knobs)
                self.engine.set_pts(knobs.get("pt", self.fixed_pt), 0, self.engine_batches - 1)
            case UpdateInitCoords(coords):
                self._send_init_condition_update(
                    *(np.asarray(coords[:, [i]], dtype=np.float64) for i in range(4))
                )
            case SetUncertaintyMode(hessians):
                self.uncertainty_hessians = hessians
            case _:
                return super().handle_command(command)
        return Ack(self.worker_id)

    def replay_state(self) -> None:
        """Push the current start coordinates to a rebuilt engine."""
        self.engine.set_start_coords(*(self._init_coords_np[:, [i]] for i in range(4)))

    def _send_init_condition_update(
        self,
        new_x: np.ndarray,
        new_px: np.ndarray,
        new_y: np.ndarray,
        new_py: np.ndarray,
    ) -> None:
        """Move every particle's start x, px, y, py.

        The positions are updated alongside the momenta because a launch point that
        sits on a closed orbit moves when the lattice does: freeing the magnets that
        shape that orbit while holding the start x/y fixed would launch the particle
        off the orbit the fitted knobs define. A caller that only re-derives momenta
        passes the current positions back unchanged.
        """
        self.engine.set_start_coords(new_x, new_px, new_y, new_py)
        self._init_coords_np[:, 0] = new_x.ravel()
        self._init_coords_np[:, 1] = new_px.ravel()
        self._init_coords_np[:, 2] = new_y.ravel()
        self._init_coords_np[:, 3] = new_py.ravel()

    # ------------------------------------------------------------------
    # Uncertainty propagation
    # ------------------------------------------------------------------

    def on_stop(self, failed: bool) -> None:
        """A training worker answers :class:`Stop` with its uncertainty part.

        A failed worker has already sent its :class:`ErrorReply` and sends nothing more.
        """
        if self.validation or failed:
            return
        LOGGER.debug(
            f"Worker {self.worker_id}: Propagating uncertainty {self.uncertainty_hessians}"
        )
        try:
            self.send_reply(self._compute_uncertainty_parts(self.n_uncertainty_params))
        except Exception as exc:  # noqa: BLE001
            self.send_error_payload(exc, phase="uncertainty")

    @property
    def n_uncertainty_params(self) -> int:
        """The magnet knobs, then every readout parameter: the uncertainty covers both."""
        return self.n_reply_knobs + self.readout.size

    def _second_order_blocks(self) -> list[SecondOrderBlocks]:
        """Per batch ``Σ w r ∂²m`` at the loaded knobs, from MAD-NG's second-order TPSA.

        ``r`` comes from a first-order track; the engine then switches to second order for good,
        and its ``track`` keeps returning the first derivatives. A reading is ``M m``, so the
        engine gets ``Mᵀ (w r)`` for every tracked plane.
        """
        weighted = []
        for batch in range(self.num_batches):
            track = partial(self.engine.track, start_derivatives=False)
            results = self._results(self._track(track, batch))
            weights, residuals = self._batch_weights(batch), self._residuals(results, batch)
            terms = {o: weights[o] * residuals[o] for o in self.observables}
            terms.update({o: np.zeros_like(results[o]) for o in self.tracked if o not in terms})
            if self.fit_readout:
                w, r = self._read_residuals(results, batch)
                back = np.einsum("nab,pna->pnb", self.point_m, w * r)
                for b, o in enumerate(PLANES):
                    if o in terms:
                        terms[o][:, self.read_points] = back[..., b]
            weighted.append(terms)
        self.engine.begin_second_order()
        blocks = []
        for batch in range(self.num_batches):
            blocks.append(self._second_order(batch, weighted[batch]))
            self.send_reply(UncertaintyProgress(self.worker_id))
        return blocks

    def _residual_blocks(
        self, blocks: SecondOrderBlocks, results: dict[str, np.ndarray], batch: int, n_knobs: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``Σ w r ∂²(M m)`` of one batch over (knobs, readout): ``(kk, start, start_start)``.

        The knob and start blocks are MAD-NG's (it was sent ``Mᵀ w r``). The readout's mixed
        derivatives are ``∂M/∂p ∂m/∂k`` and ``∂M/∂p ∂m/∂c0``; its own block is ``∂²M/∂p∂q m``.
        """
        k = self.n_reply_knobs
        kk = np.zeros((n_knobs, n_knobs))
        kk[:k, :k] = blocks.knob_knob
        start = np.zeros((len(blocks.start_start), 4, n_knobs))
        start[:, :, :k] = blocks.knob_start.transpose(0, 2, 1)
        if not self.fit_readout:
            return kk, start, blocks.start_start
        w, r = self._read_residuals(results, batch)
        wr = w * r  # (p, n, 2)
        per_bpm = self.readout.per_bpm
        columns = k + self.read_bpms[:, None] * per_bpm + np.arange(per_bpm)  # (n, k)
        # v[p, n, j, b] = Σ_a w r_a ∂M_ab/∂p_j
        v = np.einsum("pna,njab->pnjb", wr, self.point_dm)
        cross = np.einsum("pknb,pnjb->knj", results["tracked_dk"][:, :k], v)
        knobs = np.arange(k)
        np.add.at(kk, (knobs[:, None, None], columns[None]), cross)
        np.add.at(kk, (columns[None], knobs[:, None, None]), cross)
        own = np.einsum("pna,njlab,pnb->njl", wr, self.point_d2m, results["tracked"])
        np.add.at(kk, (columns[:, :, None], columns[:, None, :]), own)
        start_cross = np.einsum("pcnb,pnjb->pcnj", results["tracked_dc0"], v)
        np.add.at(start, (slice(None), slice(None), columns), start_cross)
        return kk, start, blocks.start_start

    def _compute_uncertainty_parts(self, n_knobs: int) -> dict[str, UncertaintyPart]:
        """This worker's uncertainty part for each requested Hessian; one second-order pass serves all."""
        hessians = self.uncertainty_hessians
        # Gauss-Newton first: the second-order pass switches the engine to order-2 maps for good.
        parts = {}
        if "gauss_newton" in hessians:
            parts["gauss_newton"] = self._compute_uncertainty_part(n_knobs, None)
        if "true" in hessians:
            parts["true"] = self._compute_uncertainty_part(n_knobs, self._second_order_blocks())
        return {hessian: parts[hessian] for hessian in hessians}

    def _compute_uncertainty_part(
        self, n_knobs: int, second_order: list[SecondOrderBlocks] | None
    ) -> UncertaintyPart:
        """Track every batch at the loaded knobs and return this worker's uncertainty part.

        ``second_order`` (the true Hessian's residual term) is ``None`` for Gauss-Newton.

        With ``r = m − y`` and loss weights ``w = 1/σ²`` (masked):
        ``A = Σ w J Jᵀ``; an observed reading moves the gradient by ``−w J``; a start
        coordinate by ``Σ_n w J ∂m/∂c0``. :func:`merge_uncertainty_parts` adds these
        over every worker using the same reading. Only rows that can carry noise are
        built: observations with a non-zero weight and starts with a finite variance.

        With ``fit_start_coords`` each particle's start is a fit parameter: its direction is
        projected out (``J → J − A_ks A_ss⁻¹ ∂m/∂c0`` per particle, ``A`` its Schur complement)
        and the measured start variances do not enter.
        """
        fit_starts = self.parameters.fit_start_coords
        normal = np.zeros((n_knobs, n_knobs))
        ids, sensitivities, variances = [], [], []
        for batch in range(self.num_batches):
            track = partial(self.engine.track, start_derivatives=True)
            results = self._results(self._track(track, batch), readout_columns=True)
            weights = self._batch_weights(batch)
            residuals = self._residuals(results, batch)
            n_particles = len(self.init_reading_ids[batch])
            start = np.zeros((n_particles, 4, n_knobs))
            start_start = np.zeros((n_particles, 4, 4))
            terms = []
            for observable in self.observables:
                jacobian = results[self._gradient_key(observable)]  # (particles, knobs, points)
                d_dc0 = results[f"d{observable}_dc0"]  # (particles, 4, points)
                weight = weights[observable]  # (particles, points)
                start += np.einsum("pkn,pcn->pck", jacobian * weight[:, None, :], d_dc0)
                start_start += np.einsum("pcn,pdn->pcd", d_dc0 * weight[:, None, :], d_dc0)
                terms.append((observable, jacobian, d_dc0, weight, residuals[observable]))
            if second_order is not None:
                extra_knobs, extra_start, extra_start_start = self._residual_blocks(
                    second_order[batch], results, batch, n_knobs
                )
                normal += extra_knobs
                start += extra_start
                start_start += extra_start_start
            for _, jacobian, _, weight, _ in terms:
                normal += np.einsum("pkn,pjn->kj", jacobian * weight[:, None, :], jacobian)
            if fit_starts:
                normal, projection = eliminate_fitted_starts(normal, start, start_start)
            for observable, jacobian, d_dc0, weight, _ in terms:
                if fit_starts:
                    jacobian = jacobian - np.einsum("pkc,pcn->pkn", projection, d_dc0)
                weighted = jacobian * weight[:, None, :]
                noisy = weight != 0.0
                ids.append(self.reading_ids[batch][noisy] * 4 + READING_CODES[observable])
                sensitivities.append(-weighted.transpose(0, 2, 1)[noisy])
                variances.append(self.variances[observable][batch][noisy])
            if fit_starts:
                continue
            noisy_start = np.isfinite(self.init_variances[batch])  # (particles, 4)
            ids.append((self.init_reading_ids[batch][:, None] * 4 + START_CODES)[noisy_start])
            sensitivities.append(start[noisy_start])
            variances.append(self.init_variances[batch][noisy_start])

        return UncertaintyPart(
            normal=normal,
            reading_ids=np.concatenate(ids),
            sensitivities=np.concatenate(sensitivities),
            variances=np.concatenate(variances),
        )
