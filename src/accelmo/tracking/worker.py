"""Particle tracking worker for multi-turn beam dynamics simulations.

A :class:`TrackingWorker` tracks its particles through its BPM range and returns
the weighted least-squares loss and its knob gradient. Constructed with
``validation=True`` it instead scores held-out turns: no knob parameters, no
gradients, only the loss.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, fields, replace
from functools import partial
from typing import TYPE_CHECKING

import numpy as np

from accelmo.backend.protocol import SecondOrderBlocks, TrackRequest, TrackResult
from accelmo.fitting.bpm_readout import NO_READOUT, ReadoutLayout, without_bpm_readout
from accelmo.fitting.protocol import (
    Ack,
    ClosureStates,
    LossReply,
    NearReply,
    NearStarts,
    SetKnobs,
    SetUncertaintyMode,
    StartBlocks,
    TotalChi2,
    TrackingReply,
    UpdateInitCoords,
)
from accelmo.fitting.worker import AbstractWorker
from accelmo.tracking.dispatch.setup import TrackingWorkerConfig
from accelmo.tracking.normal_blocks import knob_block, start_blocks
from accelmo.tracking.orbit_errors import orbit_sums
from accelmo.tracking.readout import TrackingReadout
from accelmo.tracking.worker_uncertainty import WorkerUncertainty

if TYPE_CHECKING:
    from collections.abc import Callable
    from multiprocessing.connection import Connection

    from accelmo.backend.protocol import TrackingEngine
    from accelmo.config import TrackingDataConfig, TrackingParameters, WorkerRuntime
    from accelmo.fitting.protocol import Command, Evaluate, OrbitSums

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


def active_observables(kick_plane: str, include_momentum: bool) -> tuple[str, ...]:
    """Observables a worker of this kick plane compares."""
    if kick_plane == "xy":
        return ("x", "y", "px", "py") if include_momentum else ("x", "y")
    if kick_plane == "x":
        return ("x", "px") if include_momentum else ("x",)
    if kick_plane == "y":
        return ("y", "py") if include_momentum else ("y",)
    raise ValueError(f"Unsupported kick plane {kick_plane!r}")


def first_particles(result: TrackResult, count: int) -> TrackResult:
    """``result`` without the repeated particles after its first ``count``.

    A lost repeat is a lost real particle too, so the lost count is only capped.
    """
    kept = {"n_lost": min(result.n_lost, count), "n_total": count}
    for field in fields(TrackResult):
        value = getattr(result, field.name)
        if isinstance(value, dict):
            kept[field.name] = {k: v[:count] for k, v in value.items()}
        elif isinstance(value, np.ndarray):
            kept[field.name] = value[:count]
    return replace(result, **kept)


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
        self.readout = TrackingReadout(data.readout, self.observables, data.point_readout_index)

        # Flat copy kept in sync with the engine by per-epoch start-coordinate updates.
        self._init_coords_np = np.ascontiguousarray(init_coords, dtype=np.float64)
        self.init_coords = [batch.tolist() for batch in np.array_split(init_coords, num_batches)]
        self.init_pts = np.asarray(data.init_pts)
        # The engine tracks batches of one fixed size: short ones repeat their last particle, and
        # the repeats are dropped from every result.
        batch_rows = np.array_split(np.arange(n_init), num_batches)
        self.batch_size = len(batch_rows[0])
        #: Particle of every engine slot, batch after batch.
        self.engine_rows = np.concatenate(
            [np.pad(rows, (0, self.batch_size - len(rows)), mode="edge") for rows in batch_rows]
        )
        self.num_batches = num_batches
        self.turn_offsets = data.start_turn_offsets[:n_init].tolist()
        # Reading ids carry the file index in their high 32 bits; a worker holds one file.
        self.file_index = int(data.init_reading_ids[0] >> 32)

        self.uncertainty_hessians = (self.parameters.uncertainty_hessian,)

        if not self.validation:
            self.uncertainty = WorkerUncertainty(self, data)

    def read_residuals(
        self, results: dict[str, np.ndarray], batch: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """See :meth:`TrackingReadout.read_residuals`."""
        return self.readout.read_residuals(
            results, self.batch_weights(batch), self.residuals(results, batch)
        )

    def on_start(self, knobs: dict[str, float]) -> None:
        """Build the tracking engine, load the particles and check the observation geometry."""
        self.readout.update(knobs)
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
        particles = 1 if self.windows else self.batch_size
        coords, pts = (
            values[self.engine_rows].reshape(-1, particles, *values.shape[1:]).tolist()
            for values in (self._init_coords_np, self.init_pts)
        )
        self.engine_batches = len(coords)
        plan = TrackRequest(
            geometry=self.config.geometry,
            observables=self.readout.tracked,
            batch_size=len(coords[0]),
            num_batches=self.engine_batches,
            validation=self.validation and self.parameters.start_bpms is None,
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

    def on_ready(self) -> None:
        """Tell the parent the engine is built, which frees a slot for the next worker."""
        self.send_reply(Ack(self.worker_id))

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

    def _set_knobs(self, knobs: dict[str, float], first: int, last: int) -> None:
        """Load ``knobs`` into the readout and engine, with their pt for batches ``first`` to ``last``."""
        self.readout.update(knobs)
        self.engine.set_knobs(knobs)
        self.engine.set_pts(knobs.get("pt", self.fixed_pt), first, last)

    def _run_tracking_batch(
        self,
        knob_updates: dict[str, float],
        batch: int,
        *,
        readout_columns: bool = False,
        plain: bool = False,
    ) -> dict[str, np.ndarray]:
        """:meth:`track_batch` at ``knob_updates``; ``plain`` tracks without derivatives."""
        first, last = (0, self.engine_batches - 1) if self.windows else (batch, batch)
        self._set_knobs(knob_updates, first, last)
        if plain:
            return self._results(self._track(self.engine.track_plain, batch), plain=True)
        return self.track_batch(
            batch,
            start_derivatives=self.parameters.start_derivatives and not self.validation,
            readout_columns=readout_columns,
        )

    def track_batch(
        self,
        batch: int,
        *,
        start_derivatives: bool,
        readout_columns: bool = False,
        with_derivatives: bool = False,
    ) -> dict[str, np.ndarray]:
        """Track one batch at the loaded knobs and return all outputs.

        ``readout_columns`` appends the readout derivatives to the knob Jacobian
        (see :meth:`TrackingReadout.apply`).
        """
        track = partial(self.engine.track, start_derivatives=start_derivatives)
        return self._results(
            self._track(track, batch),
            readout_columns=readout_columns,
            with_derivatives=with_derivatives,
        )

    def _track(self, track: Callable[[int], TrackResult], batch: int) -> TrackResult:
        """``track`` of one batch; several windows are tracked one by one and joined."""
        if not self.windows:
            return first_particles(track(batch), len(self.init_coords[batch]))
        results = []
        for window, turn_offset in enumerate(self.windows):
            self.engine.set_turn_offset(turn_offset)
            results.append(track(window))
        return join_particles(results)

    def second_order(self, batch: int, weighted: dict[str, np.ndarray]) -> SecondOrderBlocks:
        """``second_order`` of one batch, summed and joined over its windows."""
        if not self.windows:
            count = len(self.init_coords[batch])
            fill = ((0, self.batch_size - count), (0, 0))  # repeats carry zero residuals
            padded = {o: np.pad(values, fill) for o, values in weighted.items()}
            block = self.engine.second_order(batch, padded)
            return SecondOrderBlocks(
                block.knob_knob, block.knob_start[:count], block.start_start[:count]
            )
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
        self,
        result: TrackResult,
        *,
        readout_columns: bool = False,
        plain: bool = False,
        with_derivatives: bool = False,
    ) -> dict[str, np.ndarray]:
        """Flatten a :class:`TrackResult` into ``{o, d{o}_dk, d{o}_dc0}`` and apply the readout.

        A validation worker gets the observables alone unless ``with_derivatives``. Lost particles raise
        :class:`ParticleLostError`.
        """
        results: dict[str, np.ndarray] = dict(result.obs)
        if self.validation and not with_derivatives:
            return self.readout.apply(results)
        for key in ("closure", "closure_dk", "closure_dc0"):
            if (value := getattr(result, key)) is not None:
                results[key] = value
        if not plain:
            if result.d_dk is None:
                raise ValueError(
                    f"Worker {self.worker_id}: the engine returned no knob derivatives"
                )
            for observable in self.readout.tracked:
                results[f"d{observable}_dk"] = result.d_dk[observable]
            if result.d_dc0 is not None:
                for observable in self.readout.tracked:
                    results[f"d{observable}_dc0"] = result.d_dc0[observable]
        if result.n_lost > 0:
            pct = 100.0 * result.n_lost / result.n_total
            raise ParticleLostError(
                f"Worker {self.worker_id}: {result.n_lost}/{result.n_total} particles lost "
                f"({pct:.1f}%) during tracking"
            )
        return self.readout.apply(results, columns=readout_columns)

    def batch_weights(self, batch: int) -> dict[str, np.ndarray]:
        """Return the weights of one batch for each observable."""
        return {observable: self.weights[observable][batch] for observable in self.observables}

    def residuals(self, results: dict[str, np.ndarray], batch: int) -> dict[str, np.ndarray]:
        """Return residual arrays for the current batch."""
        return {
            observable: results[observable] - self.comparisons[observable][batch]
            for observable in self.observables
        }

    def _compute_loss(self, results: dict[str, np.ndarray], batch: int) -> float:
        """Weighted least-squares loss of one batch."""
        weights = self.batch_weights(batch)
        residuals = self.residuals(results, batch)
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
        weights = self.batch_weights(batch)
        residuals = self.residuals(results, batch)
        gradient_shape = results[f"d{self.observables[0]}_dk"].shape[1]
        grad = np.zeros(gradient_shape, dtype=np.float64)
        for observable in self.observables:
            grad += np.einsum(
                "pkm,pm->k",
                results[f"d{observable}_dk"],
                weights[observable] * residuals[observable],
            )
        return 2.0 * grad, self._compute_loss(results, batch)

    def _gauss_newton(self, results: dict[str, np.ndarray], batch: int) -> np.ndarray:
        """The normal matrix ``JᵀWJ`` of one batch."""
        weights = self.batch_weights(batch)
        return sum(knob_block(results[f"d{o}_dk"], weights[o]) for o in self.observables)

    def _start_blocks(
        self, results: dict[str, np.ndarray], batch: int, *, n_points: int | None = None
    ) -> StartBlocks:
        """Gradient and Gauss-Newton blocks of the batch's start coordinates (x, px, y, py).

        One particle's start only moves its own track. ``n_points`` keeps the first ones only.
        """
        weights = {o: v[:, :n_points] for o, v in self.batch_weights(batch).items()}
        residuals = self.residuals(results, batch)
        n_particles = residuals[self.observables[0]].shape[0]
        grad = np.zeros((n_particles, 4))
        n_knobs = results[f"d{self.observables[0]}_dk"].shape[1]
        knob_start = np.zeros((n_knobs, n_particles, 4))
        start_start = np.zeros((n_particles, 4, 4))
        for o in self.observables:
            dstart = results[f"d{o}_dc0"][..., :n_points]  # (particles, 4, points)
            grad += np.einsum("pcm,pm->pc", dstart, weights[o] * residuals[o][:, :n_points])
            cross, own = start_blocks(results[f"d{o}_dk"][..., :n_points], dstart, weights[o])
            knob_start += cross.transpose(2, 0, 1)
            start_start += own
        first = sum(len(b) for b in self.init_coords[:batch])
        return StartBlocks(
            2.0 * grad,
            2.0 * knob_start,
            2.0 * start_start,
            self._init_coords_np[first : first + n_particles, :4].copy(),
        )

    def near_starts(self, results: dict[str, np.ndarray], batch: int) -> StartBlocks:
        """The start blocks of the first ``start_bpms`` BPMs along every particle's track."""
        return self._start_blocks(results, batch, n_points=self.parameters.start_bpms)

    def evaluate(self, message: Evaluate) -> TrackingReply:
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
                return TrackingReply(
                    self.worker_id,
                    self._compute_loss(results, batch),
                    zeros,
                    closure=self._closure_states(results, n_cols, derivatives=False),
                    orbit=self._orbit_sums(results, batch, derivatives=False)
                    if message.orbit
                    else None,
                )
        except ParticleLostError as exc:
            LOGGER.warning(
                "Worker %d: %s — sending zero contribution; epoch update will be rejected",
                self.worker_id,
                exc,
            )
            # NaN loss signals the aggregator to reject this epoch's knob updates.
            return TrackingReply(self.worker_id, float("nan"), zeros, zero_curvature)
        grad, loss = self._compute_loss_and_gradients(results, batch)
        if message.curvature:
            return TrackingReply(
                self.worker_id,
                loss,
                grad,
                self._gauss_newton(results, batch),
                starts=self._start_blocks(results, batch)
                if self.parameters.start_derivatives
                else None,
                near=self.near_starts(results, batch)
                if self.parameters.start_bpms is not None
                else None,
                closure=self._closure_states(results, n_cols, derivatives=True),
                orbit=self._orbit_sums(results, batch, derivatives=True) if message.orbit else None,
            )
        return TrackingReply(
            self.worker_id,
            loss,
            grad,
            readout_sums=self.readout.sums(results, *self.read_residuals(results, batch))
            if self.readout.fitted
            else None,
        )

    def _orbit_sums(
        self, results: dict[str, np.ndarray], batch: int, *, derivatives: bool
    ) -> OrbitSums:
        """See :func:`~accelmo.tracking.orbit_errors.orbit_sums`."""
        return orbit_sums(
            results,
            self.batch_weights(batch),
            self.residuals(results, batch),
            len(self.config.bpm_names),
            derivatives=derivatives,
        )

    @staticmethod
    def _closure_states(
        results: dict[str, np.ndarray], n_cols: int, *, derivatives: bool
    ) -> ClosureStates | None:
        """The closure states (and derivatives, knob columns padded to ``n_cols``); none without."""
        if "closure" not in results:
            return None
        if not derivatives:
            return ClosureStates(results["closure"])
        dk = results["closure_dk"]
        padded = np.zeros((*dk.shape[:-1], n_cols))
        padded[..., : dk.shape[-1]] = dk
        return ClosureStates(results["closure"], padded, results["closure_dc0"])

    def total_chi2(self, knobs: dict[str, float]) -> float:
        """Chi-square of every batch at ``knobs``."""
        return sum(
            self._compute_loss(self._run_tracking_batch(knobs, batch), batch)
            for batch in range(self.num_batches)
        )

    def _near_batch(self, knobs: dict[str, float], batch: int) -> StartBlocks:
        """:meth:`near_starts` of a held-out batch at ``knobs``."""
        first, last = (0, self.engine_batches - 1) if self.windows else (batch, batch)
        self._set_knobs(knobs, first, last)
        results = self.track_batch(
            batch, start_derivatives=True, readout_columns=True, with_derivatives=True
        )
        return self.near_starts(results, batch)

    # ------------------------------------------------------------------
    # Commands
    # ------------------------------------------------------------------

    def handle_command(self, command: Command) -> Ack | LossReply:
        """Answer a validation, diagnose, knob or start-coordinate command."""
        match command:
            case TotalChi2(knobs):
                return LossReply(self.worker_id, self.total_chi2(knobs))
            case NearStarts(knobs):
                return NearReply(
                    self.worker_id, [self._near_batch(knobs, b) for b in range(self.num_batches)]
                )
            case SetKnobs(knobs):
                self._set_knobs(knobs, 0, self.engine_batches - 1)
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
        self.engine.set_start_coords(
            *(self._init_coords_np[self.engine_rows][:, [i]] for i in range(4))
        )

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
        self.engine.set_start_coords(*(c[self.engine_rows] for c in (new_x, new_px, new_y, new_py)))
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
            self.send_reply(self.uncertainty.parts(self.uncertainty_hessians))
        except Exception as exc:  # noqa: BLE001
            self.send_error_payload(exc, phase="uncertainty")

    @property
    def n_uncertainty_params(self) -> int:
        """The magnet knobs, then every readout parameter: the uncertainty covers both."""
        return self.n_reply_knobs + self.readout.size
