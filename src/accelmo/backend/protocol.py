"""What the workers and the parent need from a model backend.

A backend module (``accelmo.backend.<name>``) provides :class:`TrackingEngine` and
:class:`ClosedOrbitEngine` implementations plus the parent-side :func:`open_model` and
:func:`closed_orbit_table`; :func:`accelmo.backend.get_backend` picks it from
``Accelerator.backend``. Only automatic differentiation computes derivatives.
MAD-NG is the production backend, xtrack the reference for other codes; the contract
and the acceptance tests are in ``docs/backends.rst``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    import numpy as np
    import pandas as pd

    from accelmo.fitting.worker import WorkerConfig
    from accelmo.machine.accelerators import Accelerator
    from accelmo.machine.machine_state import MachineState


#: Sequence end marker: the phase advance of its twiss row is the fractional tune.
END_MARKER = "$end"


@dataclass(frozen=True)
class TrackGeometry:
    """The model segment one tracking worker observes and tracks, fixed when its engine is built."""

    start_bpm: str
    end_bpm: str
    #: Marker supplying the start coordinates (kicker, AC dipole); the full ring is tracked.
    initial_condition_marker: str | None = None
    sdir: int = 1
    cycle_marker: str | None = None
    anchor_mode: str | None = None
    anchor_sources: tuple[str, ...] = ()
    #: Turns tracked from each start.
    n_turns: int = 1
    #: Turns from the planned start turn to the turn the start coordinates are read at.
    init_turn_shift: int = 0
    #: Element whose state at its first pass is returned with the end state (start closure).
    closure_marker: str | None = None

    @property
    def init_point(self) -> str:
        """Where the start coordinates are read: the marker, else the first BPM in tracking order."""
        if self.initial_condition_marker is not None:
            return self.initial_condition_marker
        return self.start_bpm if self.sdir > 0 else self.end_bpm

    @property
    def bpm_range(self) -> str:
        """Observed BPM range ``first/last``."""
        return f"{self.start_bpm}/{self.end_bpm}"

    @property
    def tracking_range(self) -> str | None:
        """Tracked range in tracking order; ``None`` tracks the full cycled sequence.

        A marker start tracks the whole ring every turn, since a named range would treat
        elements outside it as drifts.
        """
        if self.initial_condition_marker is not None:
            return None
        if self.sdir < 0:
            return f"{self.end_bpm}/{self.start_bpm}"
        return self.bpm_range

    @property
    def cycle_target(self) -> str:
        """Element the sequence is cycled to before tracking.

        The initial-condition marker or where the measured turn increment starts: the
        tracking end for a backward range, where the start coordinates are taken.
        Validation workers cycle identically or they track a different path.
        """
        init_bpm = self.start_bpm if self.sdir > 0 else self.end_bpm
        return self.cycle_marker or self.initial_condition_marker or init_bpm


@dataclass(frozen=True)
class TrackRequest:
    """What one tracking worker tracks.

    ``turn_offset`` is the turn the start coordinates are read at minus the file's first
    turn (AC-kicker phase, until ``set_turn_offset``) and ``file_index`` the measurement file of every particle.
    """

    geometry: TrackGeometry
    observables: tuple[str, ...]
    batch_size: int
    num_batches: int
    validation: bool
    file_index: int
    turn_offset: int


@dataclass
class SecondOrderBlocks:
    """``Σ_points wr ∂²m`` of one batch, with ``wr`` the weighted residuals sent in.

    ``knob_knob`` is ``(K, K)`` over the engine's knobs (``pt`` last when fitted), summed over the
    particles; ``knob_start`` is ``(P, K, 4)`` and ``start_start`` ``(P, 4, 4)`` per particle.
    """

    knob_knob: np.ndarray
    knob_start: np.ndarray
    start_start: np.ndarray


@dataclass
class TrackResult:
    """One tracked batch.

    ``obs[o]`` is ``(P, N)``; ``d_dk[o]`` is ``(P, K, N)`` with ``K`` the knobs (then
    ``pt`` when the energy is fitted); ``d_dc0[o]`` is ``(P, 4, N)``, the derivatives by
    the start x, px, y, py. Validation engines fill ``obs`` only.

    With a ``closure_marker``, ``closure`` is ``(P, 2, 4)``: x, px, y, py at the marker's
    first pass, then at the end of the track; ``closure_dk`` ``(P, 2, 4, K)`` and
    ``closure_dc0`` ``(P, 2, 4, 4)`` are their derivatives (not from loss-only tracks).
    """

    obs: dict[str, np.ndarray]
    d_dk: dict[str, np.ndarray] | None = None
    d_dc0: dict[str, np.ndarray] | None = None
    n_lost: int = 0
    n_total: int = 0
    closure: np.ndarray | None = None
    closure_dk: np.ndarray | None = None
    closure_dc0: np.ndarray | None = None


@dataclass
class ClosedSolution:
    """Closed orbit (and optics) at the BPMs in model order.

    ``values`` is ``(n_observables, n_bpms)`` and ``jacobian`` ``(n_observables, n_bpms,
    n_knobs)`` (``None`` from a ``jacobian=False`` solve), rows in the requested observable order.
    """

    names: list[str]
    values: np.ndarray
    jacobian: np.ndarray | None


class TrackingEngine(Protocol):
    """Tracks batches of particles with knob (and start-coordinate) derivatives.

    ``knob_names`` are the fitted knobs, ``pt`` last when the energy is fitted.
    """

    knob_names: list[str]
    nbpms: int

    def __init__(
        self,
        config: WorkerConfig,
        plan: TrackRequest,
        init_knobs: Mapping[str, float],
        *,
        worker_id: int,
        logfile: Path | None = None,
    ) -> None:
        """Load the model for ``config`` and prepare to track ``plan`` from ``init_knobs``."""

    def set_knobs(self, knobs: Mapping[str, float]) -> None:
        """Set the fitted knobs (and ``pt`` when the energy is fitted) to ``knobs``."""

    def load_particles(
        self, init_coords: list[list[list[float]]], init_pts: list[list[float]]
    ) -> None:
        """Set the start coordinates and ``pt`` offsets, both indexed ``[batch][particle]``."""

    def set_pts(self, pt: float, first_batch: int, last_batch: int) -> None:
        """Set ``pt`` of every particle in batches ``first..last`` (0-based) to ``pt`` plus its own offset."""

    def set_start_coords(
        self, x: np.ndarray, px: np.ndarray, y: np.ndarray, py: np.ndarray
    ) -> None:
        """Replace the start ``x, px, y, py`` of every particle, in batch order; ``pt`` is kept."""

    def set_turn_offset(self, turn_offset: int) -> None:
        """Set the AC-kicker phase of the next tracks (:attr:`TrackRequest.turn_offset`)."""

    def preflight(self) -> dict[str, int | bool]:
        """One-particle dry run: ``{"observed", "expected", "lost"}``."""

    def track(self, batch: int, *, start_derivatives: bool) -> TrackResult:
        """Track batch ``batch`` (0-based); ``start_derivatives`` also fills ``d_dc0``."""

    def track_plain(self, batch: int) -> TrackResult:
        """Track batch ``batch`` (0-based) at the current knobs and starts, observables and lost count only; the next ``set_knobs`` or ``track`` restores the derivatives."""

    def begin_second_order(self) -> None:
        """Switch to second-order derivatives, keeping the knobs, starts and ``pt``; ``track`` still works."""

    def second_order(
        self, batch: int, weighted_residuals: dict[str, np.ndarray]
    ) -> SecondOrderBlocks:
        """Contract ``weighted_residuals[o]`` ``(P, N)`` with the second derivatives of ``o`` (after ``begin_second_order``)."""

    def close(self) -> None:
        """Release the model."""


class ClosedOrbitEngine(Protocol):
    """Solves the closed orbit with knob derivatives."""

    knob_names: list[str]
    #: ``pt`` is fitted too: its derivative is the Jacobian column after the knobs.
    fit_pt: bool

    def __init__(
        self,
        config: WorkerConfig,
        init_knobs: Mapping[str, float],
        *,
        orbit_coords: Sequence[str],
        worker_id: int,
        logfile: Path | None = None,
        extra_knobs: Sequence[str] | None = None,
        live_variables: Sequence[str] = (),
    ) -> None:
        """Load the model; ``solve`` returns ``orbit_coords`` rows.

        ``extra_knobs`` (calibration fits) are zero-valued knobs after the magnet knobs, and
        ``pt`` is then never fitted. ``live_variables`` are all the names later given to
        ``set_vars``; ``madng`` makes every other value static.
        """

    def set_knobs(self, knobs: Mapping[str, float]) -> None:
        """Set the fitted knobs to ``knobs``."""

    def get_vars(self, names: Sequence[str]) -> dict[str, float]:
        """Current values of the global variables ``names`` (machine state, e.g. corrector kicks)."""

    def set_vars(self, values: Mapping[str, float]) -> None:
        """Set global variables or element attributes (a machine state)."""

    def set_pt(self, pt: float) -> None:
        """Set the momentum offset ``pt`` of the closed-orbit search."""

    def set_warm_start(self, key: str) -> None:
        """Start the next closed-orbit search from the last orbit solved under ``key``."""

    def scale_globals(self, scaled: Sequence[tuple[str, float, float, str]]) -> None:
        """Calibration fits: set each global ``name`` to ``kick * (gain + knob)``, following the knob."""

    def solve(self, observables: Sequence[str], *, jacobian: bool = True) -> ClosedSolution | None:
        """``None`` when the closed orbit is lost.

        ``jacobian=False`` (loss-only evaluation) leaves
        ``ClosedSolution.jacobian`` ``None`` and may skip the derivatives entirely.
        """

    def close(self) -> None:
        """Release the model."""


class OpticsEngine(Protocol):
    """Solves the closed twiss with knob derivatives (``madng`` only)."""

    knob_names: list[str]

    def __init__(
        self,
        config: WorkerConfig,
        init_knobs: Mapping[str, float],
        *,
        optics_names: Sequence[str],
        orbit_coords: Sequence[str] = (),
        logfile: Path | None = None,
        extra_knobs: Sequence[str] | None = None,
        observe: Sequence[str] = (),
        live_variables: Sequence[str] = (),
    ) -> None:
        """Load the model; ``solve`` returns ``optics_names`` and ``orbit_coords`` rows.

        ``observe`` adds rows at elements that are not BPMs; at the sequence end ``$end`` the
        phase advance is the tune. A resonance driving term is asked for by part: ``f1001r``.
        """

    def set_knobs(self, knobs: Mapping[str, float]) -> None:
        """Set the fitted knobs to ``knobs``."""

    def get_vars(self, names: Sequence[str]) -> dict[str, float]:
        """Current values of the global variables ``names``."""

    def set_vars(self, values: Mapping[str, float]) -> None:
        """Set global variables or element attributes."""

    def set_pt(self, pt: float) -> None:
        """Set the momentum offset ``pt``."""

    def scale_globals(self, scaled: Sequence[tuple[str, float, float, str]]) -> None:
        """Set each global ``name`` to ``kick * (gain + knob)``, following the knob."""

    def solve(self, observables: Sequence[str]) -> ClosedSolution | None:
        """``None`` when the closed orbit is lost."""

    def close(self) -> None:
        """Release the model."""


class Model(Protocol):
    """Parent-side model: knob discovery and BPM lists (no derivatives)."""

    knob_names: list[str]
    all_bpms: list[str]
    bpms_in_range: list[str]

    def cycle_to_start(self, marker: str) -> None:
        """Make ``marker`` the first element of the sequence."""

    def recount_bpms(self) -> None:
        """Refresh ``all_bpms`` and ``bpms_in_range`` after a cycle."""

    def apply_initial_model_values(self, values: Mapping[str, float]) -> None:
        """Set knobs and fixed strengths to ``values`` before the fit starts."""

    def knob_values(self) -> np.ndarray:
        """Current values of ``knob_names``, in that order."""

    def close(self) -> None:
        """Release the model."""


class Backend(Protocol):
    """The module ``accelmo.backend.<name>``."""

    TrackingEngine: type[TrackingEngine]
    ClosedOrbitEngine: type[ClosedOrbitEngine]
    OpticsEngine: type[OpticsEngine]
    #: ``TrackingEngine.second_order`` exists (the true uncertainty Hessian).
    SECOND_DERIVATIVES: bool

    def open_model(
        self,
        accelerator: Accelerator,
        *,
        magnet_range: str,
        machine_state: MachineState | None = None,
        b2_errors: Path | None = None,
        bad_bpms: list[str] | None = None,
        debug: bool = False,
        engine_logfile: Path | None = None,
        anchor_mode: str | None = None,
        anchor_markers: Sequence[str] = (),
    ) -> Model:
        """Load ``accelerator``, create its knobs over ``magnet_range`` and return the model.

        ``debug`` is the one debugging switch of every backend: a backend with a process of its
        own (MAD-NG) puts it in debug mode, one without (xtrack) does nothing extra; the Python
        diagnostics follow the log level. ``engine_logfile`` is that process's output file.
        """

    def closed_orbit_table(
        self,
        accelerator: Accelerator,
        magnet_strengths: Mapping[str, float] | None,
        pt: float,
        machine_state: MachineState | None,
        columns: Sequence[str],
    ) -> pd.DataFrame:
        """Closed-orbit ``columns`` at the BPMs for these strengths, ``pt`` and state."""
