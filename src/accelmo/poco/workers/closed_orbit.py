"""Closed-orbit worker: absolute or reference-subtracted orbit series, and absolute closed-twiss series.

With a :class:`~accelmo.poco.calibration.CalibrationSpec` on its series the worker fits ``M_bpm model(q, kicks *
(1 + g_corrector))`` to the measured orbit changes (``M`` the BPM readout). Every calibrated corrector that is on (a
non-zero ``<kick_prefix><corrector>`` global) in either the series' state or its reference state has its whole kick
scaled by its gain, in both states. A kick that is non-zero only in the baseline (set by neither) gets no gain knob.
The knob dict carries the gains next to the magnet knobs; the engine never sees them.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from accelmo.backend.protocol import END_MARKER
from accelmo.fitting.protocol import GradReply, LossReply, ReferenceReply
from accelmo.fitting.shared_block import SharedBlock, SharedMatrix
from accelmo.fitting.shared_reference import ReferencePublisher, ReferenceReader
from accelmo.fitting.worker import AbstractWorker, WorkerConfig
from accelmo.poco.calibration import (
    add_calibrated,
    calibrated_chi2,
    corrector_gain_knob_name,
    corrector_gain_name,
    mirror_upper,
    observed_planes,
    readout_at,
)
from accelmo.poco.workers.closed_twiss import (
    OBSERVABLE_KINDS,
    ORBIT_COORDS,
    TUNE_PHASE,
    Observable,
    align_observables,
    weighted_chi2,
    weighted_least_squares,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from accelmo.fitting.protocol import Evaluate
    from accelmo.poco.calibration import CalibrationSpec

LOGGER = logging.getLogger(__name__)
CLOSED_ORBIT_OBSERVABLES = ("x", "y")
_NO_MESSAGE = object()  # no reference message received yet in this iteration
SUPPORTED_OBSERVABLES = tuple(OBSERVABLE_KINDS)


@dataclass
class ClosedOrbitMeasurementData:
    """Internal prepared measurement and the model states it compares."""

    observables: list[Observable]
    pt: float = 0.0
    reference_pt: float = 0.0


@dataclass
class ClosedOrbitSeriesData:
    """Internal worker payload for measurements sharing a machine state."""

    bpm_names: list[str]
    measurements: list[ClosedOrbitMeasurementData]
    #: Model globals (quadrupole strengths, corrector kicks, ...) this series is measured at.
    machine_state: dict[str, float] = field(default_factory=dict)
    #: The state the reference orbit is solved at; a relative plane is the change from it to ``machine_state``.
    reference_state: dict[str, float] = field(default_factory=dict)
    absolute_planes: tuple[str, ...] = ()
    #: BPM readout and corrector gains to fit; ``None`` fits magnet knobs alone.
    calibration: CalibrationSpec | None = None
    #: Take the reference orbit from the reference worker (see :mod:`accelmo.fitting.shared_reference`)
    #: instead of solving it here. The worker then expects one reference message per iteration.
    shared_reference: bool = False
    #: This worker only solves and publishes the reference orbits, once per iteration, for every series.
    reference_only: bool = False

    @property
    def needs_reference(self) -> bool:
        """Whether any orbit plane of this series is fitted relative to a reference state."""
        observables = self.measurements[0].observables
        return any(
            o.name in CLOSED_ORBIT_OBSERVABLES and o.name not in self.absolute_planes
            for o in observables
        )


@dataclass
class SeriesState:
    """What a worker keeps for one of its series: the prepared data and its alignment to the model BPMs."""

    #: Position of the series in its worker; part of the closed-orbit warm-start key.
    index: int
    data: ClosedOrbitSeriesData
    #: Observables of every measurement of the series, in the order the rows are evaluated.
    observables: list[Observable]
    measured_index: dict[str, int]
    #: 1 for an orbit plane fitted relative to the reference state, 0 for an absolute one.
    subtract: np.ndarray
    #: Model BPM order the alignments below were made for.
    twiss_bpm_order: list[str] | None = None
    #: Per measurement: ``(observables, targets, weights)`` in model BPM order.
    alignment: list[tuple[list[Observable], Any, Any]] | None = None

    def aligned(self) -> tuple[list[str], list[tuple[list[Observable], Any, Any]]]:
        """The model BPM order and per-measurement ``(observables, targets, weights)``."""
        if self.twiss_bpm_order is None or self.alignment is None:
            raise RuntimeError(f"Series {self.index} is not aligned to the model BPMs yet")
        return self.twiss_bpm_order, self.alignment

    def align(self, twiss_names: list[str], worker_id: int) -> None:
        """Align every measurement's targets and weights to the model BPM order."""
        alignment = []
        for measurement in self.data.measurements:
            alignment.append(
                align_observables(
                    measurement.observables, self.measured_index, twiss_names, worker_id=worker_id
                )
            )
        self.alignment = alignment
        self.twiss_bpm_order = twiss_names


def validate_series(data: ClosedOrbitSeriesData) -> None:
    """Check a series' measurements, observables and planes."""
    if not data.measurements:
        raise ValueError("ClosedOrbitSeriesData needs at least one measurement")
    first = data.measurements[0]
    if not first.observables:
        raise ValueError("A closed-orbit measurement needs at least one observable")

    names = tuple(observable.name for observable in first.observables)
    unsupported = [name for name in names if name not in SUPPORTED_OBSERVABLES]
    if unsupported:
        raise ValueError(f"ClosedOrbitWorker supports {SUPPORTED_OBSERVABLES}, got {unsupported}")
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate closed-orbit observables: {names}")
    for measurement in data.measurements[1:]:
        other = tuple(observable.name for observable in measurement.observables)
        if other != names:
            raise ValueError(
                "Every measurement in a closed-orbit series must use the same "
                f"observable order, got {other} after {names}"
            )

    # Optics are fitted as measured in one twiss, never as a delta against a reference
    # state: such a series takes one measurement and only absolute orbit planes.
    if any(name not in CLOSED_ORBIT_OBSERVABLES for name in names):
        if len(data.measurements) != 1:
            raise ValueError("A closed-twiss series takes exactly one measurement")
        relative = [
            n for n in names if n in CLOSED_ORBIT_OBSERVABLES and n not in data.absolute_planes
        ]
        if relative:
            raise ValueError(f"A closed-twiss series fits orbit planes {relative} only as absolute")
        return

    absolute = tuple(dict.fromkeys(data.absolute_planes))
    unknown = set(absolute) - set(names)
    if unknown:
        raise ValueError(f"Unknown absolute plane(s) {sorted(unknown)}")
    has_relative = any(name not in absolute for name in names)
    has_momentum_signal = any(
        measurement.pt != measurement.reference_pt for measurement in data.measurements
    )
    if (
        data.machine_state == data.reference_state
        and not has_momentum_signal
        and has_relative
        and not absolute
    ):
        raise ValueError(
            "A closed-orbit series needs a machine state that differs from the reference, "
            "a momentum change, or an absolute plane"
        )


class ClosedOrbitWorker(AbstractWorker[list[ClosedOrbitSeriesData], WorkerConfig]):
    """Fit one or more closed-orbit series in one engine.

    Each series is a :class:`ClosedOrbitSeriesData`: its machine state and all its
    measurements. Every measurement keeps its own target, signal momentum and
    reference momentum. The losses, gradients and Hessians of the series are
    summed, so the fit is the one a process per series would give. Repeated model
    states are cached within one series evaluation only.
    """

    def _set_observables(self, observables: list[Observable], pt: float) -> None:
        """The observables the engine evaluates and the momentum it starts at."""
        self.observables = list(observables)
        self.orbit_coords = [obs.name for obs in self.observables if obs.name in ORBIT_COORDS]
        self.optics_names = [obs.name for obs in self.observables if obs.name not in ORBIT_COORDS]
        #: A tune is read as the phase advance at the sequence end, one more row of the engine.
        self.fits_tune = any(name in TUNE_PHASE for name in self.optics_names)
        self.pt = float(pt)

    def _make_engine(self, knobs: dict[str, float]):
        return self.backend.ClosedOrbitEngine(
            self.config,
            knobs,
            optics_names=list(dict.fromkeys(TUNE_PHASE.get(n, n) for n in self.optics_names)),
            orbit_coords=self.orbit_coords,
            worker_id=self.worker_id,
            logfile=self.engine_logfile,
            live_variables=self._live_variables(),
            observe=(END_MARKER,) if self.fits_tune else (),
            # None keeps a fitted pt among the engine knobs; a list (calibration) takes it out
            extra_knobs=None
            if self.spec is None
            else [corrector_gain_knob_name(c) for c in self._correctors],
        )

    def _series_correctors(self) -> list[str]:
        """The calibrated correctors that are on in this worker's series, in gain-column order."""
        if self.spec is None:
            return []
        return list(
            dict.fromkeys(
                corrector
                for series in self.series
                for name, value in (
                    *series.data.machine_state.items(),
                    *series.data.reference_state.items(),
                )
                if (corrector := self.spec.corrector_of(name)) in self.spec.correctors
                and value != 0.0
            )
        )

    def _live_variables(self) -> list[str]:
        """Every name a series of this worker sets after the engine is built."""
        return sorted(
            {
                name
                for series in self.series
                for name in (*series.data.machine_state, *series.data.reference_state)
            }
        )

    def on_start(self, knobs: dict[str, float]) -> None:
        """Build the engine and note whether ``pt`` is a fitted knob (always the last magnet one)."""
        self.engine = self._make_engine(knobs)
        self.n_knobs = len(self.engine.knob_names)
        self.engine.set_pt(self.pt)
        self.fit_pt = self.engine.fit_pt
        #: Magnet knobs, then ``pt`` if fitted; ``n_knobs`` also counts the gain knobs.
        self.n_q = self.n_knobs - len(self._correctors) + int(self.fit_pt)
        #: Length of the parameter vector the fitter sees: ``n_q``, then the calibration's.
        self.n_params = self.n_q + (0 if self.spec is None else len(self.spec.names))

    def _solve(self, observables: list[Observable], *, context: str = ""):
        """``(bpm_names, values, jacobian)`` at the loaded knobs, rows in ``observables`` order.

        ``values`` is ``(n_observables, n_bpms)`` and ``jacobian`` ``(n_observables, n_bpms,
        n_knobs)``; ``None`` when the closed orbit is lost, so the optimiser backtracks.
        """
        names = [obs.name for obs in observables]
        solution = self.engine.solve([TUNE_PHASE.get(name, name) for name in names])
        if solution is None:
            LOGGER.warning(
                "Worker %s: closed orbit not found%s; flagging step for backtrack",
                self.worker_id,
                context,
            )
            return None
        if not self.fits_tune:
            return solution.names, solution.values, solution.jacobian
        values, jacobian = solution.values[:, :-1], solution.jacobian[:, :-1]
        for row, name in enumerate(names):
            if name in TUNE_PHASE:
                values[row] = solution.values[row, -1]
                jacobian[row] = solution.jacobian[row, -1]
        return solution.names[:-1], values, jacobian

    #: The block holding the normal matrix, created on first use and reused every iteration.
    _normal_block: SharedBlock | None = None

    def _normal_matrix(self) -> np.ndarray:
        """This worker's normal matrix, a view of its shared block."""
        n = self.n_params
        if self._normal_block is None:
            self._normal_block = SharedBlock.create(n * n * 8)
        return np.frombuffer(self._normal_block.buf, np.float64, n * n).reshape(n, n)

    def _reply(self, grad: np.ndarray, loss: float) -> GradReply:
        """Chi² reply; the normal matrix ``JᵀWJ`` is the one in :meth:`_normal_matrix`."""
        normal = SharedMatrix(self._normal_block.name, self.n_params)
        return GradReply(self.worker_id, loss, grad, normal)

    def _failure(self):
        """Reply for a lost closed orbit: NaN loss, so the optimiser backtracks."""
        self._normal_matrix()  # a NaN loss leaves it out of the sum
        return self._reply(np.zeros(self.n_params), float("nan"))

    def prepare_data(self, data: list[ClosedOrbitSeriesData]) -> None:
        """Store the measured series of this worker."""
        if not data:
            raise ValueError("A closed-orbit worker needs at least one series")
        self.series: list[SeriesState] = []
        for index, series in enumerate(data):
            first = series.measurements[0]
            if index == 0:
                self._set_observables(first.observables, first.pt)
            names = [o.name for o in first.observables]
            if [n for n in names if n in ORBIT_COORDS] + [
                n for n in names if n not in ORBIT_COORDS
            ] != (self.orbit_coords + self.optics_names):
                raise ValueError(
                    f"Every series in a worker needs the same observables, got {names}"
                )
            self.series.append(
                SeriesState(
                    index=index,
                    data=series,
                    observables=list(first.observables),
                    measured_index={name: i for i, name in enumerate(series.bpm_names)},
                    subtract=np.array(
                        [float(name not in series.absolute_planes) for name in self.orbit_coords],
                        dtype=float,
                    ),
                )
            )
        self.spec = data[0].calibration
        #: The correctors with a gain knob, in Jacobian column order (after the magnet knobs).
        self._correctors = self._series_correctors()
        self.shared_reference = data[0].shared_reference
        self.reference_only = data[0].reference_only
        #: Model values of every global a series state sets, read on first use.
        self._baseline: dict[str, float] = {}
        self._states: dict[str, dict[str, float]] = {}
        self._reference_message: Any = _NO_MESSAGE
        self._publisher: ReferencePublisher | None = None
        self._reference_reader: ReferenceReader | None = None

    # ------------------------------------------------------------------
    # Machine states
    # ------------------------------------------------------------------

    @contextmanager
    def _in_series(self, series: SeriesState):
        """Make the series' signal and reference states available; on exit restore every global touched.

        The signal state is the model's own values under ``machine_state``, the
        reference state the same under ``reference_state``. The restore is what
        stops one series of a worker leaking its settings into the next.
        """
        machine_state, reference_state = series.data.machine_state, series.data.reference_state
        unread = [name for name in (*machine_state, *reference_state) if name not in self._baseline]
        if unread:
            self._baseline.update(self.engine.get_vars(unread))
        self._states = {
            "signal": {**self._baseline, **machine_state},
            "reference": {**self._baseline, **reference_state},
        }
        try:
            yield
        finally:
            self.engine.set_vars(self._baseline)

    def _enter_state(self, role: str, knob_updates: dict[str, float]) -> None:
        """Put the machine in the series' ``"signal"`` or ``"reference"`` state, each calibrated kick ``k`` as ``k * (1 + g)``.

        The gain knob is 0 there, and its Jacobian column is d(orbit)/d(g).
        """
        state = self._states[role]
        self.engine.set_vars(state)
        if self.spec is None:
            return
        scaled = []
        for name, kick in state.items():
            corrector = self.spec.corrector_of(name)
            if corrector in self._correctors and kick != 0.0:
                gain = 1.0 + float(knob_updates.get(corrector_gain_name(corrector), 0.0))
                scaled.append((name, kick, gain, corrector_gain_knob_name(corrector)))
        self.engine.scale_globals(scaled)

    def _set_co_key(self, series: SeriesState, role: str, pt: float) -> None:
        """Warm-start the next closed-orbit solve from this machine state's own last orbit.

        The state is (series index in this worker, signal/reference role, momentum).
        """
        self.engine.set_warm_start(f"{series.index}:{role}:{pt:.12e}")

    # ------------------------------------------------------------------
    # Solves
    # ------------------------------------------------------------------

    def _model_and_jacobian(self, series: SeriesState, *, context: str = ""):
        """``(values, jacobian)`` of the series' observables at the loaded state, or ``None`` if the orbit is lost."""
        solved = self._solve(series.observables, context=context)
        if solved is None:
            return None
        twiss_names, values, jacobian = solved
        if series.twiss_bpm_order != twiss_names:
            series.align(twiss_names, self.worker_id)
        return values, jacobian

    def _orbit_plain(self, series: SeriesState, *, context: str = ""):
        """Closed-orbit values ``(n_observables, n_bpms)`` without knob derivatives; ``None`` if the orbit is lost.

        The series must be orbit-only and already aligned by a full evaluation.
        """
        solution = self.engine.solve([obs.name for obs in series.observables], jacobian=False)
        if solution is None:
            LOGGER.warning(
                "Worker %s: closed orbit not found%s; flagging step for backtrack",
                self.worker_id,
                context,
            )
            return None
        if solution.names != series.twiss_bpm_order:
            raise RuntimeError("loss-only orbit BPM order differs from the aligned series")
        return solution.values

    def _models(
        self,
        series: SeriesState,
        knob_updates: dict[str, float],
        solve: Callable,
    ) -> Iterator[tuple[int, Any]]:
        """Yield ``(measurement index, model)`` for every measurement of the series; the model is ``None`` once an orbit is lost.

        ``solve(series, context=...)`` evaluates the loaded state. A relative
        plane compares the signal state with the reference state; each ``(role,
        pt)`` state is solved once. Call inside :meth:`_in_series`.
        """
        cache = {}

        def evaluate(role: str, pt: float, key_pt: float | None = None):
            key = (role, pt)
            if key not in cache:
                self._enter_state(role, knob_updates)
                self.engine.set_pt(pt)
                self._set_co_key(series, role, pt if key_pt is None else key_pt)
                cache[key] = solve(series, context=f" ({role}, pt={pt:+.9g})")
            return cache[key]

        for index, measurement in enumerate(series.data.measurements):
            if self.fit_pt:
                if series.data.needs_reference:
                    raise ValueError(
                        "A fitted pt shift needs absolute planes only: a reference orbit would need the same shift"
                    )
                signal = self._signal_with_pt(evaluate, measurement, knob_updates["pt"])
            else:
                signal = evaluate("signal", float(measurement.pt))
            if signal is None or not np.any(series.subtract):
                yield index, signal
                if signal is None:
                    return
                continue
            reference = self._reference(evaluate, measurement)
            if reference is None:
                yield index, None
                return
            yield index, self._compare_to_reference(series, signal, reference)

    def _signal_with_pt(self, evaluate, measurement, shift: float):
        """Signal ``(orbit, jacobian)`` at the measurement's ``pt`` plus the fitted common *shift*.

        ``measurement.pt`` keys the warm start.
        """
        key_pt = float(measurement.pt)
        base = evaluate("signal", key_pt + shift, key_pt)
        if base is None or isinstance(base, np.ndarray):  # lost, or values alone (loss-only)
            return base
        return base[0], self._place_pt_column(base[1])

    def _place_pt_column(self, jacobian: np.ndarray) -> np.ndarray:
        """The engine's Jacobian (pt column last) with pt after the magnet knobs, before the gains."""
        if not self._correctors:
            return jacobian
        magnet, gains, pt = np.split(jacobian, [self.n_q - 1, jacobian.shape[-1] - 1], axis=2)
        return np.concatenate([magnet, pt, gains], axis=2)

    @staticmethod
    def _compare_to_reference(series: SeriesState, signal, reference):
        """Subtract the reference only in the relative observable planes."""
        if isinstance(signal, np.ndarray):  # values alone (loss-only)
            orbit = reference if isinstance(reference, np.ndarray) else reference[0]
            return signal - orbit * series.subtract[:, None]
        model = signal[0] - reference[0] * series.subtract[:, None]
        ref_jacobian = reference[1]
        if (
            ref_jacobian.shape[-1] < signal[1].shape[-1]
        ):  # fitted pt: the reference does not depend on it
            pad = np.zeros((*ref_jacobian.shape[:-1], signal[1].shape[-1] - ref_jacobian.shape[-1]))
            ref_jacobian = np.concatenate([ref_jacobian, pad], axis=2)
        jacobian = signal[1] - ref_jacobian * series.subtract[:, None, None]
        return model, jacobian

    # ------------------------------------------------------------------
    # Shared reference
    # ------------------------------------------------------------------

    @contextmanager
    def _reference_round(self):
        """One iteration of a signal worker: exactly one reference message is consumed, however it ends."""
        self._reference_message = _NO_MESSAGE
        try:
            yield
        finally:
            if self.shared_reference and self._reference_message is _NO_MESSAGE:
                self._reference_message = self.conn.recv()

    def _reference(self, evaluate, measurement):
        """Reference ``(orbit, jacobian)`` of one measurement: solved here, or taken from the reference worker."""
        reference_pt = float(measurement.reference_pt)
        if not self.shared_reference:
            return evaluate("reference", reference_pt)
        if self._reference_message is _NO_MESSAGE:
            self._reference_message = self.conn.recv()
        message = self._reference_message
        if message is None:  # the reference worker lost the closed orbit
            return None
        if self._reference_reader is None:
            self._reference_reader = ReferenceReader()
        block = self._reference_reader.view(message)[message.reference_pts.index(reference_pt)]
        rows = message.rows(self.orbit_coords)
        return block[rows, :, 0], block[rows, :, 1:]

    def _publish_reference(
        self, knob_updates: dict[str, float], *, loss_only: bool = False
    ) -> ReferenceReply:
        """Reference worker: solve the reference state of every distinct reference momentum and publish them.

        ``loss_only`` solves plain orbits and refreshes only the published orbits.
        """
        if self._publisher is None:
            self._publisher = ReferencePublisher()
        series = self.series[0]
        reference_pts = tuple(
            dict.fromkeys(float(m.reference_pt) for m in series.data.measurements)
        )
        states = []
        with self._in_series(series):
            for reference_pt in reference_pts:
                self._enter_state("reference", knob_updates)
                self.engine.set_pt(reference_pt)
                self._set_co_key(series, "reference", reference_pt)
                context = f" (shared reference, pt={reference_pt:+.9g})"
                state = (self._orbit_plain if loss_only else self._model_and_jacobian)(
                    series, context=context
                )
                if state is None:
                    return ReferenceReply(self.worker_id, float("nan"))
                states.append(state)
        coords = tuple(self.orbit_coords)
        publish = self._publisher.publish_orbits if loss_only else self._publisher.publish
        return ReferenceReply(self.worker_id, 0.0, publish(states, reference_pts, coords))

    def close(self) -> None:
        """Close the engine and release the shared blocks."""
        if self._normal_block is not None:
            self._normal_block.close()
            self._normal_block = None
        if self._publisher is not None:
            self._publisher.close()
        if self._reference_reader is not None:
            self._reference_reader.close()

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, message: Evaluate) -> LossReply:
        """Sum the loss, gradient and Hessians of every series at ``message.knobs``."""
        self.engine.set_knobs(message.knobs)
        if message.loss_only:
            return self._loss_only(message.knobs)
        if self.reference_only:
            return self._publish_reference(message.knobs)
        n = self.n_params
        gradient = np.zeros(n)
        loss = 0.0
        normal_matrix = self._normal_matrix()
        normal_matrix.fill(0.0)
        with self._reference_round():
            for series in self.series:
                if self.spec is not None:
                    part = self._add_calibrated_series(
                        series, message.knobs, gradient, normal_matrix
                    )
                    if part is None:
                        return self._failure()
                    loss += part
                    continue
                part = self._evaluate_series(series, message.knobs)
                if part is None:
                    return self._failure()
                gradient += part[0]
                loss += part[1]
                normal_matrix += part[2]
        if self.spec is not None:
            mirror_upper(normal_matrix)
        return self._reply(gradient, loss)

    def _loss_only(self, knob_updates: dict[str, float]) -> LossReply:
        """Chi² alone from plain closed-orbit solves (after a full evaluation has aligned the series)."""
        if self.reference_only:
            return self._publish_reference(knob_updates, loss_only=True)
        loss = 0.0
        with self._reference_round():
            for series in self.series:
                part = self._chi2_series(series, knob_updates)
                if part is None:
                    return LossReply(self.worker_id, float("nan"))
                loss += part
        return LossReply(self.worker_id, loss)

    def _chi2_series(self, series: SeriesState, knob_updates: dict[str, float]) -> float | None:
        """Chi² of one series from orbit values alone; ``None`` if a closed orbit is lost."""
        loss = 0.0
        with self._in_series(series):
            for index, model in self._models(series, knob_updates, self._orbit_plain):
                if model is None:
                    return None
                observables, targets, weights = series.aligned()[1][index]
                if self.spec is None:
                    loss += weighted_chi2(model, targets, weights)
                    continue
                planes = observed_planes(observables, self.spec)
                readout, _ = self._readout(series, knob_updates)
                loss += calibrated_chi2(model, targets, weights, planes, readout)
        return loss

    def _readout(self, series: SeriesState, knob_updates: dict[str, float]):
        """:func:`~accelmo.poco.calibration.readout_at` the series' BPMs."""
        return readout_at(self.spec, knob_updates, series.aligned()[0], series.data.absolute_planes)

    def _add_calibrated_series(
        self,
        series: SeriesState,
        knob_updates: dict[str, float],
        gradient: np.ndarray,
        normal_matrix: np.ndarray,
    ) -> float | None:
        """Add one calibrated series in place and return its chi²; ``None`` if its orbit is lost."""
        indices = [self.spec.correctors.index(c) for c in self._correctors]
        loss = 0.0
        with self._in_series(series):
            for index, model in self._models(series, knob_updates, self._model_and_jacobian):
                if model is None:
                    return None
                values, jacobian = model
                # The first solve aligns the series to the model BPM order.
                observables, targets, weights = series.aligned()[1][index]
                readout, bpm_index = self._readout(series, knob_updates)
                loss += add_calibrated(
                    normal_matrix,
                    gradient,
                    values,
                    jacobian[..., : self.n_q],
                    jacobian[..., self.n_q :],
                    targets,
                    weights,
                    observed_planes(observables, self.spec),
                    readout,
                    bpm_index,
                    indices,
                    len(self.spec.correctors),
                )
        return loss

    def _evaluate_series(self, series: SeriesState, knob_updates: dict[str, float]):
        """Gradient, chi² and normal matrix of one series; ``None`` if a closed orbit is lost."""
        n = self.n_params
        gradient = np.zeros(n)
        loss = 0.0
        normal_matrix = np.zeros((n, n))
        with self._in_series(series):
            for index, model in self._models(series, knob_updates, self._model_and_jacobian):
                if model is None:
                    return None
                part = weighted_least_squares(*model, *series.aligned()[1][index])
                gradient += part[0]
                loss += part[1]
                normal_matrix += part[2]
        return gradient, loss, normal_matrix
