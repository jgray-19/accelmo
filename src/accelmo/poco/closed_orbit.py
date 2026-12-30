"""Closed-orbit fitter: LOCO-style machine-state comparisons and measured closed twiss, with BPM and corrector calibration."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np

from accelmo.config import WorkerRuntime
from accelmo.fitting.bpm_readout import ReadoutLayout, readout_sigmas
from accelmo.fitting.priors import (
    ZERO_MEAN_SIGMA,
    knob_mean_prior,
    mean_prior,
    readout_mean_priors,
)
from accelmo.fitting.protocol import Evaluate, LossReply, ReferenceReply, distribute
from accelmo.machine.machine_state import resolve_machine_state
from accelmo.poco.calibration import CalibrationSpec
from accelmo.poco.fitter import (
    DEFAULT_OBSERVABLES,
    MEASUREMENT_COLUMNS,
    LevenbergMarquardtConfig,
    LMFitter,
    build_observable,
    load_measurement,
    measured_bpms,
)
from accelmo.poco.workers.closed_orbit import (
    CLOSED_ORBIT_OBSERVABLES,
    SUPPORTED_OBSERVABLES,
    ClosedOrbitMeasurementData,
    ClosedOrbitSeriesData,
    ClosedOrbitWorker,
    validate_series,
)
from accelmo.poco.workers.closed_twiss import ORBIT_COORDS

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    import pandas as pd

    from accelmo.fitting.config import OutputConfig, SequenceConfig
    from accelmo.machine.accelerators import Accelerator

LOGGER = logging.getLogger(__name__)

ZERO_MEAN_GAIN_WARNING = (
    "zero_mean_gain_planes %s: a prior holds the mean BPM gain of these planes at 0, a convention: the BPM and corrector "
    "gains of a plane share a scale the data cannot fix, so that plane's corrector gains absorb it."
)


@dataclass(frozen=True)
class ClosedOrbitMeasurement:
    """One measured absolute orbit at a signal momentum, and the measured orbit at its reference momentum.

    ``reference`` is needed for every plane the series does not list in ``absolute_planes``.
    """

    orbit: pd.DataFrame
    pt: float = 0.0
    reference_pt: float = 0.0
    reference: pd.DataFrame | None = None


def difference_orbit(
    orbit: pd.DataFrame, reference: pd.DataFrame | None, planes: tuple[str, ...], label: str = ""
) -> pd.DataFrame:
    """``orbit - reference`` in *planes*, errors added in quadrature; the other columns pass through."""
    if not planes:
        return orbit
    if reference is None:
        raise ValueError(
            f"Closed-orbit series {label or '<unnamed>'!r} fits {list(planes)} relative to a reference but has no reference orbit"
        )
    delta = orbit.copy()
    for plane in planes:
        value, error = MEASUREMENT_COLUMNS[plane]
        delta[value] = orbit[value] - reference.loc[orbit.index, value]
        if error in orbit:
            delta[error] = np.hypot(orbit[error], reference.loc[orbit.index, error])
    return delta


@dataclass(frozen=True)
class ClosedOrbitSeries:
    """Measurements evaluated in one process at one machine state.

    ``machine_state`` maps MAD-X globals -- tune knobs, quadrupole strengths, corrector
    kicks (e.g. ``kbrqf``, ``kbr3dhz2l4``) -- to the values the machine had when these orbits
    were measured, either directly or as a knobs file. It is layered over the fitter's own
    ``machine_state`` default. They are known inputs, never fitted, and
    differ freely between series -- varying quadrupole strengths is what makes quadrupole
    ``dx``/``dy`` observable. Leave it empty to measure at the model's own settings.

    A relative plane is the change from the fitter's own ``machine_state`` (the reference) to this
    series' state, so changing a corrector is just listing its new kick here; the change is worked out internally.

    Each measurement keeps its own target and momentum. Combining measurements
    here changes process layout only; their residuals and normal equations are
    still evaluated and summed independently.
    """

    measurements: tuple[ClosedOrbitMeasurement, ...]
    machine_state: Path | Mapping[str, float] = field(default_factory=dict)
    #: Globals of the working point this series was measured at (circuits, ``gate_<tag>``): set in the signal and the reference state alike.
    working_point: Mapping[str, float] = field(default_factory=dict)
    #: Planes fitted as absolute orbits; every other orbit plane is fitted as ``orbit - reference``.
    absolute_planes: tuple[str, ...] = ()
    label: str = ""
    #: This series' own observables, overriding the fitter-wide default. A closed-twiss
    #: series (optics, one measurement, absolute orbit planes) sets this.
    observables: tuple[str, ...] = ()


def closed_twiss_series(
    measurements: Mapping[float, pd.DataFrame], observables: tuple[str, ...] = DEFAULT_OBSERVABLES
) -> list[ClosedOrbitSeries]:
    """One absolute closed-twiss series per measured momentum ``pt`` (key) and optics frame."""
    observables = tuple(observables)
    planes = tuple(name for name in observables if name in CLOSED_ORBIT_OBSERVABLES)
    return [
        ClosedOrbitSeries(
            (ClosedOrbitMeasurement(frame, pt=float(pt)),),
            absolute_planes=planes,
            label=f"pt={float(pt):+.3e}",
            observables=observables,
        )
        for pt, frame in measurements.items()
    ]


class ClosedOrbitFitter(LMFitter):
    """Fit magnet knobs to absolute or reference-subtracted closed orbits.

    A :class:`ClosedOrbitSeries` is the unit assigned to one MAD-NG process.
    Putting several measurements in one series changes only process layout:
    each keeps its own target, ``pt`` and ``reference_pt``, and contributes an
    independent residual/Jacobian block to the same global objective.

    With ``shared_reference`` (default) the reference orbit that reference-subtracted
    series are compared to is solved once per iteration by one extra worker, in
    parallel with the signal solves, instead of once per series.

    ``zero_mean_knob_pattern`` (regex, full match on the knob name) holds the mean error over the
    magnets of the matching knobs at 0: a fitted common ``pt`` shift is degenerate with the mean
    bend kick.

    With ``sigma_bpm`` the BPM readout ``M = diag(1 + b_x, 1 + b_y) R(θ)`` is fitted too, and with
    ``sigma_corrector`` a gain ``(1 + g)`` on every ``<kick_prefix><corrector>`` kick a series' own ``machine_state``
    sets (its change from the fitter's ``machine_state`` is worked out internally; a series may set any number, none
    included). ``sigma_bpm`` / ``sigma_corrector`` are Gaussian priors that also fix the ``b``/``g`` scale degeneracy.
    ``sigma_bpm_roll`` (rad) also fits one roll per BPM (MAD tilt convention, :mod:`accelmo.fitting.bpm_readout`);
    rolls need ``x`` and ``y`` observables in every series. ``sigma_bpm_offset`` (plane -> Gaussian prior width, orbit
    units) also fits one BPM offset per BPM in each of its planes; it acts on absolute orbit planes only, as it cancels
    in an orbit difference. The gains are in the result's ``extra``. Calibration needs every series to observe the same
    BPMs and solves each series' own reference.

    Without ``sigma_corrector`` no kick is scaled: the mode for absolute orbits, where every corrector's standing kick
    is part of the orbit and only the correctors some series sets could be given a gain. ``corrector_gain_pattern``
    (regex, full match on the upper-case corrector name) gives a gain only to the correctors it matches; the others'
    kicks are taken as exact. ``zero_mean_gain_pattern`` holds the mean gain of the fitted correctors it matches at 0,
    removing the common scale those correctors share with the BPM gains (it goes to the BPMs).
    ``zero_mean_gain_planes`` holds the mean BPM gain of each named plane at 0 instead (the scale goes to that plane's
    correctors) and logs a warning at every fit. ``zero_mean_roll`` holds the mean BPM roll at 0. Zero means are priors
    of width :data:`~accelmo.fitting.priors.ZERO_MEAN_SIGMA` (knobs:
    :data:`~accelmo.fitting.priors.KNOB_MEAN_SIGMA`, weighted by magnets).
    """

    worker_class = ClosedOrbitWorker
    supports_energy = True
    log_suffix = "closed_orbit_opt"
    fit_label = "Closed-orbit"

    def __init__(
        self,
        accelerator: Accelerator,
        sequence_config: SequenceConfig,
        series: list[ClosedOrbitSeries] | tuple[ClosedOrbitSeries, ...],
        observables: tuple[str, ...] = CLOSED_ORBIT_OBSERVABLES,
        lm_config: LevenbergMarquardtConfig | None = None,
        initial_knob_strengths: dict[str, float] | None = None,
        machine_state: Path | Mapping[str, float] | None = None,
        true_strengths: Path | dict[str, float] | None = None,
        use_errors: bool = True,
        knob_sigmas: Mapping[str, float] | None = None,
        output_config: OutputConfig | None = None,
        runtime: WorkerRuntime | None = None,
        shared_reference: bool = True,
        b2_errors: Path | None = None,
        debug: bool = False,
        zero_mean_knob_pattern: str | None = None,
        *,
        sigma_bpm: float | None = None,
        sigma_bpm_roll: float | None = None,
        sigma_bpm_offset: Mapping[str, float] | None = None,
        sigma_corrector: float | None = None,
        kick_prefix: str = "k_",
        corrector_gain_pattern: str | None = None,
        zero_mean_gain_pattern: str | None = None,
        zero_mean_gain_planes: tuple[str, ...] = (),
        zero_mean_roll: bool = False,
    ) -> None:
        calibration_options = (
            sigma_bpm_roll,
            sigma_bpm_offset,
            sigma_corrector,
            corrector_gain_pattern,
            zero_mean_gain_pattern,
            zero_mean_gain_planes,
            zero_mean_roll,
        )
        if sigma_bpm is None and any(calibration_options):
            raise ValueError("Calibration options need the BPM gains: give sigma_bpm")
        if not series:
            raise ValueError("series must contain at least one closed-orbit series")
        observables = tuple(observables)
        if not observables:
            raise ValueError("At least one closed-orbit observable must be fitted")
        unsupported = [name for name in observables if name not in MEASUREMENT_COLUMNS]
        if unsupported:
            raise ValueError(
                f"ClosedOrbitFitter supports {sorted(MEASUREMENT_COLUMNS)}, got {unsupported}"
            )
        for item in series:
            if not item.measurements:
                raise ValueError(
                    f"Closed-orbit series {item.label or '<unnamed>'!r} has no measurements"
                )

        self.zero_mean_knob_pattern = zero_mean_knob_pattern
        self.sigma_bpm = sigma_bpm
        self.sigma_bpm_roll = sigma_bpm_roll
        self.sigma_bpm_offset = dict(sigma_bpm_offset or {})
        self.sigma_corrector = sigma_corrector
        self.kick_prefix = kick_prefix
        self.corrector_gain_pattern = corrector_gain_pattern
        self.zero_mean_gain_pattern = zero_mean_gain_pattern
        self.zero_mean_gain_planes = tuple(zero_mean_gain_planes)
        self.zero_mean_roll = bool(zero_mean_roll)
        #: The calibration layout; ``None`` without ``sigma_bpm``.
        self.calibration_spec: CalibrationSpec | None = None
        self.observable_names = observables
        self.series = tuple(series)
        self.shared_reference = shared_reference
        self._reference_worker: int | None = None
        runtime = runtime or WorkerRuntime()
        # At most one worker per series.
        self.n_workers = min(len(self.series), runtime.worker_limit)
        self.default_machine_state = (
            resolve_machine_state(machine_state) if machine_state is not None else {}
        )
        super().__init__(
            accelerator,
            sequence_config,
            runtime=replace(runtime, num_workers=self.n_workers),
            lm_config=lm_config,
            initial_knob_strengths=initial_knob_strengths,
            true_strengths=true_strengths,
            use_errors=use_errors,
            knob_sigmas=knob_sigmas,
            output_config=output_config,
            b2_errors=b2_errors,
            machine_state=self.default_machine_state,
            debug=debug,
        )
        self.worker_payloads = self._create_series_payloads()
        self.loss_only_trials = all(
            name in ORBIT_COORDS for item in self.series for name in item.observables or observables
        )

    def _constraints(self, names: list[str]) -> list:
        """The zero-mean priors over ``names``: corrector gains, magnet knobs, BPM gains and rolls."""
        priors = []
        if self.zero_mean_gain_pattern is not None:
            priors.append(self._zero_mean_correctors(names))
        if self.zero_mean_knob_pattern is not None:
            members = self.machine.model.knob_plan.members
            priors.append(knob_mean_prior(self.zero_mean_knob_pattern, names, members))
        if self.zero_mean_gain_planes:
            LOGGER.warning(ZERO_MEAN_GAIN_WARNING, self.zero_mean_gain_planes)
        priors += readout_mean_priors(
            names, self.zero_mean_gain_planes, ZERO_MEAN_SIGMA, roll=self.zero_mean_roll
        )
        return priors

    def _zero_mean_correctors(self, names: list[str]):
        """The prior holding the mean gain of the correctors matching ``zero_mean_gain_pattern`` at 0."""
        start = len(self.machine.knob_names)
        group = np.array(
            [
                start + i
                for i, corrector in enumerate(self.calibration_spec.correctors)
                if re.fullmatch(self.zero_mean_gain_pattern, corrector)
            ],
            dtype=int,
        )
        if not len(group):
            raise ValueError(
                f"zero_mean_gain_pattern {self.zero_mean_gain_pattern!r} matches no fitted corrector"
            )
        return mean_prior("corrector gain mean", group, len(names), ZERO_MEAN_SIGMA)

    def _loss_only_trials(self) -> bool:
        """As the base class, but a calibrated fit keeps loss-only trials with a fitted ``pt``."""
        if self.calibration_spec is None:
            return super()._loss_only_trials()
        return self.loss_only_trials

    def _calibrate(self, payloads) -> None:
        """Tag every series with the global gain layout and add its parameters to the fit."""
        bpms = tuple(payloads[0][1].bpm_names)
        if any(tuple(data.bpm_names) != bpms for _, data in payloads):
            raise ValueError("Calibration fits need every series to observe the same BPMs")
        # Every kick a series' own state sets gets a gain; a series that sets none (an off-momentum orbit, say) has none.
        correctors = ()
        if self.sigma_corrector is not None:
            kicks = (
                name
                for item in self.series
                for name in resolve_machine_state(item.machine_state)
                if name.startswith(self.kick_prefix)
            )
            correctors = tuple(
                corrector
                for corrector in dict.fromkeys(
                    name[len(self.kick_prefix) :].upper() for name in kicks
                )
                if self.corrector_gain_pattern is None
                or re.fullmatch(self.corrector_gain_pattern, corrector)
            )
        readout = ReadoutLayout(
            bpms,
            rolls=self.sigma_bpm_roll is not None,
            offset_planes=tuple(self.sigma_bpm_offset),
        )
        self.calibration_spec = CalibrationSpec(readout, correctors, self.kick_prefix)
        for _, data in payloads:
            data.calibration = self.calibration_spec
        self.extra_names = self.calibration_spec.names
        self.extra_widths = np.concatenate(
            [
                np.full(len(correctors), self.sigma_corrector or 0.0),
                readout_sigmas(
                    readout.names, self.sigma_bpm, self.sigma_bpm_roll, self.sigma_bpm_offset
                ),
            ]
        )
        LOGGER.info(
            "Calibration: %d BPMs x %d readout parameters, %d correctors",
            len(bpms),
            readout.per_bpm,
            len(correctors),
        )

    def _group_payloads(self, payloads):
        """Spread the series over the workers and, if it pays, add the shared-reference worker.

        The gains act on each series' own reference too, so a calibrated fit has no shared one.
        """
        if self.sigma_bpm is not None:
            self._calibrate(payloads)
        grouped = self._spread_payloads(payloads)
        if self.shared_reference and self.sigma_bpm is None:
            grouped = self._add_reference_worker(payloads, grouped)
        return grouped

    def _add_reference_worker(self, payloads, grouped):
        """Append a worker that solves the reference orbits for every series, and point the series at it."""
        needing = [data for _, data in payloads if data.needs_reference]
        if len(needing) < 2:
            return grouped  # nothing is solved twice
        coords = {tuple(o.name for o in data.measurements[0].observables) for data in needing}
        if len(coords) != 1 or len({tuple(data.bpm_names) for data in needing}) != 1:
            LOGGER.warning(
                "Series fit different observables or BPMs; each solves its own reference"
            )
            return grouped
        config, first = next((c, d) for c, d in payloads if d.needs_reference)
        measurements = {m.reference_pt: m for data in needing for m in data.measurements}.values()
        reference = replace(
            first, measurements=list(measurements), shared_reference=False, reference_only=True
        )
        for _, data in payloads:
            data.shared_reference = True
        grouped = [*grouped, (config, [reference])]
        self._reference_worker = len(grouped) - 1
        LOGGER.debug(
            "Reference orbit solved once by worker %d for %d series",
            self._reference_worker,
            len(needing),
        )
        return grouped

    def _evaluate_workers(self, channels, knobs, *, loss_only=False):
        """As the base class; the reference worker's published orbit is relayed to the signal workers first."""
        if self._reference_worker is None:
            return super()._evaluate_workers(channels, knobs, loss_only=loss_only)
        leader = self._reference_worker

        def reference(reply: object) -> object:
            if not isinstance(reply, LossReply):
                raise RuntimeError(f"Unexpected reference worker reply: {reply!r}")
            # None if the reference worker lost the closed orbit or its trial failed.
            return reply.reference if isinstance(reply, ReferenceReply) else None

        evaluate = [Evaluate(knobs, loss_only=loss_only)] * len(channels.workers)
        replies = channels.request_each(evaluate, leader=leader, relay=reference)
        return [reply for i, reply in enumerate(replies) if i != leader]

    def _spread_payloads(self, payloads):
        """Spread the series over ``n_workers`` processes, each series whole in one.

        A worker's engine observes one BPM set, so series with different sets never share one.
        """
        if self.n_workers >= len(payloads):
            return [(config, [data]) for config, data in payloads]
        by_bpms: dict[tuple[str, ...], list[int]] = {}
        for index, (_, data) in enumerate(payloads):
            by_bpms.setdefault(tuple(data.bpm_names), []).append(index)
        costs = [len(item.measurements) for item in self.series]
        groups = [
            [members[i] for i in part]
            for members in by_bpms.values()
            for part in distribute(
                [costs[i] for i in members],
                max(1, self.n_workers * len(members) // len(payloads)),
            )
        ]
        LOGGER.debug(
            "Series per worker %s, momenta per worker %s",
            [len(group) for group in groups],
            [sum(costs[i] for i in group) for group in groups],
        )
        return [(payloads[group[0]][0], [payloads[i][1] for i in group]) for group in groups]

    def _create_series_payloads(self):
        payloads = []
        for item in self.series:
            label = item.label or "<unnamed>"
            item_observables = item.observables or self.observable_names
            unsupported = [name for name in item_observables if name not in SUPPORTED_OBSERVABLES]
            if unsupported:
                raise ValueError(
                    f"Closed-orbit series {label!r} requested {unsupported}; "
                    f"supported are {SUPPORTED_OBSERVABLES}"
                )
            relative = tuple(
                name
                for name in item_observables
                if name in CLOSED_ORBIT_OBSERVABLES and name not in item.absolute_planes
            )
            frames = [
                load_measurement(
                    difference_orbit(
                        measurement.orbit, measurement.reference, relative, item.label
                    ),
                    item_observables,
                )
                for measurement in item.measurements
            ]
            common = [
                bpm for bpm in self.machine.all_bpms if all(bpm in frame.index for frame in frames)
            ]
            bpms = measured_bpms(common, frames[0], f"closed-orbit series {label!r}")
            data = ClosedOrbitSeriesData(
                bpm_names=bpms,
                measurements=[
                    ClosedOrbitMeasurementData(
                        observables=[
                            build_observable(
                                name, frame, bpms, self.use_errors, float(measurement.pt)
                            )
                            for name in item_observables
                        ],
                        pt=float(measurement.pt),
                        reference_pt=float(measurement.reference_pt),
                    )
                    for measurement, frame in zip(item.measurements, frames, strict=True)
                ],
                machine_state={
                    **self.default_machine_state,
                    **resolve_machine_state(item.working_point),
                    **resolve_machine_state(item.machine_state),
                },
                reference_state={
                    **self.default_machine_state,
                    **resolve_machine_state(item.working_point),
                },
                absolute_planes=tuple(dict.fromkeys(item.absolute_planes)),
            )
            validate_series(data)
            payloads.append((self._worker_config(bpms), data))
        LOGGER.info(
            "Closed-orbit fit: %d worker series, %d independent measurements",
            len(payloads),
            sum(len(item.measurements) for item in self.series),
        )
        return self._group_payloads(payloads)
