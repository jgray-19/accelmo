"""Closed-orbit fitter: LOCO-style machine-state comparisons and measured closed twiss."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np

from accelmo.config import WorkerRuntime
from accelmo.fitting.priors import knob_mean_prior
from accelmo.fitting.protocol import Evaluate, LossReply, ReferenceReply, distribute
from accelmo.machine.machine_state import resolve_machine_state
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
    ) -> None:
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

    def _knob_constraints(self, param_names: list[str]) -> list:
        """The zero-mean prior of the magnet knobs over ``param_names``, if asked for."""
        if self.zero_mean_knob_pattern is None:
            return []
        members = self.machine.model.knob_plan.members
        return [knob_mean_prior(self.zero_mean_knob_pattern, param_names, members)]

    def _group_payloads(self, payloads):
        """Spread the series over the workers and, if it pays, add the shared-reference worker."""
        grouped = self._spread_payloads(payloads)
        if self.shared_reference:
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
