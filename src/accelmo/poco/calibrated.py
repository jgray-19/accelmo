"""Closed-orbit fitter that also fits the BPM readout and corrector kick calibrations (see :mod:`accelmo.poco.calibration`)."""

from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from accelmo.config import WorkerRuntime
from accelmo.fitting.bpm_readout import (
    ReadoutLayout,
    readout_sigmas,
)
from accelmo.fitting.lm_loop import FitInterrupted, LMPoint, LMProblem, run_levenberg_marquardt
from accelmo.fitting.objective import FitObjective
from accelmo.fitting.pool import WorkerPool
from accelmo.fitting.priors import (
    ZERO_MEAN_SIGMA,
    Priors,
    inverse_variances,
    mean_prior,
    readout_mean_priors,
)
from accelmo.fitting.protocol import Evaluate, distribute
from accelmo.fitting.reduction import total_loss
from accelmo.fitting.shared_reference import attach_shared_block
from accelmo.fitting.uncertainty import standard_deviations
from accelmo.machine.machine_state import resolve_machine_state
from accelmo.poco.calibration import (
    CalibrationBlocks,
    CalibrationSpec,
    apply_prior,
    back_substitute,
    calibration_priors,
    corrector_gain_name,
    full_system,
    joint_covariance,
    prior_loss,
    reduce_blocks,
)
from accelmo.poco.closed_orbit import CLOSED_ORBIT_OBSERVABLES, ClosedOrbitFitter
from accelmo.poco.workers.calibrated import CalibratedClosedOrbitWorker

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from multiprocessing import shared_memory
    from pathlib import Path

    from accelmo.fitting.config import OutputConfig, SequenceConfig
    from accelmo.fitting.priors import Prior
    from accelmo.machine.accelerators import Accelerator
    from accelmo.optimisers.levenberg_marquardt import LevenbergMarquardtConfig
    from accelmo.poco.closed_orbit import ClosedOrbitSeries

LOGGER = logging.getLogger(__name__)

ZERO_MEAN_GAIN_WARNING = (
    "zero_mean_gain_planes %s: a prior holds the mean BPM gain of these planes at 0, a convention: the BPM and corrector "
    "gains of a plane share a scale the data cannot fix, so that plane's corrector gains absorb it."
)


class _CalibratedProblem(LMProblem):
    """Knobs and corrector gains as LM parameters; the BPM readout is eliminated from each solve.

    The BPM readout is back-substituted from the best point's blocks after every step.
    """

    def __init__(
        self,
        fitter: CalibratedClosedOrbitFitter,
        channels,
        knob_names: list[str],
        g_names: list[str],
        b_names: list[str],
        sigma_q: np.ndarray,
        zero_mean: np.ndarray | None,
        zero_mean_q: np.ndarray | None,
        b_priors: Priors,
    ) -> None:
        self.fitter = fitter
        self.channels = channels
        self.knob_names = knob_names
        self.names = knob_names + g_names + b_names
        self.n_q, self.n_g = len(knob_names), len(g_names)
        self.priors = calibration_priors(
            self.n_q, self.n_g, fitter.sigma_corrector, sigma_q, zero_mean, zero_mean_q
        )
        self.b_priors = b_priors
        self.loss_only_trials = fitter.loss_only_trials
        self.b = np.zeros(len(b_names))
        self.ridge_b = inverse_variances(
            readout_sigmas(
                b_names, fitter.sigma_bpm, fitter.sigma_bpm_roll, fitter.sigma_bpm_offset
            )
        )
        self.best_b = np.zeros(len(b_names))
        self.best_blocks: CalibrationBlocks | None = None

    def _knobs_at(self, params: np.ndarray) -> dict[str, float]:
        values = np.concatenate([params, self.b]).tolist()
        return dict(zip(self.names, values, strict=True))

    def trial_loss(self, params: np.ndarray) -> float | None:
        loss = self.fitter.collect_loss_only(self.channels, self._knobs_at(params))
        if loss is None:
            return None
        return loss + prior_loss(params, self.b, self.priors, self.ridge_b, b_priors=self.b_priors)

    def evaluate(self, params: np.ndarray, iteration: int) -> LMPoint:
        n = self.n_q + self.n_g
        blocks = self.fitter.collect_calibrated(self.channels, self._knobs_at(params))
        if blocks is None:
            return LMPoint(float("nan"), np.zeros(n), np.zeros((n, n)), failed=True)
        apply_prior(blocks, params, self.b, self.priors, self.ridge_b, b_priors=self.b_priors)
        grad, hess = reduce_blocks(blocks)
        return LMPoint(blocks.loss, grad, hess, extra=blocks)

    def on_accept(self, params: np.ndarray, point: LMPoint) -> None:
        self.best_b, self.best_blocks = self.b.copy(), point.extra
        knobs = dict(zip(self.knob_names, params[: self.n_q].tolist(), strict=True))
        self.fitter.history.append((knobs, float(point.loss)))

    def after_step(self, params: np.ndarray, optimiser) -> None:
        if self.best_blocks is not None:
            self.b = self.best_b + back_substitute(self.best_blocks, params - optimiser.best.value)

    def final_bpm_readout(self) -> np.ndarray:
        """The best point's BPM readout parameters.

        Its own readout step has not been taken yet (it is the one at zero step in the corrector
        parameters): without it the gains of a fit that converges at once would be the
        starting zeros.
        """
        if self.best_blocks is None:
            return self.best_b
        return self.best_b + back_substitute(self.best_blocks, np.zeros(self.n_q + self.n_g))


class _DenseCalibratedProblem(LMProblem):
    """The data chi² over magnet knobs, corrector gains and BPM readout, none eliminated."""

    def __init__(self, fitter: CalibratedClosedOrbitFitter, channels, names: list[str]) -> None:
        self.fitter, self.channels, self.names = fitter, channels, names
        self.loss_only_trials = fitter.loss_only_trials

    def _knobs_at(self, params: np.ndarray) -> dict[str, float]:
        return dict(zip(self.names, params.tolist(), strict=True))

    def trial_loss(self, params: np.ndarray) -> float | None:
        return self.fitter.collect_loss_only(self.channels, self._knobs_at(params))

    def evaluate(self, params: np.ndarray, iteration: int) -> LMPoint:
        n = len(self.names)
        blocks = self.fitter.collect_calibrated(self.channels, self._knobs_at(params))
        if blocks is None:
            return LMPoint(float("nan"), np.zeros(n), np.zeros((n, n)), failed=True)
        grad, hess = full_system(blocks)
        return LMPoint(blocks.loss, grad, hess)


class CalibratedClosedOrbitFitter(ClosedOrbitFitter):
    """:class:`ClosedOrbitFitter` with BPM readout ``M = diag(1 + b_x, 1 + b_y) R(θ)`` and ``(1 + g_corrector)`` calibration parameters.

    Every ``<kick_prefix><corrector>`` kick a series' own ``machine_state`` sets (its change from the fitter's
    ``machine_state`` is worked out internally) gets a gain, named after the corrector; a series may set any number, none included. The BPM gains are
    eliminated by a Schur complement each iteration and recovered by back-substitution, so the Levenberg-Marquardt solve
    is over the magnet knobs and the corrector gains only. ``sigma_bpm`` / ``sigma_corrector`` are Gaussian priors that
    also fix the ``b``/``g`` scale degeneracy. ``sigma_bpm_roll`` (rad) also fits one roll per BPM (MAD tilt
    convention, :mod:`accelmo.fitting.bpm_readout`); rolls need ``x`` and ``y`` observables in every series.
    ``bpm_offset_planes`` also fits one BPM offset per BPM in each of those planes (orbit units, Gaussian prior
    ``sigma_bpm_offset``); it acts on absolute orbit planes only, as it cancels in an orbit difference.
    ``knob_sigmas`` is the magnet-knob prior of :class:`LMFitter`. After the fit, :attr:`calibration_result` holds every gain.

    With ``fit_corrector_gains=False`` only the BPM gains are fitted: no kick is scaled and ``sigma_corrector`` is unused. This is the
    mode for absolute orbits, where every corrector's standing kick is part of the orbit and only the correctors some series sets could
    be given a gain. ``corrector_gain_pattern`` (regex, full match on the upper-case corrector name) gives a gain only to the
    correctors it matches; the others' kicks are taken as exact. ``zero_mean_knob_pattern`` (regex, full match on the knob
    name) holds the mean of the matching magnet knobs at 0: a fitted common ``pt`` shift is degenerate with the mean bend kick. ``zero_mean_gain_pattern`` holds the mean gain of the fitted
    correctors it matches at 0, removing the common scale those correctors share with the BPM gains (it goes to the BPMs).
    ``zero_mean_gain_planes`` holds the mean BPM gain of each named plane at 0 instead (the scale goes to
    that plane's correctors) and logs a warning at every fit. ``zero_mean_roll`` holds the mean BPM roll at 0.
    All zero means are priors of width :data:`~accelmo.fitting.priors.ZERO_MEAN_SIGMA`.
    """

    worker_class = CalibratedClosedOrbitWorker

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
        *,
        sigma_bpm: float = 1e-2,
        sigma_bpm_roll: float | None = None,
        bpm_offset_planes: tuple[str, ...] = (),
        sigma_bpm_offset: float = 1e-3,
        sigma_corrector: float = 1e-2,
        loss_only_trials: bool = True,
        kick_prefix: str = "k_",
        fit_corrector_gains: bool = True,
        corrector_gain_pattern: str | None = None,
        zero_mean_gain_pattern: str | None = None,
        zero_mean_knob_pattern: str | None = None,
        zero_mean_gain_planes: tuple[str, ...] = (),
        zero_mean_roll: bool = False,
        b2_errors: Path | None = None,
        debug: bool = False,
    ) -> None:
        self.kick_prefix = kick_prefix
        self.fit_corrector_gains = bool(fit_corrector_gains)
        self.corrector_gain_pattern = corrector_gain_pattern
        self.zero_mean_gain_pattern = zero_mean_gain_pattern
        self.zero_mean_knob_pattern = zero_mean_knob_pattern
        self.zero_mean_gain_planes = tuple(zero_mean_gain_planes)
        self.zero_mean_roll = bool(zero_mean_roll)
        #: Evaluate each trial point with the loss alone (plain closed-orbit solves, no knob derivatives) and run the full
        #: gradient/Hessian evaluation only at points that improve on the best loss. Same accepted path, rejected trials ~6x cheaper.
        self.loss_only_trials = bool(loss_only_trials)
        self.sigma_bpm = float(sigma_bpm)
        self.sigma_bpm_roll = None if sigma_bpm_roll is None else float(sigma_bpm_roll)
        self.bpm_offset_planes = tuple(bpm_offset_planes)
        self.sigma_bpm_offset = float(sigma_bpm_offset)
        self.sigma_corrector = float(sigma_corrector)
        self._attached: dict[
            str, shared_memory.SharedMemory
        ] = {}  # workers' shared blocks, mapped once
        self.calibration_result: dict[str, float] = {}
        self.calibration_uncertainty: dict[str, float] = {}
        self.calibration_spec: CalibrationSpec | None = None
        #: Threads summing the workers' blocks.
        self.sum_threads = min(16, (runtime or WorkerRuntime()).worker_limit)
        # The gains are grouped into every worker's batch, so the shared-reference worker never applies.
        super().__init__(
            accelerator,
            sequence_config,
            series,
            observables=observables,
            lm_config=lm_config,
            initial_knob_strengths=initial_knob_strengths,
            machine_state=machine_state,
            true_strengths=true_strengths,
            use_errors=use_errors,
            knob_sigmas=knob_sigmas,
            output_config=output_config,
            runtime=runtime,
            b2_errors=b2_errors,
            debug=debug,
        )

    def _group_payloads(self, payloads):
        """Always batch workers, each series tagged with the global gain layout."""
        bpms = tuple(payloads[0][1].bpm_names)
        if any(tuple(data.bpm_names) != bpms for _, data in payloads):
            raise ValueError("Calibration fits need every series to observe the same BPMs")
        # Every kick a series' own state sets gets a gain; a series that sets none (an off-momentum orbit, say) has none to fit.
        correctors = ()
        if self.fit_corrector_gains:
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
            bpms, rolls=self.sigma_bpm_roll is not None, offset_planes=self.bpm_offset_planes
        )
        self.calibration_spec = CalibrationSpec(readout, correctors, self.kick_prefix)
        for _, data in payloads:
            data.calibration = self.calibration_spec
        groups = distribute([len(item.measurements) for item in self.series], self.n_workers)
        LOGGER.info(
            "Calibration fit: %d BPMs x %d readout parameters, %d correctors, %d worker(s)",
            len(bpms),
            readout.per_bpm,
            len(correctors),
            len(groups),
        )
        return [(payloads[group[0]][0], [payloads[i][1] for i in group]) for group in groups]

    def _attach(self, name: str) -> shared_memory.SharedMemory:
        """Map a worker's shared block once, without taking over its deletion."""
        if name not in self._attached:
            self._attached[name] = attach_shared_block(name)
        return self._attached[name]

    def collect_calibrated(self, channels, knobs: dict[str, float]) -> CalibrationBlocks | None:
        """Sum every worker's blocks; ``None`` if any worker lost its closed orbit."""
        channels.send_all(Evaluate(knobs))
        replies = channels.recv_all()
        if total_loss(replies) is None:
            return None
        payloads = [reply.blocks for reply in replies]
        first = payloads[0]
        shape = (first["n_q"], first["n_g"], first["n_b"], first["per_bpm"])
        parts = [
            CalibrationBlocks(*shape, self._attach(p["shared_memory"]).buf, zero=False)
            for p in payloads
        ]
        total = CalibrationBlocks(*shape)
        total.loss = sum(p["loss"] for p in payloads)

        # Memory-bound sum of ~170 MB per worker: split by rows over threads (numpy releases the GIL).
        def add_rows(name: str, rows: slice) -> None:
            out = getattr(total, name)[rows]
            np.copyto(out, getattr(parts[0], name)[rows])
            for part in parts[1:]:
                np.add(out, getattr(part, name)[rows], out=out)

        step = 64
        jobs = [
            (name, slice(i, i + step))
            for name in CalibrationBlocks.ARRAYS
            for i in range(0, getattr(total, name).shape[0], step)
        ]
        with ThreadPoolExecutor(max_workers=self.sum_threads) as pool:
            list(pool.map(lambda job: add_rows(*job), jobs))
        return total

    def collect_loss_only(self, channels, knobs: dict[str, float]) -> float | None:
        """Sum every worker's chi² (no derivatives); ``None`` if any worker lost its closed orbit."""
        channels.send_all(Evaluate(knobs, loss_only=True))
        return total_loss(channels.recv_all())

    def _reset_results(self) -> None:
        super()._reset_results()
        self.calibration_result = {}
        self.calibration_uncertainty = {}

    def _extra_result(self) -> dict[str, float]:
        return dict(self.calibration_result)

    def _extra_uncertainties(self) -> dict[str, float]:
        return dict(self.calibration_uncertainty)

    def _zero_mean_knobs(self, knob_names: list[str]) -> np.ndarray | None:
        """Indices of the magnet knobs whose mean is held at 0, ``None`` without a pattern."""
        if self.zero_mean_knob_pattern is None:
            return None
        group = np.array(
            [i for i, k in enumerate(knob_names) if re.fullmatch(self.zero_mean_knob_pattern, k)],
            dtype=int,
        )
        if not len(group):
            raise ValueError(
                f"zero_mean_knob_pattern {self.zero_mean_knob_pattern!r} matches no knob"
            )
        return group

    def _zero_mean_correctors(self, correctors: tuple[str, ...]) -> np.ndarray | None:
        """Indices of the correctors whose mean gain is held at 0, ``None`` without a pattern."""
        if self.zero_mean_gain_pattern is None:
            return None
        group = np.array(
            [i for i, c in enumerate(correctors) if re.fullmatch(self.zero_mean_gain_pattern, c)],
            dtype=int,
        )
        if not len(group):
            raise ValueError(
                f"zero_mean_gain_pattern {self.zero_mean_gain_pattern!r} matches no fitted corrector"
            )
        return group

    def _bpm_mean_priors(self, names: list[str]) -> list[Prior]:
        """The zero-mean BPM gain and roll priors over the parameters ``names``."""
        return readout_mean_priors(
            names, self.zero_mean_gain_planes, ZERO_MEAN_SIGMA, roll=self.zero_mean_roll
        )

    @contextmanager
    def joint_objective(self) -> Iterator[FitObjective]:
        """This fit's part of a joint fit (:class:`~accelmo.joint.JointFitter`), workers running."""
        spec = self.calibration_spec
        if spec is None:
            raise RuntimeError("The calibration spec is built when the data is prepared")
        knob_names = list(self.machine.knob_names)
        g_names = [corrector_gain_name(c) for c in spec.correctors]
        b_names = spec.readout.names
        names = knob_names + g_names + b_names
        n, n_q = len(names), len(knob_names)
        widths = np.concatenate(
            [
                self.knob_sigma,
                np.full(len(g_names), self.sigma_corrector),
                readout_sigmas(b_names, self.sigma_bpm, self.sigma_bpm_roll, self.sigma_bpm_offset),
            ]
        )
        priors: list[Prior] = []
        correctors = self._zero_mean_correctors(spec.correctors)
        if correctors is not None:
            priors.append(mean_prior("corrector gain mean", n_q + correctors, n, ZERO_MEAN_SIGMA))
        knobs = self._zero_mean_knobs(list(self.machine.knob_names))
        if knobs is not None:
            priors.append(mean_prior("knob mean", knobs, n, ZERO_MEAN_SIGMA))
        priors += self._bpm_mean_priors(names)
        initial = np.array([float(self.machine.initial_knobs.get(name, 0.0)) for name in names])
        pool = WorkerPool()
        try:
            self.start_workers(pool)
            problem = _DenseCalibratedProblem(self, pool.channels, names)
            yield FitObjective(problem, names, initial, widths, priors)
        finally:
            pool.stop()

    def _record_calibration(self, problem: _CalibratedProblem, u: np.ndarray) -> None:
        """Fill :attr:`calibration_result` with the gains of ``u`` and the BPM readout of the best point."""
        values = [*u[problem.n_q :].tolist(), *problem.final_bpm_readout().tolist()]
        self.calibration_result = dict(zip(problem.names[problem.n_q :], values, strict=True))

    def _interrupted_knobs(self, interrupt: FitInterrupted) -> dict[str, float]:
        problem, best = interrupt.problem, interrupt.best
        self._record_calibration(problem, best)
        return dict(zip(problem.knob_names, best[: problem.n_q].tolist(), strict=True))

    def _solve(self, channels, run_log):
        spec = self.calibration_spec
        if spec is None:
            raise RuntimeError("The calibration spec is built when the data is prepared")
        knob_names = list(self.machine.knob_names)
        n_q, n_g = len(knob_names), len(spec.correctors)
        g_names = [corrector_gain_name(c) for c in spec.correctors]
        b_names = spec.readout.names

        u = np.zeros(n_q + n_g)
        u[:n_q] = [float(self.machine.initial_knobs[name]) for name in knob_names]
        zero_mean = self._zero_mean_correctors(spec.correctors)
        zero_mean_q = self._zero_mean_knobs(knob_names)

        b_priors = Priors(self._bpm_mean_priors(b_names), len(b_names))
        if self.zero_mean_gain_planes:
            LOGGER.warning(ZERO_MEAN_GAIN_WARNING, self.zero_mean_gain_planes)

        problem = _CalibratedProblem(
            self,
            channels,
            knob_names,
            g_names,
            b_names,
            self.knob_sigma,
            zero_mean,
            zero_mean_q,
            b_priors,
        )
        self.begin_dashboard_fit(knob_names + g_names, u, gain_names=g_names)
        optimiser, self.diagnostics = run_levenberg_marquardt(
            u,
            problem,
            self.lm_config,
            run_log=run_log,
            param_names=knob_names + g_names,
            dashboard=self.dashboard,
        )
        best_u = optimiser.best.value
        self._record_calibration(problem, best_u)
        normal = None
        if problem.best_blocks is not None and self.machine.output_config.include_uncertainty:
            normal, joint = joint_covariance(problem.best_blocks)
            names = knob_names + g_names + b_names
            self.posterior_covariance = pd.DataFrame(joint, names, names)
            sigma = standard_deviations(joint)
            self.calibration_uncertainty = dict(zip(g_names + b_names, sigma[n_q:], strict=True))
        return dict(zip(knob_names, best_u[:n_q].tolist(), strict=True)), normal
