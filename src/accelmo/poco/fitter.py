"""Levenberg-Marquardt base fitter of POCO and the measured-optics observables."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from accelmo.analysis.scoring import score_result
from accelmo.dashboard import FitDashboard
from accelmo.fitting.bpm_readout import roll_names
from accelmo.fitting.lifecycle import run_with_workers
from accelmo.fitting.lm_loop import FitInterrupted, LMPoint, LMProblem, run_levenberg_marquardt
from accelmo.fitting.objective import FitObjective
from accelmo.fitting.pool import WorkerPool
from accelmo.fitting.priors import (
    Priors,
    knob_sigma_array,
    ridge_prior,
)
from accelmo.fitting.protocol import Evaluate, LossReply, Start
from accelmo.fitting.reduction import reduce_replies, total_loss
from accelmo.fitting.results import FitDiagnostics, FitResult
from accelmo.fitting.setup import MachineSetup
from accelmo.fitting.uncertainty import (
    covariance,
    hessian_uncertainties,
    standard_deviations,
    warn_if_singular,
)
from accelmo.fitting.worker import WorkerConfig
from accelmo.fitting.worker_logging import with_worker_log
from accelmo.optimisers.levenberg_marquardt import LevenbergMarquardtConfig
from accelmo.poco.workers.closed_twiss import OBSERVABLE_KINDS, Observable, ObservableKind

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping
    from pathlib import Path

    from accelmo.config import WorkerRuntime
    from accelmo.fitting.config import OutputConfig, SequenceConfig
    from accelmo.machine.accelerators import Accelerator
    from accelmo.machine.machine_state import MachineState

logger = logging.getLogger(__name__)


#: Measurement columns backing each fittable observable, as
#: ``observable -> (value column, error column)`` in the measured
#: optics frame.
#:
#: ``mu1``/``mu2`` are special: the measured frame carries the *cumulative* phase
#: and its cumulative variance, which are differenced into per-interval advances
#: (with the variance difference) by :func:`_advance_targets`.
#:
#: ``betx``/``bety``/``alfx``/``alfy`` are the physical-plane projections, never
#: ``beta11``/``beta22``/``alfa11``/``alfa22`` (MAD-NG's generalised-mode
#: columns, only meaningful with ``coupling=true`` -- see
#: ``mad_scripts/closed_orbit``). Phase advance has no such projected name in
#: MAD-NG (confirmed against its own optical-function name list: only
#: ``mu``/``dmu`` with a mode-index suffix exist, no ``mux``/``muy``), so
#: ``mu1``/``mu2`` remain mode-indexed on both sides here.
MEASUREMENT_COLUMNS: dict[str, tuple[str, str]] = {
    "x": ("X", "ERRX"),
    "y": ("Y", "ERRY"),
    "betx": ("BETX", "ERRBETX"),
    "bety": ("BETY", "ERRBETY"),
    "alfx": ("ALFX", "ERRALFX"),
    "alfy": ("ALFY", "ERRALFY"),
    "dx": ("DX", "ERRDX"),
    "dy": ("DY", "ERRDY"),
    "dpx": ("DPX", "ERRDPX"),
    "dpy": ("DPY", "ERRDPY"),
    # ``MUX``/``MUY`` are what ``build_twiss_from_measurements`` names the
    # cumulative phase it accumulates from the measured adjacent advances, paired
    # with the cumulative ``mu1_var``/``mu2_var``. Both are differenced back into
    # per-interval advances by :func:`_advance_targets`.
    "mu1": ("MUX", "mu1_var"),
    "mu2": ("MUY", "mu2_var"),
    # One value for the ring, repeated on every row.
    "q1": ("Q1", "ERRQ1"),
    "q2": ("Q2", "ERRQ2"),
    # Real and imaginary part of the coupling resonance driving terms.
    "f1001r": ("F1001R", "ERRF1001R"),
    "f1001i": ("F1001I", "ERRF1001I"),
    "f1010r": ("F1010R", "ERRF1010R"),
    "f1010i": ("F1010I", "ERRF1010I"),
}

#: Observables fitted when the caller does not choose: everything the closed
#: twiss and an omc3 optics measurement independently have in common, except the
#: tune and the coupling, which a caller asks for. All of
#: them are fitted by default: each family constrains a different combination of
#: the knobs, and inverse-variance weighting gives a noisy family little weight.
#: Narrow this only to isolate an effect, as the tests do.
#:
#: ``dpx``/``dpy`` are the one exclusion, and it is required for correctness:
#: omc3 does not measure them independently but *derives* them from
#: ``DX``/``DY`` through the model transfer matrix, so including them counts one
#: measurement twice. In the vertical it is worse than redundant - the derivation
#: assumes no vertical dispersion source exists anywhere, which is exactly the
#: hypothesis a ``Dy`` fit is testing. They remain available for callers whose
#: dispersion errors come from somewhere else.
DEFAULT_OBSERVABLES: tuple[str, ...] = (
    "x",
    "y",
    "betx",
    "bety",
    "alfx",
    "alfy",
    "mu1",
    "mu2",
    "dx",
    "dy",
)


class _KnobProblem(LMProblem):
    """The closed-orbit objective over the fitted parameters, summed over the workers.

    The workers return the physical chi²; ``priors`` are centred on the ideal zero-error lattice
    (not on the optimisation start). The first ``n_knobs`` of ``knob_names`` are model knobs (all
    of them by default), the rest the data's own parameters.
    """

    def __init__(
        self,
        knob_names: list[str],
        evaluate_workers: Callable[..., list[LossReply]],
        priors: Priors,
        history: list,
        *,
        loss_only_trials: bool,
        n_knobs: int | None = None,
    ) -> None:
        self.knob_names = knob_names
        self.n_knobs = len(knob_names) if n_knobs is None else n_knobs
        self.evaluate_workers = evaluate_workers
        self.priors = priors
        self.history = history
        self.loss_only_trials = loss_only_trials

    def knobs(self, params: np.ndarray) -> dict[str, float]:
        return dict(zip(self.knob_names, (float(v) for v in params), strict=True))

    def trial_loss(self, params: np.ndarray) -> float | None:
        loss = total_loss(self.evaluate_workers(self.knobs(params), loss_only=True))
        return None if loss is None else loss + self.priors.loss(params)

    def evaluate(self, params: np.ndarray, iteration: int) -> LMPoint:
        reduced = reduce_replies(self.evaluate_workers(self.knobs(params)), len(self.knob_names))
        if reduced.normal is None:
            raise ValueError("The workers returned no Gauss-Newton matrix")
        if reduced.particle_lost:
            return LMPoint(reduced.loss, reduced.grad, 2.0 * reduced.normal, failed=True)
        # BPM and corrector gains share a scale, so their data matrix is always singular
        if iteration == 0 and self.n_knobs == len(self.knob_names):
            warn_if_singular(reduced.normal, self.knob_names)  # before the prior is added
        loss, grad, hessian = self.priors.terms(params)
        reduced.normal *= 2.0
        reduced.normal += hessian
        return LMPoint(reduced.loss + loss, reduced.grad + grad, reduced.normal, failed=False)

    def on_accept(self, params: np.ndarray, point: LMPoint) -> None:
        knobs = dict(list(self.knobs(params).items())[: self.n_knobs])
        self.history.append((knobs, float(point.loss)))


class LMFitter:
    """Shared lifecycle and Levenberg-Marquardt solve of the full-ring closed-orbit/closed-twiss fitters.

    Subclasses set ``worker_class`` and build :attr:`worker_payloads`, one
    ``(WorkerConfig, data)`` per worker, in their own ``__init__``.
    """

    worker_class: type
    log_suffix: str
    fit_label: str
    #: Whether ``accelerator.optimise_energy`` is supported: ``pt`` is then fitted as the last knob.
    supports_energy: bool = False
    #: Whether a rejected step costs a plain-orbit chi² instead of a full evaluation (orbit-only workers).
    loss_only_trials: bool = False

    def __init__(
        self,
        accelerator: Accelerator,
        sequence_config: SequenceConfig,
        *,
        runtime: WorkerRuntime,
        lm_config: LevenbergMarquardtConfig | None = None,
        initial_knob_strengths: dict[str, float] | None = None,
        true_strengths: Path | dict[str, float] | None = None,
        use_errors: bool = True,
        knob_sigmas: Mapping[str, float] | None = None,
        output_config: OutputConfig | None = None,
        b2_errors: Path | None = None,
        machine_state: MachineState | None = None,
        debug: bool = False,
    ) -> None:
        if accelerator.optimise_energy and not self.supports_energy:
            raise ValueError(
                f"{type(self).__name__} does not support accelerator.optimise_energy; "
                "measurement momenta are fixed pt inputs"
            )

        self.lm_config = lm_config or LevenbergMarquardtConfig()
        self.sequence_config = sequence_config
        self.diagnostics: FitDiagnostics | None = None
        #: Fitted parameters that are not model knobs, after the knobs, and their prior widths.
        self.extra_names: list[str] = []
        self.extra_widths = np.zeros(0)
        #: Their fitted values and 1-sigma uncertainties after :meth:`run`.
        self.extra_result: dict[str, float] = {}
        self.extra_uncertainties: dict[str, float] = {}
        #: ``(knobs, loss)`` of every accepted iteration, in order
        self.history: list[tuple[dict[str, float], float]] = []
        #: Posterior inverse covariance (data + prior) at the best point of the last run, in parameter order.
        self.posterior_normal: np.ndarray | None = None
        #: Posterior covariance over the knobs and extra parameters, set if there are extra ones.
        self.posterior_covariance: pd.DataFrame | None = None
        self.dashboard = FitDashboard(self.fit_label)
        self.dashboard.skip("data")
        self.dashboard.skip("uncertainty")
        with self.dashboard.phase("model"):
            self.machine = MachineSetup(
                accelerator,
                sequence_config,
                output_config=output_config,
                initial_knob_strengths=initial_knob_strengths,
                true_strengths=true_strengths,
                debug=debug,
            )
        self.worker_payloads: list = []
        self.runtime = runtime
        self.debug = debug
        #: Known LHC dipole b2 error table, applied to every worker's sequence; the interface
        #: also needs the tune knobs that compensate it, from ``machine_state``.
        self.b2_errors = b2_errors
        self.machine_state = machine_state

        self.use_errors = use_errors
        #: Gaussian prior width of each knob (0 = free); see :func:`knob_sigma_array`.
        self.knob_sigma = knob_sigma_array(self.machine.knob_names, knob_sigmas or {})

    def close(self) -> None:
        """Shut down the MAD process of the model; call once the fit (and any use of its model) is done."""
        self.machine.close()

    def run(self) -> FitResult:
        """Run the Levenberg-Marquardt fit on one worker per payload."""
        self._reset_results()
        run_log = self.machine.make_run_log(self.log_suffix)
        if run_log is not None:
            chosen = self.machine.output_config.python_logfile
            self.worker_payloads = [
                (with_worker_log(config, chosen, run_log.directory), data)
                for config, data in self.worker_payloads
            ]
        pool = WorkerPool(max_busy=self.runtime.worker_limit)
        knob_names = list(self.machine.knob_names)
        initial_knobs = self.machine.initial_knobs

        if run_log is not None:
            self.dashboard.run_log_path = run_log.directory

        def fallback(interrupt: KeyboardInterrupt) -> tuple[dict[str, float], None]:
            if isinstance(interrupt, FitInterrupted) and interrupt.best is not None:
                return self._interrupted_knobs(interrupt), None
            return dict(initial_knobs), None

        def body() -> tuple[dict[str, float], np.ndarray | None]:
            with self.dashboard.phase("workers"):
                self.start_workers(pool)
            self.dashboard.fact("workers", len(self.worker_payloads))
            self.dashboard.fact("knobs", len(knob_names))
            return self._solve(pool.channels, run_log)

        try:
            knobs, normal_matrix = run_with_workers(
                body,
                fallback=fallback,
                stop_workers=pool.stop,
                run_log=run_log,
            )
        finally:
            self.dashboard.close()
        logger.info("%s optimisation complete.", self.fit_label)
        self.posterior_normal = normal_matrix
        if not self.machine.output_config.include_uncertainty:
            sigmas = np.zeros(len(knob_names))
        elif normal_matrix is None:
            sigmas = np.full(len(knob_names), np.nan)
        elif self.posterior_covariance is not None:
            sigmas = standard_deviations(self.posterior_covariance.to_numpy())
        else:
            sigmas = hessian_uncertainties(normal_matrix)
        posterior = self.posterior_covariance
        if (
            posterior is None
            and normal_matrix is not None
            and self.machine.output_config.include_uncertainty
        ):
            posterior = pd.DataFrame(covariance(normal_matrix), knob_names, knob_names)
        result = FitResult(
            knobs=self.machine.accelerator.format_result_knobs(knobs),
            uncertainties=self.machine.accelerator.format_result_uncertainties(
                dict(zip(knob_names, sigmas.tolist(), strict=False))
            ),
            diagnostics=self.diagnostics,
            extra=dict(self.extra_result),
            extra_uncertainties=dict(self.extra_uncertainties),
            fit_knobs=dict(knobs),
            covariance=posterior,
        )
        score_result(
            self.machine.accelerator,
            self.machine.output_config,
            {name: value for name, value in knobs.items() if name in self.machine.knob_names},
            posterior,
            name=self.log_suffix,
            machine_state=self.machine_state,
            b2_errors=self.b2_errors,
        )
        return result

    def _reset_results(self) -> None:
        """Forget the last run's results."""
        self.diagnostics = None
        self.posterior_normal = None
        self.posterior_covariance = None
        self.extra_result = {}
        self.extra_uncertainties = {}

    def start_workers(self, pool: WorkerPool) -> None:
        """Spawn one worker per payload in ``pool``, each at the initial knobs."""
        for worker_id, (config, data) in enumerate(self.worker_payloads):
            pool.spawn(self.worker_class, worker_id, data, config, self.runtime).send(
                Start(dict(self.machine.initial_knobs))
            )

    def _interrupted_knobs(self, interrupt: FitInterrupted) -> dict[str, float]:
        """The knobs at the best point of an interrupted fit."""
        return self._split(interrupt.best)

    def _split(self, params: np.ndarray) -> dict[str, float]:
        """The knobs of ``params``; the rest goes to :attr:`extra_result`."""
        knob_names = self.machine.knob_names
        values = params.tolist()
        self.extra_result = dict(zip(self.extra_names, values[len(knob_names) :], strict=True))
        return dict(zip(knob_names, values[: len(knob_names)], strict=True))

    def _worker_config(self, measured_bpms: list[str]) -> WorkerConfig:
        """Full-ring worker config; BPMs without a measurement are bad, so twiss does not observe them."""
        measured = set(measured_bpms)
        unmeasured = [bpm for bpm in self.machine.all_bpms if bpm not in measured]
        return WorkerConfig(
            accelerator=self.machine.accelerator,
            magnet_range=self.sequence_config.magnet_range,
            machine_state=self.machine_state if self.b2_errors is not None else None,
            b2_errors=self.b2_errors,
            bad_bpms=unmeasured + list(self.sequence_config.bad_bpms or []),
            debug=self.debug,
            engine_logfile=self.machine.output_config.engine_logfile,
            python_logfile=self.machine.output_config.python_logfile,
        )

    def _param_names(self) -> list[str]:
        """The model knobs, then the extra parameters."""
        return list(self.machine.knob_names) + self.extra_names

    def _initial(self, names: list[str]) -> np.ndarray:
        """The starting value of each of ``names``."""
        return np.array([float(self.machine.initial_knobs.get(name, 0.0)) for name in names])

    def _widths(self) -> np.ndarray:
        """The zero-centred prior width of each parameter (0 = free)."""
        return np.concatenate([self.knob_sigma, self.extra_widths])

    def _constraints(self, names: list[str]) -> list:
        """Priors on the parameters ``names`` beyond their widths."""
        return []

    def _problem(self, channels, names: list[str], priors: Priors) -> _KnobProblem:
        """The objective over ``names``, evaluated by the workers behind ``channels``."""
        return _KnobProblem(
            names,
            lambda knobs, **kwargs: self._evaluate_workers(channels, knobs, **kwargs),
            priors,
            self.history,
            loss_only_trials=self._loss_only_trials(),
            n_knobs=len(self.machine.knob_names),
        )

    def _loss_only_trials(self) -> bool:
        """Whether this fit's trial points are evaluated with the loss alone."""
        return self.loss_only_trials and not self.machine.accelerator.optimise_energy

    @contextmanager
    def joint_objective(self) -> Iterator[FitObjective]:
        """This fit's part of a joint fit (:class:`~accelmo.joint.JointFitter`), workers running."""
        names = self._param_names()
        pool = WorkerPool(max_busy=self.runtime.worker_limit)
        try:
            self.start_workers(pool)
            yield FitObjective(
                self._problem(pool.channels, names, Priors([], len(names))),
                names,
                self._initial(names),
                self._widths(),
                self._constraints(names),
            )
        finally:
            pool.stop()

    def _solve(self, channels, run_log) -> tuple[dict[str, float], np.ndarray | None]:
        """Levenberg-Marquardt solve over every parameter; returns the best knobs and the posterior normal matrix there.

        The closed twiss is close to linear in the knob strengths over the range
        a fit explores, so a curvature-preconditioned step converges in a few
        iterations and, unlike plain gradient descent, resolves the weakly
        conditioned directions made identifiable by the multi-delta measurements.
        """
        names = self._param_names()
        initial = self._initial(names)
        priors = Priors(
            [ridge_prior("knob", self._widths()), *self._constraints(names)], len(names)
        )
        problem = self._problem(channels, names, priors)
        self.begin_dashboard_fit(names, initial)
        optimiser, self.diagnostics = run_levenberg_marquardt(
            initial,
            problem,
            self.lm_config,
            run_log=run_log,
            param_names=names,
            dashboard=self.dashboard,
        )
        knobs = self._split(optimiser.best.value)
        # Half the chi² Hessian (prior included) at the best point is the posterior inverse covariance.
        hessian = optimiser.best_hessian
        if hessian is None:
            return knobs, None
        normal = 0.5 * hessian
        if self.extra_names and self.machine.output_config.include_uncertainty:
            joint = covariance(normal)
            joint = 0.5 * (joint + joint.T)
            self.posterior_covariance = pd.DataFrame(joint, names, names)
            sigma = standard_deviations(joint)[len(knobs) :]
            self.extra_uncertainties = dict(zip(self.extra_names, sigma.tolist(), strict=True))
        return knobs, normal

    def begin_dashboard_fit(self, param_names: list[str], initial: np.ndarray) -> None:
        """Start the dashboard's fit stage for parameters ``param_names`` starting at ``initial``."""
        self.dashboard.begin_fit(
            max_epochs=self.lm_config.max_iterations,
            n_points=None,
            n_params=len(param_names),
            start_knobs=dict(zip(param_names, initial.tolist(), strict=True)),
            knob_sigmas=dict(zip(self.machine.knob_names, self.knob_sigma, strict=True)),
            gain_names=self.extra_names,
            roll_names=roll_names(self.extra_names),
            loss_is_total=True,
            unit="iter",
            rate_name="λ",
        )

    def _evaluate_workers(
        self, channels, knobs: dict[str, float], *, loss_only: bool = False
    ) -> list[LossReply]:
        """Send ``knobs`` to the workers and return the replies to be summed, in order."""
        return channels.request_all(Evaluate(knobs, loss_only=loss_only))


def load_measurement(measurement: pd.DataFrame, observables: tuple[str, ...]) -> pd.DataFrame:
    """Validate a measured optics set (DataFrame indexed by BPM name) for the fit.

    Args:
        measurement: DataFrame carrying the columns listed in :data:`MEASUREMENT_COLUMNS`.
        observables: Observable names that must be present.

    Returns:
        Copy of ``measurement``. Missing error columns are filled with NaN.
        Individual NaN errors drop their own points; an observable whose errors
        are *all* unusable is rejected by :func:`build_observable` unless the
        caller passes ``use_errors=False``, because a family with no variances
        cannot be weighted commensurably against families that have them.
    """
    measurement = measurement.copy()

    missing = [
        MEASUREMENT_COLUMNS[name][0]
        for name in observables
        if MEASUREMENT_COLUMNS[name][0] not in measurement.columns
    ]
    if missing:
        raise ValueError(f"Measurement is missing required columns: {sorted(missing)}")

    for name in observables:
        err_column = MEASUREMENT_COLUMNS[name][1]
        if err_column not in measurement.columns:
            measurement[err_column] = np.nan
    return measurement


def _advance_targets(
    measurement: pd.DataFrame, bpms: list[str], value_column: str, var_column: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-interval phase advance, its variance and the interval ends from a cumulative measurement.

    ``build_twiss_from_measurements`` accumulates the measured adjacent advances
    into a cumulative phase (and a cumulative variance), so differencing
    consecutive BPMs recovers exactly the independent advances that were measured
    - and their independent variances. The modulo keeps the result in ``[0, 1)``
    to match the wrapped model advance. A BPM without a phase in this plane ends no
    interval: the interval runs on to the next one that has it.
    """
    phase = measurement.loc[bpms, value_column].to_numpy(dtype=float)
    cumulative_var = measurement.loc[bpms, var_column].to_numpy(dtype=float)
    ends = np.flatnonzero(np.isfinite(phase))
    return np.mod(np.diff(phase[ends]), 1.0), np.diff(cumulative_var[ends]), ends


def measured_bpms(all_bpms: list[str], measurement: pd.DataFrame, label: str) -> list[str]:
    """The model BPMs that have a measurement, in model order; at least two."""
    bpms = [bpm for bpm in all_bpms if bpm in measurement.index]
    if len(bpms) < 2:
        raise ValueError(f"Fewer than two model BPMs have a measurement ({label}).")
    logger.info(
        "Fit (%s) over %d measured BPMs (%d model BPMs unobserved)",
        label,
        len(bpms),
        len(all_bpms) - len(bpms),
    )
    return bpms


def build_observable(
    name: str,
    measurement: pd.DataFrame,
    bpms: list[str],
    use_errors: bool,
    pt: float,
) -> Observable:
    """Extract one observable's targets and variances from a measurement frame."""
    value_column, err_column = MEASUREMENT_COLUMNS[name]
    kind, ends = OBSERVABLE_KINDS[name], None

    if kind is ObservableKind.ADVANCE:
        # The phase "error" column is already a cumulative *variance*, so
        # differencing gives the per-interval variance directly.
        targets, variances, ends = _advance_targets(measurement, bpms, value_column, err_column)
    else:
        rows = bpms[:1] if kind is ObservableKind.TUNE else bpms
        targets = measurement.loc[rows, value_column].to_numpy(dtype=float)
        errors = measurement.loc[rows, err_column].to_numpy(dtype=float)
        variances = errors**2

    usable = np.isfinite(variances) & (variances > 0)
    if use_errors and not np.any(usable):
        finite = np.isfinite(variances)
        raise ValueError(
            f"Observable {name!r} (pt={pt:g}) has no usable measurement errors: "
            f"n={variances.size}, finite={int(np.count_nonzero(finite))}, "
            f"positive=0, zero={int(np.count_nonzero(finite & (variances == 0)))}, "
            f"negative={int(np.count_nonzero(finite & (variances < 0)))}. "
            f"Column {err_column!r} is empty or identically zero. A 1/<target^2> "
            "fallback weight is not used: it is in this family's own physical units, "
            "so against families with real variances it would effectively remove the "
            "family from the fit. Supply real errors, or set use_errors=False so every "
            "family is normalised the same way."
        )

    if not use_errors:
        # Weight each family by the inverse of its own mean square target. Without
        # this an unweighted fit would be dominated by whichever family happens to
        # carry the largest numbers (beta in metres against orbit in millimetres),
        # which is a units artefact rather than a statement about information.
        # Safe only because *no* family carries real variances in this branch.
        scale = float(np.mean(targets[np.isfinite(targets)] ** 2)) if targets.size else 1.0
        if not np.isfinite(scale) or scale <= 0.0:
            scale = 1.0
        variances = np.full_like(targets, scale, dtype=float)
    elif not np.all(usable):
        logger.warning(
            "Observable '%s' (pt=%g): %d/%d points have no usable error and carry zero weight.",
            name,
            pt,
            int(np.count_nonzero(~usable)),
            usable.size,
        )

    return Observable(name=name, targets=targets, variances=variances, ends=ends)
