"""The tracking fitter: magnet knob strengths from turn-by-turn data.

:class:`TrackingFitter` manages the data and workers, the optimisation and the uncertainties.
What is tracked comes from its plan (:mod:`accelmo.tracking.plans`).
"""

from __future__ import annotations

import dataclasses
import gc
import logging
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from accelmo.analysis.scoring import score_result
from accelmo.backend import get_backend
from accelmo.config import TrackingDataConfig, TrackingParameters, WorkerRuntime
from accelmo.dashboard import FitDashboard
from accelmo.fitting.bpm_readout import (
    ReadoutLayout,
    only_bpm_readout,
    roll_names,
    without_bpm_readout,
)
from accelmo.fitting.config import OutputConfig
from accelmo.fitting.lifecycle import run_with_workers
from accelmo.fitting.lm_loop import FitInterrupted, run_levenberg_marquardt
from accelmo.fitting.objective import FitObjective
from accelmo.fitting.priors import (
    Prior,
    Priors,
    knob_mean_prior,
    knob_sigma_array,
    ridge_prior,
)
from accelmo.fitting.results import FitDiagnostics, FitResult
from accelmo.fitting.setup import MachineSetup
from accelmo.fitting.uncertainty import standard_deviations
from accelmo.fitting.worker import WorkerConfig
from accelmo.fitting.worker_logging import with_worker_log
from accelmo.machine.accelerators.base import without_kickers
from accelmo.optimisers.levenberg_marquardt import LevenbergMarquardtConfig
from accelmo.tracking.data_manager import DataManager
from accelmo.tracking.dispatch.setup import TrackingWorkerConfig, plan_workers
from accelmo.tracking.dispatch.split import measurement_setting
from accelmo.tracking.kick_groups import KICK_KNOB_RE, KICK_PARAM_RE, KickGroups
from accelmo.tracking.lm_problem import TrackingLMProblem
from accelmo.tracking.memory import required_batches
from accelmo.tracking.optimisation.loop import OptimisationLoop
from accelmo.tracking.orbit_errors import OrbitErrors
from accelmo.tracking.priors import constraint_priors, log_pulls, prior_widths
from accelmo.tracking.ranges import resolve_bpm_ranges
from accelmo.tracking.session import TrackingSession
from accelmo.tracking.tune_prior import OPTICS_KNOBS, TunePrior
from accelmo.tracking.uncertainty import UncertaintyCollection
from accelmo.tracking.uncertainty_report import (
    collect_uncertainty,
    knob_covariance,
    parameter_covariance,
    uncertainty_info,
)

#: LM stops after this many accepted steps in a row that each lower the chi² by less than this fraction.
LM_STALL_TOLERANCE = 1e-6
#: Below this chi² the stall test is absolute: ``abs(Δχ²) < 1e-12`` ends a noise-free fit.
LM_CHI2_FLOOR = 1e-6
LM_STALL_PATIENCE = 5
#: TrackingParameters fields only the LM solver fits.
LM_ONLY_PARAMETERS = (
    "fit_start_coords",
    "start_bpms",
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from accelmo.analysis import DegeneracyReport
    from accelmo.config import OptimiserConfig
    from accelmo.fitting.config import SequenceConfig
    from accelmo.machine.accelerators import Accelerator
    from accelmo.tracking.config.models import (
        CheckpointConfig,
        MeasurementConfig,
    )
    from accelmo.tracking.plans import TrackingPlan

    #: ``(epoch, train_loss, validation_loss, grad_norm, true_diff)``
    LossCallback = Callable[[int, float, float | None, float, float], None]

logger = logging.getLogger(__name__)


def tracking_lm_config(max_iterations: int) -> LevenbergMarquardtConfig:
    """The tracking LM solver: stops after several stalled steps, since early steps can be tiny."""
    return LevenbergMarquardtConfig(
        max_iterations=max_iterations,
        loss_relative_tolerance=LM_STALL_TOLERANCE,
        loss_relative_floor=LM_CHI2_FLOOR,
        loss_stall_patience=LM_STALL_PATIENCE,
    )


@dataclass(frozen=True)
class FitterOptions:
    """Optional inputs shared by every tracking fitter.

    Attributes:
        initial_knob_strengths: Starting knob values (optimisation space; a
            ``deltap`` becomes ``pt``). Knobs left out keep the model value; fixed
            strengths outside the fitted knobs are set in every model.
        true_strengths: Known answer, as a dict or knob file, for diagnostics.
        debug: Debug every backend: worker logs at DEBUG and, for MAD-NG, its debug mode.
        output_config: Logging, TensorBoard and uncertainty settings.
        checkpoint_config: Periodic checkpointing and restore (Adam and L-BFGS only).
        loss_callback: Called after every epoch (LM: accepted iteration) with its losses per point.
        initial_starts: Start (x, px, y, py) per particle in session order, replacing
            the measured starts before the first evaluation.
        parameters: BPM gains, start coordinates and prior widths fitted with the knobs.
    """

    initial_knob_strengths: dict[str, float] | None = None
    true_strengths: Path | dict[str, float] | None = None
    debug: bool = False
    output_config: OutputConfig = field(default_factory=OutputConfig)
    checkpoint_config: CheckpointConfig | None = None
    loss_callback: LossCallback | None = None
    initial_starts: np.ndarray | None = None
    parameters: TrackingParameters = field(default_factory=TrackingParameters)


class TrackingFitter:
    """Recovers magnet knob strengths from turn-by-turn tracking, via MAD-NG.

    Composes a :class:`~accelmo.fitting.setup.MachineSetup` (model,
    BPM ranges, starting knobs), the measurement :class:`DataManager`, a
    :class:`~accelmo.tracking.session.TrackingSession` per run and the
    :class:`~accelmo.tracking.optimisation.loop.OptimisationLoop`.

    ``plan`` says what is tracked:

    * :class:`~accelmo.tracking.plans.ArcByArcTrackingPlan`: the arcs between chosen BPMs.
    * :class:`~accelmo.tracking.plans.ACDArcByArcTrackingPlan`: the same for AC-dipole data,
      ranges rerouted so none straddles the dipole.
    * :class:`~accelmo.tracking.plans.KickerTrackingPlan`: forward from a kicker marker.
    * :class:`~accelmo.tracking.plans.ACDTrackingPlan`: both ways from the AC-dipole markers.
    * :class:`~accelmo.tracking.plans.ACDMultiTurnTrackingPlan`: many turns through the model
      AC kickers (``acd_drive_tunes``, knobs of the ``acd`` family). Its start closure needs
      Levenberg-Marquardt, ``fit_start_coords`` and ``include_uncertainty=False``.

    All inputs and results are in optimisation space.
    """

    def __init__(
        self,
        plan: TrackingPlan,
        *,
        accelerator: Accelerator,
        solver: OptimiserConfig | LevenbergMarquardtConfig,
        sequence_config: SequenceConfig,
        measurement_config: MeasurementConfig,
        runtime: WorkerRuntime | None = None,
        tracking_data: TrackingDataConfig | None = None,
        options: FitterOptions | None = None,
    ):
        options = options if options is not None else FitterOptions()
        if plan.closure:
            if not isinstance(solver, LevenbergMarquardtConfig):
                raise ValueError("The start closure needs the Levenberg-Marquardt solver")
            if not options.parameters.fit_start_coords:
                raise ValueError("The start closure needs fit_start_coords")
            if options.output_config.include_uncertainty:
                raise ValueError(
                    "The start closure has no uncertainty propagation: set include_uncertainty=False"
                )
        if not isinstance(solver, LevenbergMarquardtConfig) and (
            lm_only := [name for name in LM_ONLY_PARAMETERS if getattr(options.parameters, name)]
        ):
            raise ValueError(f"{lm_only} need the LM solver")
        tracking_data = plan.configure(tracking_data or TrackingDataConfig())
        if tracking_data.num_batches is None and getattr(solver, "optimiser_type", None) == "adam":
            raise ValueError("Adam steps once per batch: set TrackingDataConfig(num_batches=...)")
        accelerator.log_optimisation_targets()
        self.dashboard = FitDashboard("tracking fit")
        self.dashboard.fact("observables", "x y px py" if tracking_data.optimise_momenta else "x y")

        self.tracking_plan = plan
        self.options = options
        self.runtime = runtime or WorkerRuntime()
        self.tracking_data = tracking_data
        self.parameters = options.parameters
        self.measurement_config = measurement_config
        details = measurement_config.details
        self.details = details
        self.machine_deltaps = [d.machine_deltap for d in details]
        self._ring_tunes = None
        #: The files' mean orbits have errors of their own (``MeasurementDetails.orbit_errors``).
        self.has_orbit_errors = any(d.orbit_errors is not None for d in details)
        if self.has_orbit_errors and not isinstance(solver, LevenbergMarquardtConfig):
            raise ValueError("orbit_errors need the Levenberg-Marquardt solver")
        # Per-file BPM the measurement turns are recorded from; in kicker mode,
        # fall back to the marker when a file does not set its own.
        self.first_bpms = [d.first_bpm or plan.first_bpm_fallback for d in details]

        with self.dashboard.phase("model"):
            self.machine = MachineSetup(
                accelerator,
                sequence_config,
                output_config=options.output_config,
                cycle_marker=plan.cycle_marker,
                anchor_mode=plan.tracking_anchor_mode,
                anchor_markers=plan.tracking_anchor_sources,
                initial_knob_strengths=options.initial_knob_strengths,
                true_strengths=options.true_strengths,
                debug=options.debug,
                # The fitter's own model matches the workers': the first file that sets each.
                machine_state=next((d.machine_state for d in details if d.machine_state), None),
                b2_errors=next((d.b2_errors for d in details if d.b2_errors), None),
            )
            self.ranges = resolve_bpm_ranges(self.machine, plan)
        #: Per file, the workers one of its turn batches fans out to.
        self.worker_plans: dict[int, list[TrackingWorkerConfig]]
        with self.dashboard.phase("data"):
            self.data_manager: DataManager | None = self._load_data()
        # Every BPM the fit reads gets an x and a y gain (and a roll); markers are not BPMs.
        self.readout = ReadoutLayout(
            tuple(b for b in self.machine.all_bpms if b not in self.tracking_plan.extra_markers)
            if self.parameters.bpm_gain_sigma is not None
            else (),
            rolls=self.parameters.bpm_roll_sigma is not None,
            offset_planes=tuple(self.parameters.bpm_offset_sigma or ()),
        )
        self.readout_names = self.readout.names
        #: Every fitted parameter, in uncertainty order: magnet knobs, then the readout.
        self.knob_names = list(self.machine.knob_names) + self.readout_names
        #: Shared kick amplitudes, ``None`` without ``kick_groups``.
        self.kicks = (
            None
            if self.parameters.kick_groups is None
            else KickGroups(self.knob_names, self.parameters.kick_groups, len(self.readout_names))
        )
        #: What the solver fits and the priors and covariance act on.
        self.param_names = self.knob_names if self.kicks is None else self.kicks.names
        self.lm_config: LevenbergMarquardtConfig | None = None
        #: Prior width per fitted parameter (0 = none), from ``knob_sigmas`` as POCO resolves it.
        self.knob_sigma = knob_sigma_array(self.param_names, self.parameters.knob_sigmas or {})
        self.optimiser_config: OptimiserConfig | None = None
        if isinstance(solver, LevenbergMarquardtConfig):
            self.lm_config = solver
        else:
            self.optimiser_config = solver
        if self.kicks is not None and self.lm_config is None:
            raise ValueError("kick_groups needs the Levenberg-Marquardt solver")
        self.loop = self._new_loop()
        #: How the last run ended.
        self.diagnostics: FitDiagnostics | None = None
        #: Start (x, px, y, py) per particle from the last LM run with ``fit_start_coords``.
        self.fitted_starts = np.zeros((0, 4))
        self.solved_starts = np.zeros((0, 4))
        #: LM chi-square Gauss-Newton Hessian at the best point (knobs, then starts), priors included.
        self.lm_hessian = np.zeros((0, 0))
        self.data_loss = float("nan")
        #: The workers of the current or last run.
        self.session: TrackingSession | None = None

    def _new_loop(self) -> OptimisationLoop | None:
        """The optimisation loop of one run; ``None`` for Levenberg-Marquardt."""
        if self.optimiser_config is None:
            return None
        return OptimisationLoop(
            self.machine.knob_names,
            self.machine.true_strengths,
            self.optimiser_config,
            self.tracking_data.num_batches,
        )

    def run(self) -> FitResult:
        """Run the optimisation; knobs and uncertainties are in optimisation space."""
        self.diagnostics = None
        self.fitted_starts = np.zeros((0, 4))
        self.solved_starts = np.zeros((0, 4))
        self.lm_hessian = np.zeros((0, 0))
        self.solved_knobs: dict[str, float] | None = None
        checkpoint_config = self.options.checkpoint_config
        run_log = self.machine.make_run_log(
            "tracking_opt",
            resume=checkpoint_config is not None and checkpoint_config.restore_from_checkpoint,
        )
        include_uncertainty = self.machine.output_config.include_uncertainty
        start_knobs = self.with_readout(self.machine.worker_start_knobs)
        if self.data_manager is None:
            self.data_manager = self._load_data()  # rebuilds the worker plans, may add batches
        self.loop = self._new_loop()
        if run_log is not None:
            self.dashboard.run_log_path = run_log.directory
            chosen = self.machine.output_config.python_logfile
            self.worker_plans = {
                idx: [with_worker_log(plan, chosen, run_log.directory) for plan in plans]
                for idx, plans in self.worker_plans.items()
            }
        if not include_uncertainty:
            self.dashboard.skip("uncertainty")

        def body() -> tuple[dict[str, float], UncertaintyCollection | None]:
            with self.dashboard.phase("workers"):
                session = self.start_session(start_knobs)
                if self.options.initial_starts is not None:
                    session.send_init_condition_updates(self.options.initial_starts)
            self._show_run_facts(session)
            # The workers hold their own copies of the data now.
            self.data_manager = None
            gc.collect()

            priors = self._priors()
            if self.lm_config is not None:
                final_knobs = self._solve_lm(session, run_log, self.lm_config, priors)
            else:
                final_knobs = self._solve_first_order(session, run_log, priors)
            self.solved_knobs = final_knobs
            log_pulls(priors, self._vector(final_knobs))

            # Workers still hold the last batch's knobs; the uncertainty must be
            # propagated at the knobs we return.
            if include_uncertainty:
                session.set_training_knobs(final_knobs)
            workers_propagate = include_uncertainty and not self.has_orbit_errors
            hessians = (self.parameters.uncertainty_hessian,) if workers_propagate else ()
            with self.dashboard.phase("uncertainty") if include_uncertainty else nullcontext():
                return final_knobs, collect_uncertainty(
                    session, final_knobs, hessians, run_log, self.dashboard
                )

        try:
            final_knobs, collection = run_with_workers(
                body,
                fallback=lambda interrupt: (self._interrupted_knobs(interrupt, start_knobs), None),
                stop_workers=self._terminate_session,
                run_log=run_log,
            )
        finally:
            self.dashboard.close()
        cov = (
            knob_covariance(self.lm_hessian, len(self.param_names))
            if self.has_orbit_errors and include_uncertainty and self.lm_hessian.size
            else self._covariance(collection, final_knobs)
        )
        uncertainties = self._sigmas(cov, final_knobs)
        if run_log is not None and cov is not None:
            run_log.record_covariance(self.param_names, cov)
        params = dict(zip(self.param_names, self._vector(final_knobs).tolist(), strict=True))
        result = FitResult(
            knobs=without_bpm_readout(final_knobs),
            uncertainties=without_bpm_readout(uncertainties),
            diagnostics=self.diagnostics if self.loop is None else self.loop.diagnostics,
            extra=only_bpm_readout(final_knobs),
            extra_uncertainties=only_bpm_readout(uncertainties),
            uncertainty=uncertainty_info(collection),
            fit_knobs=without_bpm_readout(params),
            covariance=None
            if cov is None
            else pd.DataFrame(cov, self.param_names, self.param_names),
        )
        score_result(
            self.machine.accelerator,
            self.machine.output_config,
            result.fit_knobs,
            result.covariance,
            name="tracking",
            machine_state=next((d.machine_state for d in self.details if d.machine_state), None),
            b2_errors=next((d.b2_errors for d in self.details if d.b2_errors), None),
        )
        return result

    def _interrupted_knobs(
        self, interrupt: KeyboardInterrupt, start_knobs: dict[str, float]
    ) -> dict[str, float]:
        """The best knobs of a fit stopped by Ctrl-C, the start if there are none yet."""
        if self.solved_knobs is not None:
            return self.solved_knobs
        if self.loop is not None:
            return self.loop.best.value or start_knobs
        if not isinstance(interrupt, FitInterrupted) or interrupt.best is None:
            return start_knobs
        self.fitted_starts = interrupt.problem.starts(interrupt.best)
        return interrupt.problem.knobs(interrupt.best)

    def _show_run_facts(self, session: TrackingSession) -> None:
        """Put what the run is made of on the dashboard."""
        validation = (
            f" (val {session.n_validation_points:,})" if session.n_validation_points else ""
        )
        self.dashboard.fact("points", f"{session.n_training_points:,}{validation}")
        self.dashboard.fact(
            "knobs", f"{len(self.machine.knob_names)}  readout {len(self.readout_names)}"
        )
        self.dashboard.fact("batches", self.tracking_data.num_batches)
        self.dashboard.fact(
            "workers",
            f"{len(session.training.metadata)} train + {len(session.validation.metadata)} val",
        )

    def recompute_uncertainties(
        self,
        knobs: dict[str, float],
        hessians: tuple[str, ...] = ("gauss_newton", "true"),
    ) -> dict[str, dict[str, float]]:
        """Recompute the uncertainties at fixed ``knobs`` with each Hessian, in one worker session.

        ``knobs`` is every optimisation parameter: the fit's ``knobs`` and its gains (``extra``),
        or a run log's knobs at a step. Returns the 1-sigma uncertainties by knob name for each
        Hessian that ran (a requested true Hessian that cannot run is replaced, see
        :meth:`TrackingSession.stop_and_collect_uncertainty`) and logs their ratio. With
        ``start_bpms`` it needs the Hessian of a :meth:`run` of this fitter.
        """
        self._refuse_orbit_errors()
        if self.parameters.start_bpms is not None and not self.lm_hessian.size:
            raise ValueError("start_bpms uncertainties need run() first")
        start_knobs = self.with_readout(knobs)
        session = self.start_session(self.machine.worker_start_knobs | start_knobs)
        try:
            if self.parameters.start_bpms is not None:
                starts = self.solved_starts
            elif self.fitted_starts.size:
                starts = self.fitted_starts
            else:
                starts = self.options.initial_starts
            if starts is not None:
                session.send_init_condition_updates(starts)
            collection = session.stop_and_collect_uncertainty(len(start_knobs), hessians)
        except BaseException:
            self._terminate_session()
            raise
        sigmas = {
            hessian: self._sigmas(
                self._covariance(UncertaintyCollection({hessian: matrices}), start_knobs),
                start_knobs,
            )
            for hessian, matrices in collection.matrices.items()
        }
        logger.info("Uncertainties by Hessian (%s), %.1f s", ", ".join(sigmas), collection.seconds)
        if len(sigmas) == 2:
            (name_a, sig_a), (name_b, sig_b) = sigmas.items()
            ratios = np.array([sig_b[k] / sig_a[k] for k in sig_a if sig_a[k] > 0.0])
            if ratios.size:
                logger.info(
                    "%s / %s sigma ratio: min %.4g, median %.4g, max %.4g over %d knobs",
                    name_b,
                    name_a,
                    ratios.min(),
                    np.median(ratios),
                    ratios.max(),
                    ratios.size,
                )
        return sigmas

    def _solve_first_order(
        self, session: TrackingSession, run_log, priors: Priors
    ) -> dict[str, float]:
        """Adam or L-BFGS epochs with the same priors as the LM; returns the best knobs."""
        assert self.loop is not None
        initial_knobs = self.with_readout(self.machine.initial_knobs)
        self.dashboard.begin_fit(
            max_epochs=self.loop.config.max_epochs,
            n_points=session.n_training_points,
            n_params=len(self.knob_names),
            start_knobs=initial_knobs,
            knob_sigmas=dict(zip(self.knob_names, self.knob_sigma, strict=True)),
            gain_names=self.readout_names,
            roll_names=roll_names(self.readout_names),
            stage_epochs=self.loop.config.stage_epochs,
        )
        return self.loop.run(
            initial_knobs,
            session.training.channels,
            n_points=session.n_training_points,
            batch_particles=session.batch_particles,
            run_log=run_log,
            dashboard=self.dashboard,
            checkpoint_config=self.options.checkpoint_config,
            validation_loss_fn=session.validation_loss,
            loss_callback=self.options.loss_callback,
            gain_names=self.readout_names,
            priors=priors,
        )

    def _solve_lm(
        self,
        session: TrackingSession,
        run_log,
        lm_config: LevenbergMarquardtConfig,
        priors: Priors,
    ) -> dict[str, float]:
        """Levenberg-Marquardt over every batch; returns the best knobs.

        With ``fit_start_coords`` every particle's start (x, px, y, py) joins the
        parameters after the knobs (see :class:`TrackingLMProblem`); the fitted starts are
        kept in :attr:`fitted_starts`.
        """
        problem = self._lm_problem(session, priors)
        initial = problem.initial_params(self.with_readout(self.machine.initial_knobs))
        names = problem.param_names()
        self.dashboard.begin_fit(
            max_epochs=lm_config.max_iterations,
            n_points=session.n_training_points,
            n_params=len(names),
            start_knobs=dict(zip(names, initial.tolist(), strict=True)),
            knob_sigmas=dict(zip(self.param_names, self.knob_sigma, strict=True)),
            gain_names=self.readout_names,
            roll_names=roll_names(self.readout_names),
            loss_is_total=True,
            unit="iter",
            rate_name="λ",
        )
        if self.options.checkpoint_config is not None:
            logger.warning("The LM solver writes and restores no checkpoint")
        on_iteration = None
        if (callback := self.options.loss_callback) is not None:
            n_points = session.n_training_points

            def on_iteration(iteration, loss, validation_loss, grad_norm):
                # Per weighted point, as the optimiser callback and the validation loss are.
                callback(
                    iteration,
                    loss / n_points,
                    validation_loss,
                    grad_norm / n_points,
                    float("nan"),
                )

        optimiser, self.diagnostics = run_levenberg_marquardt(
            initial,
            problem,
            lm_config,
            run_log=run_log,
            param_names=names,
            dashboard=self.dashboard,
            on_iteration=on_iteration,
        )
        best = optimiser.best.value
        #: Training chi-square per weighted point at the best parameters, priors excluded.
        self.data_loss = (
            float(optimiser.best.loss)
            - problem.priors.loss(best[: problem.n_params])
            - problem.closure_losses.get(best.tobytes(), 0.0)
        ) / session.n_training_points
        self.fitted_starts = problem.starts(best)
        best_hessian = optimiser.best_hessian
        self.lm_hessian = np.zeros((0, 0)) if best_hessian is None else best_hessian
        problem.push_starts(best)  # the last trial may have been rejected
        if problem.start_map is not None:
            self.solved_starts = problem.start_map.at(best)
        return problem.knobs(best)

    def _lm_problem(self, session: TrackingSession, priors: Priors) -> TrackingLMProblem:
        return TrackingLMProblem(
            session,
            list(self.knob_names),
            len(self.readout_names),
            self.tracking_data.num_batches,
            self.parameters,
            priors,
            self.tracking_plan.closure,
            self.kicks,
            OrbitErrors(
                [d.orbit_errors for d in self.details],
                [config.file_idx for config in session.training.metadata],
                [config.bpm_names for config in session.training.metadata],
            )
            if self.has_orbit_errors
            else None,
        )

    @contextmanager
    def joint_objective(self) -> Iterator[FitObjective]:
        """This fit's part of a joint fit (:class:`~accelmo.joint.JointFitter`), workers running."""
        if self.lm_config is None:
            raise ValueError("A joint fit needs the Levenberg-Marquardt solver")
        session = self.start_session()
        try:
            if self.options.initial_starts is not None:
                session.send_init_condition_updates(self.options.initial_starts)
            problem = self._lm_problem(session, Priors([], len(self.param_names)))
            initial = problem.initial_params(self.with_readout(self.machine.initial_knobs))
            names = problem.param_names()
            private = [
                n for n in self.param_names if KICK_KNOB_RE.match(n) or KICK_PARAM_RE.match(n)
            ]
            yield FitObjective(
                problem,
                names,
                initial,
                self._widths(),
                self._constraints(),
                frozenset(private + names[len(self.param_names) :]),
            )
        finally:
            session.terminate()

    def _widths(self) -> np.ndarray:
        """See :func:`~accelmo.tracking.priors.prior_widths`."""
        return prior_widths(self.knob_sigma, self.readout_names, self.parameters)

    def _constraints(self) -> list[Prior]:
        """See :func:`~accelmo.tracking.priors.constraint_priors`."""
        start = self._vector(self.with_readout(self.machine.initial_knobs))
        priors = constraint_priors(
            self.param_names, dict(zip(self.param_names, start, strict=True)), self.parameters
        )
        if self.parameters.natural_tunes is not None:
            priors += self._tune_prior()
        if pattern := self.parameters.zero_mean_knob_pattern:
            members = self.machine.model.knob_plan.members
            priors.append(knob_mean_prior(pattern, self.param_names, members))
        return priors

    def _tune_prior(self) -> list[Prior]:
        """The prior on the natural tunes, none without free optics knobs."""
        columns = [i for i, n in enumerate(self.param_names) if n.endswith(OPTICS_KNOBS)]
        if columns and self._ring_tunes is None:
            on_momentum = min(self.details, key=lambda d: abs(d.machine_deltap))
            self._ring_tunes = get_backend("madng").RingTunes(
                without_kickers(self.machine.accelerator),
                on_momentum.machine_state or {},
                [self.param_names[i] for i in columns],
                on_momentum.b2_errors,
                self.machine.accelerator.dp2pt(on_momentum.machine_deltap),
            )
        if not columns:
            return []
        return [
            TunePrior(
                self._ring_tunes,
                columns,
                len(self.param_names),
                self.parameters.natural_tunes,
                self.parameters.natural_tune_sigma,
            )
        ]

    def _priors(self) -> Priors:
        """Every Gaussian prior on the fitted parameters (``param_names``), for either solver."""
        sigma = self._widths()
        width = [ridge_prior("width", sigma)] if sigma.any() else []
        return Priors(width + self._constraints(), len(self.param_names))

    def _vector(self, knobs: dict[str, float]) -> np.ndarray:
        """``knobs`` as the parameter vector, in ``param_names`` order."""
        if self.kicks is not None:
            return self.kicks.params(knobs)
        return np.array([knobs[name] for name in self.knob_names])

    def with_readout(self, knobs: dict[str, float]) -> dict[str, float]:
        """``knobs`` plus each readout parameter they lack, at ``initial_knob_strengths`` or zero."""
        initial = self.options.initial_knob_strengths or {}
        readout = {n: float(knobs.get(n, initial.get(n, 0.0))) for n in self.readout_names}
        return {**knobs, **readout}

    def start_session(
        self,
        start_knobs: dict[str, float] | None = None,
        *,
        enable_validation: bool | None = None,
    ) -> TrackingSession:
        """Start the workers, as :meth:`run` does, and return their session.

        ``start_knobs`` defaults to :attr:`MachineSetup.worker_start_knobs`;
        ``enable_validation`` to the tracking plan's choice. The data are reloaded
        if a previous run released them. Stop the session (or
        :meth:`TrackingSession.terminate` it) when done.
        """
        if self.data_manager is None:
            self.data_manager = self._load_data()
        if enable_validation is None:
            enable_validation = self.tracking_plan.enable_validation
        data = self.data_manager
        if start_knobs is None:
            start_knobs = self.with_readout(self.machine.worker_start_knobs)
        self.session = TrackingSession(
            self.machine.accelerator,
            self.runtime,
            self.tracking_data,
            self.parameters,
            turn_batches=data.turn_batches,
            validation_turn_batches=data.validation_turn_batches if enable_validation else [],
            file_turn_map=data.file_map,
            worker_plans=self.worker_plans,
            machine_deltaps=self.machine_deltaps,
            readout=self.readout,
        )
        self.session.start(data.tracks, start_knobs)
        return self.session

    def build_initial_normal_matrix(
        self, start_knobs: dict[str, float] | None = None
    ) -> tuple[np.ndarray, list[str]]:
        """Accumulate the Gauss-Newton normal matrix ``A = JᵀWJ`` at the initial knobs
        (or at ``start_knobs``).

        This starts the tracking workers exactly as :meth:`run` does, then requests
        the worker-side Hessians *without taking a single optimisation step*, so the
        returned matrix describes the problem the optimiser is about to face. Workers
        are shut down before returning; the fitter can still :meth:`run` afterwards.

        Returns:
            Tuple of (normal matrix, knob names) with the knob names in the row/column
            order of the matrix.
        """
        self._refuse_orbit_errors()
        try:
            session = self.start_session(start_knobs)
            normal, _ = session.stop_and_collect_uncertainty(
                len(self.knob_names), ("gauss_newton",)
            ).primary
        except BaseException:
            self._terminate_session()
            raise
        if self.kicks is not None:
            knobs = self.with_readout(self.machine.worker_start_knobs | (start_knobs or {}))
            jacobian = self.kicks.jacobian(self.kicks.params(knobs))
            normal = jacobian.T @ normal @ jacobian
        return normal, list(self.param_names)

    def check_degeneracy(self, **analyse_kwargs) -> DegeneracyReport:
        """Diagnose unconstrained knob directions before optimising.

        Builds the normal matrix at the initial knobs and analyses its eigenspectrum.
        Keyword arguments are forwarded to
        :func:`accelmo.analysis.analyse_degeneracy` (e.g. ``rel_tol``, ``scale``).
        """
        from accelmo.analysis import analyse_degeneracy

        normal_matrix, knob_names = self.build_initial_normal_matrix()
        return analyse_degeneracy(normal_matrix, knob_names, **analyse_kwargs)

    def _refuse_orbit_errors(self) -> None:
        if self.has_orbit_errors:
            raise ValueError("The workers' normal matrix does not include the orbit errors")

    def _terminate_session(self) -> None:
        if self.session is not None:
            self.session.terminate()

    def _covariance(
        self, collection: UncertaintyCollection | None, knobs: dict[str, float]
    ) -> np.ndarray | None:
        """See :func:`~accelmo.tracking.uncertainty_report.parameter_covariance`, at ``knobs``."""
        params = self._vector(knobs)
        chained = self.lm_hessian if self.parameters.start_bpms is not None else None
        return parameter_covariance(
            collection,
            self._priors().precision(params),
            chained if chained is not None and chained.size else None,
            None if self.kicks is None else self.kicks.jacobian(params),
        )

    def _sigmas(self, cov: np.ndarray | None, knobs: dict[str, float]) -> dict[str, float]:
        """1-sigma uncertainty of each knob from the parameter ``cov``; zero when not computed."""
        if cov is not None and self.kicks is not None:
            jacobian = self.kicks.jacobian(self._vector(knobs))
            cov = jacobian @ cov @ jacobian.T
        sigmas = np.zeros(len(self.knob_names)) if cov is None else standard_deviations(cov)
        return dict(zip(self.knob_names, sigmas.tolist(), strict=True))

    def _load_data(self) -> DataManager:
        """Load the measurement files, plan the workers, batch the turns and fix ``num_batches``."""
        machine = self.machine
        data = DataManager(
            self.tracking_plan.observed_bpms(machine.bpms_in_range, machine.all_bpms),
            machine.all_bpms,
            self.tracking_data,
            self.runtime.worker_limit,
            self.measurement_config.files,
            tracking_plan=self.tracking_plan,
            first_bpms=self.first_bpms,
            extra_markers=list(self.tracking_plan.extra_markers),
            settings=[measurement_setting(d) for d in self.details],
        )
        data.load_track_data()
        output_config = machine.output_config
        self.worker_plans = {
            idx: plan_workers(
                WorkerConfig(
                    accelerator=machine.accelerator,
                    magnet_range=machine.sequence_config.magnet_range,
                    machine_state=self.details[idx].machine_state,
                    b2_errors=self.details[idx].b2_errors,
                    bad_bpms=machine.sequence_config.bad_bpms,
                    debug=self.options.debug,
                    engine_logfile=output_config.engine_logfile,
                    python_logfile=output_config.python_logfile,
                ),
                self.ranges,
                idx,
                tracks.kick_plane,
                set(tracks.marker_col),
            )
            for idx, tracks in data.tracks.items()
        }
        fan_out = max(len(plans) for plans in self.worker_plans.values())
        data.prepare_turn_batches(fan_out)
        planned = len(data.turn_batches)
        n_files = len({data.file_map[batch[0]] for batch in data.turn_batches})
        while True:
            try:
                num_batches = self._batches_that_fit(data)
                break
            except MemoryError:
                # Even one-turn batches do not fit: only fewer workers free more memory.
                if len(data.turn_batches) <= n_files:
                    raise
                data.split_training_turns((len(data.turn_batches) - 1) * fan_out, fan_out)
        if len(data.turn_batches) < planned:
            logger.warning(
                "Memory fits %d chunks of turns, not the %d the worker limit allows",
                len(data.turn_batches),
                planned,
            )
        self.tracking_data = dataclasses.replace(self.tracking_data, num_batches=num_batches)
        data.tracking_data = self.tracking_data
        return data

    def _batches_that_fit(self, data: DataManager) -> int:
        """The fewest batches, at least those asked for, with which every planned worker fits in memory."""
        plan = self.tracking_plan
        # Readings of one particle at one BPM, in units of the calibrated x and y of one turn.
        readings = plan.turns_per_track * (2 if self.tracking_data.optimise_momenta else 1)
        chunks, workers = [], 0
        for batch in data.turn_batches:
            plans = self.worker_plans[data.file_map[batch[0]]]
            workers += len(plans)
            points = readings * sum(len(worker.bpm_names) for worker in plans)
            chunks.append((len(batch), points) if plan.splits_batches else (1, len(batch) * points))
        workers += sum(
            len(self.worker_plans[data.file_map[batch[0]]])
            for batch in data.validation_turn_batches
        )
        return required_batches(
            min(self.tracking_data.num_batches or 1, *(turns for turns, _ in chunks)),
            chunks,
            workers,
            len(self.machine.knob_names),
            self.machine.accelerator.backend,
        )
