"""The epoch loop of the tracking fit with Adam (mini-batch) or L-BFGS (full batch)."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.linalg import block_diag

from accelmo.fitting.protocol import Evaluate
from accelmo.fitting.reduction import reduce_replies
from accelmo.fitting.results import FitDiagnostics
from accelmo.optimisers.adam import AdamOptimiser
from accelmo.optimisers.base import BestTracker
from accelmo.optimisers.lbfgs import LBFGSOptimiser
from accelmo.tracking.optimisation.checkpointing import OptimisationCheckpointer
from accelmo.tracking.optimisation.scheduler import LRScheduler

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from accelmo.config import OptimiserConfig
    from accelmo.dashboard import FitDashboard
    from accelmo.fitting.priors import Priors
    from accelmo.fitting.protocol import WorkerChannels
    from accelmo.runlog import RunLog
    from accelmo.tracking.config.models import CheckpointConfig

LOGGER = logging.getLogger(__name__)
OPTIMISERS = {cls.OPTIMISER_NAME: cls for cls in (AdamOptimiser, LBFGSOptimiser)}
#: Optimisers that need the gradient of the whole epoch: one step after summing every batch.
FULL_BATCH_OPTIMISERS = ("lbfgs",)


@dataclass
class EpochState:
    """What one epoch produced: the knobs after it and the numbers logged for it."""

    epoch: int
    knobs: dict[str, float]
    #: Training chi-square per weighted point.
    loss: float
    grad_norm: float
    lr: float
    started: float
    #: Distance of ``knobs`` from the true strengths (see :meth:`OptimisationLoop._true_diff`).
    true_diff: float = 0.0
    validation_loss: float | None = None
    new_best: bool = False

    @property
    def selection_loss(self) -> float:
        """The loss best-selection and early stopping use: validation when available."""
        return self.validation_loss if self.validation_loss is not None else self.loss


class OptimisationLoop:
    """Runs epochs of Adam or L-BFGS steps over the training workers.

    Each epoch sends every batch to the workers, steps the optimiser after each
    one (Adam) or once on the summed gradient (L-BFGS), then validates, picks the best knobs so far and checks the stopping
    rules. :attr:`best` holds the result; :attr:`diagnostics` how the run ended.
    """

    def __init__(
        self,
        knob_names: list[str],
        true_strengths: dict[str, float],
        config: OptimiserConfig,
        num_batches: int,
    ):
        self.knob_names = knob_names
        self.true_strengths = true_strengths
        self.config = config
        self.num_batches = num_batches
        self.gain_names: list[str] = []
        self.priors: Priors | None = None
        self.smoothed_loss_change = 0.0
        #: Best knobs so far and their selection loss; empty until the first epoch.
        self.best: BestTracker[dict[str, float]] = BestTracker(value={})
        #: How the last :meth:`run` ended.
        self.diagnostics: FitDiagnostics | None = None
        optimiser_cls = OPTIMISERS[config.optimiser_type]
        self.optimiser = optimiser_cls(**optimiser_cls.config_kwargs(config, len(knob_names)))
        self.scheduler = LRScheduler(
            warmup_epochs=config.warmup_epochs,
            decay_epochs=config.decay_epochs,
            start_lr=config.warmup_lr_start,
            max_lr=config.max_lr,
            min_lr=config.min_lr,
        )

    def run(
        self,
        knobs: dict[str, float],
        channels: WorkerChannels,
        *,
        n_points: int,
        batch_particles: Sequence[int],
        run_log: RunLog | None = None,
        dashboard: FitDashboard | None = None,
        checkpoint_config: CheckpointConfig | None = None,
        validation_loss_fn: Callable[[dict[str, float]], float | None] | None = None,
        loss_callback: Callable[[int, float, float | None, float, float], None] | None = None,
        gain_names: list[str] | None = None,
        priors: Priors | None = None,
    ) -> dict[str, float]:
        """Optimise from ``knobs`` and return the best knobs found.

        ``batch_particles`` are the training particles of every batch: a batch's gradient is
        scaled by all particles over its own, and it carries its share of the priors.

        The loss is the training chi-square per weighted point (``n_points``). ``validation_loss_fn``
        scores the knobs after each epoch on held-out data.
        ``gain_names`` are the BPM readout parameters (BPM by BPM, as
        :class:`~accelmo.fitting.bpm_readout.ReadoutLayout` orders them), carried in the
        knobs but not stepped by the optimiser: after every batch each BPM's take a
        Gauss-Newton step at the current magnets from the sums the workers return. ``priors``
        (over ``knob_names`` then ``gain_names``, as the LM's) add their loss and
        derivatives once per epoch, shared over the batches. The gains enter linearly, so for them the step lands
        on the least-squares (MAP) value. ``dashboard`` is redrawn after every epoch.
        """
        if len(batch_particles) != self.num_batches:
            raise ValueError(f"{len(batch_particles)} batch sizes for {self.num_batches} batches")
        scales = [sum(batch_particles) / count for count in batch_particles]
        self.gain_names = list(gain_names or [])
        self.priors = priors
        if self.gain_names:
            knobs = {**knobs, **{k: knobs.get(k, 0.0) for k in self.gain_names}}
        checkpointer = OptimisationCheckpointer(self, checkpoint_config)

        prev_loss = None
        start_epoch = 0
        if checkpointer.restore:
            checkpoint_state = checkpointer.load(base_current_knobs=knobs)
            knobs = checkpoint_state["current_knobs"]
            prev_loss = checkpoint_state["prev_loss"]
            start_epoch = checkpoint_state["next_epoch"]
            stage_epochs = self.config.stage_epochs
            if stage_epochs and start_epoch % stage_epochs == 0:
                # A new stage: its data, and so its loss, differ from the last stage's.
                prev_loss = None
                self.best = BestTracker(value={})
                self.smoothed_loss_change = 0.0

        if run_log is not None:
            run_log.begin(knobs, resume_step=start_epoch if checkpointer.restore else None)

        last_completed_epoch = start_epoch - 1
        stop_reason = "max_epochs"
        epochs_run = start_epoch
        for epoch in range(start_epoch, self.config.max_epochs):
            epochs_run = epoch + 1
            state = self._run_epoch(epoch, knobs, channels, n_points, scales)
            knobs = state.knobs
            state.true_diff = self._true_diff(knobs)
            if validation_loss_fn is not None:
                state.validation_loss = validation_loss_fn(knobs)
            state.new_best = self._select_best(state)

            stop = self._should_stop(state, prev_loss)
            prev_loss = state.selection_loss
            last_completed_epoch = epoch
            if stop is None and checkpointer.should_save_periodic(epoch):
                checkpointer.save(epoch, knobs, prev_loss)

            self._log_epoch(state, run_log, dashboard)
            if loss_callback is not None:
                loss_callback(
                    epoch, state.loss, state.validation_loss, state.grad_norm, state.true_diff
                )
            if stop is not None:
                stop_reason = stop
                break

        if checkpointer.should_save_final(last_completed_epoch):
            checkpointer.save(last_completed_epoch, knobs, prev_loss)
        if dashboard is not None:
            dashboard.finish(stop_reason)
        self.diagnostics = FitDiagnostics(
            converged=stop_reason != "max_epochs",
            reason=stop_reason,
            iterations=epochs_run,
            best_loss=self.best.loss,
        )
        if run_log is not None:
            run_log.finish(
                reason=stop_reason, iterations=epochs_run, best_loss=float(self.best.loss)
            )
        return self.best.value

    def _run_epoch(
        self,
        epoch: int,
        knobs: dict[str, float],
        channels: WorkerChannels,
        n_points: int,
        scales: Sequence[float],
    ) -> EpochState:
        """Evaluate every batch, stepping the optimiser after each one (after the last for
        :data:`FULL_BATCH_OPTIMISERS`, on the gradient summed over all batches).

        A batch in which any worker lost its particles stops the stepping, and the
        epoch's knobs revert to those it started from.
        """
        started = time.time()
        lr = self.scheduler(epoch % (self.config.stage_epochs or epoch + 1))
        loss = 0.0
        grad = np.zeros(len(self.knob_names))
        start_knobs = knobs
        particle_lost = False
        full_batch = self.config.optimiser_type in FULL_BATCH_OPTIMISERS
        for batch, scale in enumerate(scales):
            replies = channels.request_all(Evaluate(knobs, batch))
            reduced = reduce_replies(replies, len(self.knob_names))
            prior = self._prior_terms(knobs)
            particle_lost = particle_lost or reduced.particle_lost
            if particle_lost:
                loss += reduced.loss
                grad += reduced.grad
                continue
            prior_loss, prior_grad, prior_hess = prior
            m = len(self.knob_names)
            batch_grad = reduced.grad + prior_grad[:m] / scale
            loss += reduced.loss + prior_loss / scale
            grad += batch_grad
            if not full_batch:
                knobs = self._step(knobs, batch_grad * scale / n_points, lr)
            if self.gain_names:
                assert reduced.readout_sums is not None
                readout_prior = (prior_grad[m:] / scale, prior_hess[m:, m:] / scale)
                knobs = {**knobs, **self._readout_step(knobs, reduced.readout_sums, readout_prior)}

        if full_batch and not particle_lost:
            knobs = self._step(knobs, grad / n_points, lr)

        if particle_lost:
            LOGGER.warning(
                "Epoch %d: particle loss detected — rejecting knob updates and restoring "
                "pre-epoch parameters",
                epoch,
            )
            knobs = start_knobs

        loss /= n_points
        grad /= n_points
        grad_norm = float(np.linalg.norm(grad[grad != 0.0]))
        return EpochState(epoch, knobs, loss, grad_norm, lr, started)

    def _step(self, knobs: dict[str, float], grad: np.ndarray, lr: float) -> dict[str, float]:
        """One optimiser step from ``knobs`` along ``grad``."""
        params = np.array([knobs[k] for k in self.knob_names])
        return {**knobs, **dict(zip(self.knob_names, self.optimiser.step(params, grad, lr)))}

    def _prior_terms(self, knobs: dict[str, float]) -> tuple[float, np.ndarray, np.ndarray]:
        """The priors' loss, gradient and Hessian over ``knob_names`` then ``gain_names``."""
        names = [*self.knob_names, *self.gain_names]
        if self.priors is None:
            return 0.0, np.zeros(len(names)), np.zeros((len(names),) * 2)
        return self.priors.terms(np.array([knobs[name] for name in names]))

    def _readout_step(
        self,
        knobs: dict[str, float],
        sums: np.ndarray,
        prior: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> dict[str, float]:
        """One Gauss-Newton step of every readout parameter from one batch's summed
        ``(Jᵀ W r, Jᵀ W J)`` per BPM plus the batch's share of the priors' (gradient, Hessian).

        An unobserved BPM without a prior has a zero block and keeps its parameters.
        """
        params = np.array([knobs[name] for name in self.gain_names])
        normal = block_diag(*sums[..., 1:])
        rhs = sums[..., 0].ravel()
        if prior is not None:  # the priors' chi² derivatives, halved like the sums
            normal = normal + prior[1] / 2.0
            rhs = rhs + prior[0] / 2.0
        step = np.linalg.pinv(normal) @ rhs
        return dict(zip(self.gain_names, (params - step).tolist(), strict=True))

    def _select_best(self, state: EpochState) -> bool:
        """Record ``state`` as the best epoch if its loss is the lowest so far."""
        if state.selection_loss < self.best.loss:
            self.best.record(state.selection_loss, state.knobs.copy())
            return True
        return False

    def _should_stop(self, state: EpochState, prev_loss: float | None) -> str | None:
        """The reason to stop after ``state``, or ``None`` to carry on.

        Always updates the smoothed relative loss change, so call it once per epoch.
        Never stops a staged fit (``stage_epochs``) early.
        """
        if prev_loss is not None:
            loss = state.selection_loss
            change = abs(loss - prev_loss) / abs(prev_loss) if prev_loss != 0 else 0
            self.smoothed_loss_change = self._smooth(self.smoothed_loss_change, change)
            if (
                not self.config.stage_epochs
                and self.smoothed_loss_change < self.config.loss_change_tolerance
                and state.epoch
                > self.config.loss_change_min_epoch_fraction * self.config.max_epochs
            ):
                return "loss_converged"
        return None

    def _smooth(self, average: float, value: float) -> float:
        """Exponential moving average; the first value (``average`` exactly 0) starts it."""
        if average == 0.0:
            return value
        alpha = self.config.loss_change_alpha
        return alpha * average + (1.0 - alpha) * value

    def _true_diff(self, knobs: dict[str, float]) -> float:
        """Sum of absolute differences from the true strengths (the sum of the knobs without them)."""
        if not self.true_strengths:
            return sum(knobs.values())
        return np.sum([abs(knobs[k] - v) for k, v in self.true_strengths.items()])

    def _log_epoch(
        self, state: EpochState, run_log: RunLog | None, dashboard: FitDashboard | None
    ) -> None:
        """Record the epoch in the run log and on the dashboard."""
        epoch_time = time.time() - state.started
        if run_log is not None:
            run_log.log(
                state.epoch,
                loss=state.loss,
                validation_loss=state.validation_loss,
                grad_norm=state.grad_norm,
                learning_rate=state.lr,
                true_diff=float(state.true_diff),
                epoch_time=epoch_time,
                new_best=state.new_best,
            )
            run_log.record_knobs(state.epoch, state.knobs)
        if dashboard is not None:
            dashboard.update(
                epoch=state.epoch,
                loss=state.loss,
                validation_loss=state.validation_loss,
                grad_norm=state.grad_norm,
                lr=state.lr,
                epoch_time=epoch_time,
                true_diff=float(state.true_diff),
                knobs=state.knobs,
                new_best=state.new_best,
            )
