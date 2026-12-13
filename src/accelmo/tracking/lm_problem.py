"""The tracking Levenberg-Marquardt objective: knobs, BPM readout and optionally the particle starts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.sparse import block_diag, eye

from accelmo.fitting.bpm_readout import without_bpm_readout
from accelmo.fitting.lm_loop import LMPoint, LMProblem
from accelmo.fitting.protocol import Evaluate
from accelmo.fitting.reduction import reduce_replies

if TYPE_CHECKING:
    from collections.abc import Callable

    from accelmo.config import TrackingParameters
    from accelmo.fitting.priors import Priors
    from accelmo.fitting.protocol import TrackingReply
    from accelmo.tracking.kick_groups import KickGroups
    from accelmo.tracking.session import TrackingSession

#: A refresh that moves no start coordinate by more than this (m, rad) leaves the objective unchanged.
LM_REFRESH_ATOL = 1e-12


@dataclass(frozen=True)
class StartGainMap:
    """Starts as a linear function of the BPM gains: ``s(g) = starts + jacobian @ (g - gains)``.

    ``starts`` ``(n_particles, 4)`` in :meth:`TrackingSession.send_init_condition_updates`
    order, ``jacobian`` ``(n_particles, 4, n_gains)`` and ``gains`` ``(n_gains,)`` in
    :attr:`TrackingFitter.gain_names` order. See docs/start_gain_chain_rule.md.
    """

    starts: np.ndarray
    jacobian: np.ndarray
    gains: np.ndarray

    def at(self, gains: np.ndarray) -> np.ndarray:
        """Starts at ``gains``."""
        return self.starts + self.jacobian @ (gains - self.gains)


def chain_starts_through_gains(
    grad: np.ndarray,
    hessian: np.ndarray,
    start_grad: np.ndarray,
    knob_start: np.ndarray,
    blocks: np.ndarray,
    jacobian: np.ndarray,
    gains: slice,
) -> tuple[np.ndarray, np.ndarray]:
    """Gradient and Gauss-Newton Hessian of ``L(k, g, s(g))`` from those of ``L(k, g, s)``.

    ``start_grad`` (4P,), ``knob_start`` (n, 4P) and ``blocks`` (P, 4, 4) are the start
    blocks, ``jacobian`` (P, 4, n_gains) is ds/dg and ``gains`` the gains' slice of the
    n parameters. Derivation: docs/start_gain_chain_rule.md.
    """
    ds = jacobian.reshape(-1, jacobian.shape[-1])
    cross = knob_start @ ds
    grad, hessian = grad.copy(), np.array(hessian, dtype=float)
    grad[gains] += ds.T @ start_grad
    hessian[:, gains] += cross
    hessian[gains, :] += cross.T
    hessian[gains, gains] += ds.T @ (block_diag(blocks, format="csr") @ ds)
    return grad, hessian


def closure_pairs(windows: list[tuple[int, int, int]]) -> np.ndarray:
    """``(n_windows, 2)`` rows of the forward and backward particle of every (file, window)."""
    rows: dict[tuple[int, int], dict[int, int]] = {}
    for row, (file_idx, window, sdir) in enumerate(windows):
        rows.setdefault((file_idx, window), {})[sdir] = row
    unpaired = [key for key, pair in rows.items() if set(pair) != {1, -1}]
    if unpaired:
        raise ValueError(f"Windows without both a forward and a backward track: {unpaired[:5]}")
    return np.array([[pair[1], pair[-1]] for pair in rows.values()], dtype=int)


class TrackingLMProblem(LMProblem):
    """Loss, gradient and Gauss-Newton Hessian of the tracking fit over every batch.

    ``names`` are the knobs (magnet knobs, then the BPM readout parameters, the last
    ``n_readout``). The parameters are the knobs, or with ``kicks`` their
    :attr:`~accelmo.tracking.kick_groups.KickGroups.names`, on which the priors act. With ``fit_start_coords`` every training particle's start (x, px, y, py)
    follows them in session particle order and is pushed to the workers before each
    evaluation. With ``starts_follow_gains`` the starts are the callback's
    :class:`StartGainMap` at the trial gains.

    With ``closure`` the forward and backward starts of every window are tied: the forward end
    matches the backward track at its first pass of the forward start marker, and the backward
    end the forward track at its first pass of the backward start marker, over x, px, y, py,
    each weighted by the inverse reconstructed variance at that marker and turn, which must be
    finite and positive. The closure is not part of the data loss.
    """

    loss_only_trials = True

    def __init__(
        self,
        session: TrackingSession,
        names: list[str],
        n_readout: int,
        num_batches: int,
        parameters: TrackingParameters,
        priors: Priors,
        callback: Callable[[dict[str, float], dict[str, float]], np.ndarray | StartGainMap | None]
        | None,
        model_values: dict[str, float],
        closure: bool = False,
        kicks: KickGroups | None = None,
    ) -> None:
        self.session = session
        self.names = names
        self.n_knobs = len(names)
        self.kicks = kicks
        self.n_params = len(names) if kicks is None else len(kicks.names)
        #: The gains within the knobs and within the parameters.
        self.knob_gains = slice(self.n_knobs - n_readout, self.n_knobs)
        self.gains = slice(self.n_params - n_readout, self.n_params)
        self.n_batches = num_batches
        self.fit_starts = parameters.fit_start_coords
        self.follow = parameters.starts_follow_gains
        self.callback = callback
        self.model_values = model_values
        counts = session.training.particle_counts
        self.n_train = sum(counts)
        if self.fit_starts and session.validation:
            raise ValueError("fit_start_coords needs a fit without validation workers")
        if self.follow and (self.fit_starts or not n_readout):
            raise ValueError("starts_follow_gains needs fitted gains and no fit_start_coords")

        #: Gaussian priors on the knob part of the parameters, added once for all batches.
        self.priors = priors
        #: ``(windows, 8)`` weights of ``r1`` (at the backward track's closure marker) then ``r2``.
        self.closure_weights: np.ndarray | None = None
        if closure:
            if not self.fit_starts:
                raise ValueError("The start closure needs fit_start_coords")
            self.pairs = closure_pairs(session.particle_windows)
            variances = session.closure_variances
            if len(variances) != self.n_train or not np.all(
                np.isfinite(variances) & (variances > 0)
            ):
                raise ValueError(
                    "The start closure needs a finite positive x, px, y, py variance at every "
                    "closure marker"
                )
            forward, backward = self.pairs.T
            self.closure_weights = 1.0 / np.concatenate(
                [variances[backward], variances[forward]], axis=1
            )
        #: Closure loss at every evaluated parameter vector (``params.tobytes()``).
        self.closure_losses: dict[bytes, float] = {}
        self.start_map: StartGainMap | None = None  # the callback's latest map
        self._pushed: np.ndarray | None = None  # the starts the workers hold after the last refresh

    def initial_params(self, knobs: dict[str, float]) -> np.ndarray:
        """Knobs in ``names`` order; with fitted starts, the workers' measured starts follow."""
        if self.kicks is None:
            initial = np.array([knobs[name] for name in self.names], dtype=float)
        else:
            initial = self.kicks.params(knobs)
        if not self.fit_starts:
            return initial
        *_, per_batch = self._gather(self.knobs(initial))
        starts = np.zeros((self.n_train, 4))
        for replies, row in zip(per_batch, self._start_slots(per_batch), strict=True):
            for reply, rows in zip(replies, row, strict=True):
                starts[rows] = reply.starts.start
        return np.concatenate([initial, starts.ravel()])

    def param_names(self) -> list[str]:
        """The parameter names, then one ``start_param{i}`` per fitted start coordinate."""
        n_starts = 4 * self.n_train if self.fit_starts else 0
        names = self.names if self.kicks is None else self.kicks.names
        return names + [f"start_param{i}" for i in range(n_starts)]

    def starts(self, params: np.ndarray) -> np.ndarray:
        """The fitted ``(n_particles, 4)`` starts in ``params``; empty without fitted starts."""
        return params[self.n_params :].reshape(-1, 4)

    def knobs(self, params: np.ndarray) -> dict[str, float]:
        """The knobs at ``params``, as a dict by ``names``."""
        values = params[: self.n_params]
        if self.kicks is not None:
            values = self.kicks.knobs(values)
        return dict(zip(self.names, (float(v) for v in values), strict=True))

    def _push_starts(self, params: np.ndarray) -> None:
        """Send the workers the starts that go with ``params`` (fitted, or following the gains)."""
        if self.fit_starts:
            self.session.send_init_condition_updates(self.starts(params))
        if self.start_map is not None:
            self.session.send_init_condition_updates(self.start_map.at(params[self.gains]))

    def trial_loss(self, params: np.ndarray) -> float | None:
        """The loss alone at ``params`` (plain tracking), ``None`` when a particle is lost."""
        self._push_starts(params)
        loss, per_batch = 0.0, []
        for replies, reduced in self._evaluate_batches(self.knobs(params), loss_only=True):
            if reduced.particle_lost:
                return None
            loss += reduced.loss
            per_batch.append(replies)
        if self.closure_weights is not None:
            closure, *_ = self._closure_terms(per_batch, derivatives=False)
            self.closure_losses[params.tobytes()] = closure
            loss += closure
        return loss + self.priors.loss(params[: self.n_params])

    def evaluate(self, params: np.ndarray, iteration: int) -> LMPoint:
        """Push the starts for ``params``, evaluate every batch and chain/prior the result."""
        knobs = self.knobs(params)
        self._push_starts(params)
        loss, grad, hessian, lost, per_batch = self._gather(knobs)
        hessian = np.array(hessian)
        if self.start_map is not None and not lost:
            grad, hessian = chain_starts_through_gains(
                grad,
                hessian,
                *self._start_blocks(per_batch),
                self.start_map.jacobian[: self.n_train],
                self.knob_gains,
            )
        data_loss = loss

        k = self.n_knobs
        n = k + len(params) - self.n_params  # knobs, then the fitted starts
        full_grad, full_hess = np.zeros(n), np.zeros((n, n))
        full_grad[:k], full_hess[:k, :k] = grad, hessian
        if self.fit_starts and not lost:
            start_grad, knob_start, blocks = self._start_blocks(per_batch)
            full_grad[k:] = start_grad
            full_hess[:k, k:] = knob_start
            full_hess[k:, :k] = knob_start.T
            for particle in range(self.n_train):
                cols = slice(k + 4 * particle, k + 4 * particle + 4)
                full_hess[cols, cols] = blocks[particle]
        if self.closure_weights is not None and not lost:
            closure, closure_grad, closure_hess = self._closure_terms(per_batch, derivatives=True)
            self.closure_losses[params.tobytes()] = closure
            loss += closure
            full_grad += closure_grad
            full_hess += closure_hess
        if self.kicks is not None:
            transform = self.kicks.jacobian(params[: self.n_params])
            if n > k:
                transform = block_diag([transform, eye(n - k)], format="csr")
            full_grad = transform.T @ full_grad
            full_hess = transform.T @ (transform.T @ full_hess.T).T
        if not lost:
            prior_loss, prior_grad, prior_hess = self.priors.terms(params[: self.n_params])
            loss += prior_loss
            full_grad[: self.n_params] += prior_grad
            full_hess[: self.n_params, : self.n_params] += prior_hess
        return LMPoint(loss, full_grad, full_hess, lost, extra=data_loss)

    def _closure_terms(
        self, per_batch: list, *, derivatives: bool
    ) -> tuple[float, np.ndarray | None, np.ndarray | None]:
        """Closure loss and, with ``derivatives``, its gradient and Gauss-Newton Hessian.

        Per window ``r1 = end_f - first_b`` and ``r2 = end_b - first_f`` over (x, px, y, py).
        """
        assert self.closure_weights is not None
        n_rows = 4 * self.n_train + self.n_knobs
        states = np.zeros((self.n_train, 2, 4))
        dk = np.zeros((self.n_train, 2, 4, self.n_knobs))
        dc0 = np.zeros((self.n_train, 2, 4, 4))
        slots = self._start_slots(per_batch, lambda reply: len(reply.closure.states))
        for replies, row in zip(per_batch, slots, strict=True):
            for reply, rows in zip(replies, row, strict=True):
                states[rows] = reply.closure.states
                if derivatives:
                    dk[rows] = reply.closure.dk
                    dc0[rows] = reply.closure.dc0
        forward, backward = self.pairs.T
        weights = self.closure_weights
        residual = np.concatenate(
            [states[forward, 1] - states[backward, 0], states[backward, 1] - states[forward, 0]],
            axis=1,
        )  # (windows, 8)
        loss = float(np.sum(weights * residual**2))
        if not derivatives:
            return loss, None, None
        k = self.n_knobs
        grad, hess = np.zeros(n_rows), np.zeros((n_rows, n_rows))
        for (f, b), r, w in zip(self.pairs, residual, weights, strict=True):
            jac = np.zeros((8, k + 8))
            jac[:4, :k] = dk[f, 1] - dk[b, 0]
            jac[4:, :k] = dk[b, 1] - dk[f, 0]
            jac[:4, k : k + 4] = dc0[f, 1]
            jac[:4, k + 4 :] = -dc0[b, 0]
            jac[4:, k : k + 4] = -dc0[f, 0]
            jac[4:, k + 4 :] = dc0[b, 1]
            cols = np.r_[np.arange(k), k + 4 * f + np.arange(4), k + 4 * b + np.arange(4)]
            weighted = jac.T * w
            grad[cols] += 2.0 * weighted @ r
            hess[np.ix_(cols, cols)] += 2.0 * weighted @ jac
        return loss, grad, hess

    def held_out(self, params: np.ndarray, point: LMPoint) -> dict[str, float]:
        """Held-out and training chi-square per weighted point (priors excluded) at the accepted ``params``."""
        validation = self.session.validation_loss(self.knobs(params))
        if validation is None:
            return {}
        return {
            "validation_loss": validation,
            "train_data_loss": point.extra / self.session.n_training_points,
        }

    def refresh(self, params: np.ndarray) -> bool:
        """Rebuild the start conditions from the accepted knobs; True if they moved."""
        if self.callback is None:
            return False
        fitted = self.knobs(params)
        coords = self.callback(
            {**self.model_values, **without_bpm_readout(fitted)}, {**self.model_values, **fitted}
        )
        if coords is None or self.fit_starts:  # fitted starts: the callback only observes
            return False
        if isinstance(coords, StartGainMap):
            if self.start_map is not None:  # the workers hold the old map at these gains
                self._pushed = self.start_map.at(params[self.gains])
            self.start_map = coords
            coords = coords.at(params[self.gains])
        self.session.send_init_condition_updates(coords)
        moved = self._pushed is None or not np.allclose(
            coords, self._pushed, rtol=0.0, atol=LM_REFRESH_ATOL
        )
        self._pushed = coords
        return moved

    def _evaluate_batches(self, knobs: dict[str, float], **flags: bool):
        """Each batch's worker replies and their reduction, evaluated with ``flags`` (see :class:`Evaluate`)."""
        channels = self.session.training.channels
        for batch in range(self.n_batches):
            replies = channels.request_all(Evaluate(knobs, batch, **flags))
            yield replies, reduce_replies(replies, self.n_knobs)

    def _gather(self, knobs: dict[str, float]) -> tuple[float, np.ndarray, np.ndarray, bool, list]:
        """Summed knob loss/grad/Hessian and, per batch, the replies in worker order."""
        n = self.n_knobs
        loss, grad, hessian, lost, per_batch = 0.0, np.zeros(n), np.zeros((n, n)), False, []
        for replies, reduced in self._evaluate_batches(knobs, curvature=True):
            loss += reduced.loss
            grad = grad + reduced.grad
            if reduced.normal is None:
                raise ValueError("The workers returned no Gauss-Newton matrix")
            hessian = hessian + 2.0 * reduced.normal
            lost = lost or reduced.particle_lost
            per_batch.append(replies)
        return loss, grad, hessian, lost, per_batch

    def _start_slots(
        self,
        per_batch: list,
        count: Callable[[TrackingReply], int] = lambda reply: len(reply.starts.start),
    ) -> list[list[slice]]:
        """Global particle rows of each (batch, worker) reply holding ``count`` particles."""
        counts = self.session.training.particle_counts
        worker_first = np.concatenate([[0], np.cumsum(counts)[:-1]])
        done = np.zeros(len(counts), dtype=int)
        slots = []
        for replies in per_batch:
            row = []
            for w, reply in enumerate(replies):
                n = count(reply)
                row.append(slice(worker_first[w] + done[w], worker_first[w] + done[w] + n))
                done[w] += n
            slots.append(row)
        return slots

    def _start_blocks(self, per_batch: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Training particles' dL/ds (4P), d2L/dk ds (knobs, 4P) and d2L/ds2 (P, 4, 4)."""
        start_grad = np.zeros(4 * self.n_train)
        knob_start = np.zeros((self.n_knobs, 4 * self.n_train))
        blocks = np.zeros((self.n_train, 4, 4))
        for replies, row in zip(per_batch, self._start_slots(per_batch), strict=True):
            for reply, rows in zip(replies, row, strict=True):
                cols = slice(4 * rows.start, 4 * rows.stop)
                start_grad[cols] = reply.starts.grad.ravel()
                knob_start[:, cols] = reply.starts.knob_start.reshape(self.n_knobs, -1)
                blocks[rows] = reply.starts.start_start
        return start_grad, knob_start, blocks
