"""The tracking Levenberg-Marquardt objective: knobs, BPM readout and optionally the particle starts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.sparse import block_diag, eye

from accelmo.fitting.lm_loop import LMPoint, LMProblem
from accelmo.fitting.protocol import Evaluate, NearStarts
from accelmo.fitting.reduction import reduce_replies
from accelmo.tracking.start_solve import solve_starts

if TYPE_CHECKING:
    from collections.abc import Callable

    from accelmo.config import TrackingParameters
    from accelmo.fitting.priors import Priors
    from accelmo.fitting.protocol import StartBlocks, TrackingReply
    from accelmo.tracking.kick_groups import KickGroups
    from accelmo.tracking.orbit_errors import OrbitErrors
    from accelmo.tracking.session import TrackingSession


@dataclass(frozen=True)
class StartMap:
    """Starts as a linear function of fitted parameters: ``starts + jacobian @ (p - values)``.

    ``starts`` ``(n_particles, 4)`` are the solved ones at ``values``, in :meth:`TrackingSession.send_init_condition_updates` order;
    ``jacobian`` ``(n_particles, 4, n)`` and ``values`` ``(n,)`` for the last ``n`` of
    :attr:`TrackingFitter.param_names`: the BPM readout alone, or the magnets with it.
    See docs/start_chain_rule.md.
    """

    starts: np.ndarray
    jacobian: np.ndarray
    values: np.ndarray

    def columns(self, n_params: int) -> slice:
        """Where the map's parameters are among ``n_params``."""
        return slice(n_params - len(self.values), n_params)

    def at(self, params: np.ndarray) -> np.ndarray:
        """Starts at the fit's parameters."""
        return self.starts + self.jacobian @ (params[self.columns(len(params))] - self.values)


def chain_starts(
    grad: np.ndarray,
    hessian: np.ndarray,
    start_grad: np.ndarray,
    knob_start: np.ndarray,
    blocks: np.ndarray,
    jacobian: np.ndarray,
    columns: slice,
    step: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Gradient and Gauss-Newton Hessian of ``L(p, s(p) + step)`` from those of ``L(p, s)``.

    ``start_grad`` (4P,), ``knob_start`` (n, 4P) and ``blocks`` (P, 4, 4) are the start
    blocks, ``jacobian`` is ds/dp for the ``columns`` of the n parameters
    the starts depend on, ``step`` (P, 4) the change from the starts of the blocks to s(p).
    Derivation: docs/start_chain_rule.md.
    """
    ds = jacobian.reshape(-1, jacobian.shape[-1])
    cross = knob_start @ ds
    own = block_diag(blocks, format="csr")
    grad, hessian = grad + knob_start @ step.ravel(), np.array(hessian, dtype=float)
    grad[columns] += ds.T @ (start_grad + own @ step.ravel())
    hessian[:, columns] += cross
    hessian[columns, :] += cross.T
    hessian[columns, columns] += ds.T @ (own @ ds)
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


def near_arrays(blocks: StartBlocks) -> tuple[np.ndarray, ...]:
    """``(A^T W A, A^T W r, A^T W J, starts)`` of a batch, particle first."""
    return (
        blocks.start_start / 2.0,
        blocks.grad / 2.0,
        blocks.knob_start.transpose(1, 2, 0) / 2.0,
        blocks.start,
    )


class TrackingLMProblem(LMProblem):
    """Loss, gradient and Gauss-Newton Hessian of the tracking fit over every batch.

    ``names`` are the knobs (magnet knobs, then the BPM readout parameters, the last
    ``n_readout``). The parameters are the knobs, or with ``kicks`` their
    :attr:`~accelmo.tracking.kick_groups.KickGroups.names`, on which the priors act. With ``fit_start_coords`` every training particle's start (x, px, y, py)
    follows them in session particle order and is pushed to the workers before each
    evaluation. With ``start_bpms`` every evaluation takes one solve of the starts from the near
    BPMs (:func:`~accelmo.tracking.start_solve.solve_starts`). An accepted point applies its
    step and takes the loss there; trials move the starts linearly from it.

    With ``closure`` the forward and backward starts of every window are tied: the forward end
    matches the backward track at its first pass of the forward start marker, and the backward
    end the forward track at its first pass of the backward start marker, over x, px, y, py,
    each weighted by the inverse reconstructed variance at that marker and turn, which must be
    finite and positive. The closure is not part of the data loss.

    ``orbit`` integrates an offset per file, BPM and plane out of the data loss.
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
        closure: bool = False,
        kicks: KickGroups | None = None,
        orbit: OrbitErrors | None = None,
    ) -> None:
        self.session = session
        self.names = names
        self.n_knobs = len(names)
        self.kicks = kicks
        self.orbit = orbit
        self.n_params = len(names) if kicks is None else len(kicks.names)
        self.n_readout = n_readout
        self.n_batches = num_batches
        self.fit_starts = parameters.fit_start_coords
        self.follow = parameters.start_bpms is not None
        self.drive_tunes = parameters.start_drive_tunes
        counts = session.training.particle_counts
        self.n_train = sum(counts)
        if self.fit_starts and session.validation:
            raise ValueError("fit_start_coords needs a fit without validation workers")
        if orbit is not None and session.validation:
            raise ValueError("Closed-orbit errors need a fit without validation workers")
        if self.follow and (self.fit_starts or kicks is not None):
            raise ValueError("start_bpms excludes fit_start_coords and kick groups")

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
        self.start_map: StartMap | None = None  # of the accepted point
        self._mapped_at: bytes | None = None  # the parameters of the workers' starts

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

    def push_starts(self, params: np.ndarray) -> None:
        """Send the workers the starts that go with ``params`` (fitted, or rebuilt there)."""
        if self.fit_starts:
            self.session.send_init_condition_updates(self.starts(params))
        if self.start_map is not None and self._mapped_at != params.tobytes():
            self.session.send_init_condition_updates(self.start_map.at(params))
            self._mapped_at = params.tobytes()

    def on_accept(self, params: np.ndarray, point: LMPoint) -> None:
        """Apply the start step: the loss at the solved starts is what trials are compared with."""
        self.start_map = point.extra
        if self.start_map is None:
            return
        self._mapped_at = None
        loss = self.trial_loss(params)
        if loss is None:
            raise ValueError("A particle is lost at the solved starts")
        point.loss = loss

    def _solve_starts(self, params: np.ndarray, per_batch: list) -> tuple[StartMap, np.ndarray]:
        """The map to the solved starts, and their step from those of the near blocks."""
        train = [
            np.zeros((self.n_train, *shape)) for shape in ((4, 4), (4,), (4, self.n_knobs), (4,))
        ]
        for replies, row in zip(per_batch, self._start_slots(per_batch), strict=True):
            for reply, rows in zip(replies, row, strict=True):
                for out, value in zip(train, near_arrays(reply.near), strict=True):
                    out[rows] = value
        held = []
        if self.session.validation:
            replies = self.session.validation.channels.request_all(NearStarts(self.knobs(params)))
            held = [near_arrays(block) for reply in replies for block in reply.blocks]
            # Workers hold their particles in order, batch after batch.
        normal, grad, cross, starts = (
            np.concatenate([part, *(h[i] for h in held)]) for i, part in enumerate(train)
        )
        step, slope = solve_starts(
            normal, grad, cross, starts, self.session.particle_starts, self.drive_tunes
        )
        return StartMap(starts + step, slope, params[: self.n_params].copy()), step

    def trial_loss(self, params: np.ndarray) -> float | None:
        """The loss alone at ``params`` (plain tracking), ``None`` when a particle is lost."""
        self.push_starts(params)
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
        if self.orbit is not None:
            loss += self.orbit.loss(per_batch)
        return loss + self.priors.loss(params[: self.n_params])

    def evaluate(self, params: np.ndarray, iteration: int) -> LMPoint:
        """Push the starts for ``params``, evaluate every batch and chain/prior the result."""
        knobs = self.knobs(params)
        self.push_starts(params)
        loss, grad, hessian, lost, per_batch = self._gather(knobs)
        hessian = np.array(hessian)
        start_map, step, pending = None, None, 0.0
        if self.follow and not lost:
            self._mapped_at = params.tobytes()
            start_map, step = self._solve_starts(params, per_batch)
            step = step[: self.n_train]
            start_grad, knob_start, blocks = self._start_blocks(per_batch)
            # |A step|^2_W: the chi-square by which the step moves the predicted readings.
            pending = 0.5 * float(np.einsum("pc,pcd,pd->", step, blocks, step))
            grad, hessian = chain_starts(
                grad,
                hessian,
                start_grad,
                knob_start,
                blocks,
                start_map.jacobian[: self.n_train],
                start_map.columns(self.n_knobs),
                step,
            )
        orbit = None
        if self.orbit is not None and not lost:
            orbit = self._orbit_terms(per_batch, start_map, step)
            loss -= float(orbit[1] @ orbit[1])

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
        if orbit is not None:
            rows, _, residual = orbit
            full_grad -= 2.0 * rows.T @ residual
            full_hess -= 2.0 * rows.T @ rows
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
        return LMPoint(loss, full_grad, full_hess, lost, extra=start_map, pending=pending)

    def _orbit_terms(
        self, per_batch: list, start_map: StartMap | None, step: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """:meth:`OrbitErrors.terms` over the knobs, then the fitted starts.

        Returns the rows, the residual and the residual after the starts' ``step``.
        """
        assert self.orbit is not None
        k = self.n_knobs
        n_starts = self.n_train if self.fit_starts or start_map is not None else 0
        slots = self._start_slots(per_batch, lambda reply: reply.orbit.starts.shape[2])
        if not n_starts:
            rows, residual = self.orbit.terms(per_batch, slots, k, self.n_train)
            return rows[:, :k], residual, residual
        rows, residual = self.orbit.terms(per_batch, slots, k, n_starts)
        shifted = residual
        if start_map is not None:
            jacobian = start_map.jacobian[: self.n_train]
            chained = rows[:, k:] @ jacobian.reshape(-1, jacobian.shape[-1])
            shifted = residual + rows[:, k:] @ step.ravel()
            rows = rows[:, :k]
            rows[:, start_map.columns(k)] += chained
        return rows, residual, shifted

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
        data_loss = (
            point.loss
            - self.priors.loss(params[: self.n_params])
            - self.closure_losses.get(params.tobytes(), 0.0)
        )
        return {
            "validation_loss": validation,
            "train_data_loss": data_loss / self.session.n_training_points,
        }

    def _evaluate_batches(self, knobs: dict[str, float], **flags: bool):
        """Each batch's worker replies and their reduction, evaluated with ``flags`` (see :class:`Evaluate`)."""
        channels = self.session.training.channels
        for batch in range(self.n_batches):
            message = Evaluate(knobs, batch, orbit=self.orbit is not None, **flags)
            replies = channels.request_all(message)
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
