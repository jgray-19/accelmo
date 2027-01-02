"""Levenberg-Marquardt optimiser for Gauss-Newton systems."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import lsq_linear
from threadpoolctl import threadpool_limits

from accelmo.optimisers.base import BestTracker

logger = logging.getLogger(__name__)

# More threads make the dense solve spike next to live worker processes
SOLVE_BLAS_THREADS = 8
BVLS_ITERATIONS_PER_PARAMETER = 10


@dataclass(frozen=True)
class LevenbergMarquardtConfig:
    """Configuration for a Levenberg-Marquardt Gauss-Newton solve."""

    max_iterations: int = 50
    loss_relative_tolerance: float = 1e-12
    initial_lambda: float = 0.0
    lambda_floor: float = 1e-10
    lambda_decrease: float = 0.5
    lambda_increase: float = 10.0
    lambda_max: float = 1e10
    #: Floor of the loss scale in the relative test; 0 makes it purely relative (tiny losses).
    loss_relative_floor: float = 1.0
    #: Consecutive steps, accepted or not, that must each change the loss by less than the tolerance.
    loss_stall_patience: int = 1

    def __post_init__(self) -> None:
        if self.max_iterations < 1:
            raise ValueError("LevenbergMarquardtConfig.max_iterations must be >= 1")
        if self.loss_relative_tolerance < 0.0:
            raise ValueError("LevenbergMarquardtConfig.loss_relative_tolerance must be >= 0")
        if self.loss_relative_floor < 0.0:
            raise ValueError("LevenbergMarquardtConfig.loss_relative_floor must be >= 0")
        if self.loss_stall_patience < 1:
            raise ValueError("LevenbergMarquardtConfig.loss_stall_patience must be >= 1")
        if self.initial_lambda < 0.0 or self.lambda_floor < 0.0:
            raise ValueError("LevenbergMarquardtConfig damping values must be >= 0")
        if self.lambda_decrease <= 0.0 or self.lambda_increase <= 1.0:
            raise ValueError("LevenbergMarquardtConfig lambda multipliers are invalid")
        if self.lambda_max <= self.lambda_floor:
            raise ValueError("LevenbergMarquardtConfig.lambda_max must exceed lambda_floor")


@dataclass(frozen=True)
class LevenbergMarquardtUpdate:
    """Result of one LM accept/reject decision."""

    next_params: np.ndarray
    accepted: bool
    converged: bool
    loss: float
    grad_norm: float
    damping: float
    reason: str


class LevenbergMarquardtOptimiser:
    """Stateful Levenberg-Marquardt optimiser for dense Gauss-Newton systems."""

    def __init__(
        self,
        config: LevenbergMarquardtConfig | None = None,
        initial_params: np.ndarray | None = None,
        bounds: tuple[np.ndarray, np.ndarray] | None = None,
    ):
        """``bounds`` are the lowest and highest allowed parameters; the step then needs a positive definite Hessian."""
        self.config = config or LevenbergMarquardtConfig()
        self.bounds = bounds
        self.damping = self.config.initial_lambda
        #: Lowest loss so far and its parameters (the starting point until one is accepted).
        self.best: BestTracker[np.ndarray] = BestTracker(
            value=(
                np.array(initial_params, dtype=float).copy()
                if initial_params is not None
                else np.array([], dtype=float)
            )
        )
        self.best_hessian: np.ndarray | None = None
        # Gradient at the best point, kept so a rejected step can be retried from
        # there with the increased damping instead of re-evaluating it unchanged.
        self.best_grad: np.ndarray | None = None
        self.best_pending = 0.0
        self.best_damping = self.damping
        #: The next point is the best one again, taken whatever its loss.
        self.refreshing = False
        self.prev_loss: float | None = None
        self.stall_count = 0
        self.t = 0

    def update(
        self,
        params: np.ndarray,
        loss: float,
        grad: np.ndarray,
        hessian: np.ndarray,
        failed: bool = False,
        pending: float = 0.0,
    ) -> LevenbergMarquardtUpdate:
        """Accept or reject the current point and return the next parameters.

        ``pending`` above the loss tolerance at the best point rules out convergence (see
        :class:`~accelmo.fitting.lm_loop.LMPoint`): instead of stopping, the best point is
        asked for again.
        """
        self.t += 1
        params = np.asarray(params, dtype=float)
        grad = np.asarray(grad, dtype=float)
        hessian = np.asarray(hessian, dtype=float)

        if self.best.value.size == 0:
            self.best.value = params.copy()

        if failed or not np.isfinite(loss):
            self._increase_damping()
            return self._retry_from_best(loss, float("nan"), "failed")

        grad_norm = float(np.linalg.norm(grad))
        stalled = self.prev_loss is not None and abs(self.prev_loss - loss) <= (
            self.config.loss_relative_tolerance
            * max(self.config.loss_relative_floor, abs(self.prev_loss))
        )
        self.stall_count = self.stall_count + 1 if stalled else 0
        loss_converged = self.stall_count >= self.config.loss_stall_patience
        refreshed, self.refreshing = self.refreshing, False
        if loss >= self.best.loss and not refreshed:
            self._increase_damping()
            return self._retry_from_best(loss, grad_norm, "rejected", stalled=loss_converged)

        self.best.record(loss, params.copy())
        self.best_hessian = hessian.copy()
        self.best_grad = grad.copy()
        self.best_pending = pending
        self._decrease_damping()
        self.best_damping = self.damping
        self.prev_loss = float(loss)

        if loss_converged and self._settled():
            return LevenbergMarquardtUpdate(
                next_params=params.copy(),
                accepted=True,
                converged=True,
                loss=float(loss),
                grad_norm=grad_norm,
                damping=self.damping,
                reason="loss_converged",
            )

        return LevenbergMarquardtUpdate(
            next_params=self.next_point(params, hessian, grad),
            accepted=True,
            converged=False,
            loss=float(loss),
            grad_norm=grad_norm,
            damping=self.damping,
            reason="accepted",
        )

    def rebase(self, loss: float) -> None:
        """Compare later points with ``loss``, the best point's loss once it is applied."""
        self.best.loss = float(loss)
        self.prev_loss = float(loss)

    def _retry_from_best(
        self, loss: float, grad_norm: float, reason: str, stalled: bool = False
    ) -> LevenbergMarquardtUpdate:
        """Re-solve a shorter step from the best point with the raised damping.

        Returning ``best_params`` unchanged would be a dead end: the caller would
        re-evaluate a point already stored as best, get exactly ``best_loss``
        back, be rejected again, and repeat until ``max_iterations`` - with the
        damping raised on every pass but never reaching :meth:`solve_step`,
        because only the accepted branch computes a step. Retrying from the best
        point is the whole mechanism by which LM recovers from an overshoot: a
        larger lambda both shortens the step and rotates it toward ``-grad``.
        """
        if self.best_grad is None or self.best_hessian is None:
            # No step has been accepted, so there is no curvature to retry from.
            # Report convergence so the caller stops rather than re-evaluating a
            # point that cannot be evaluated.
            return LevenbergMarquardtUpdate(
                next_params=self.best.value.copy(),
                accepted=False,
                converged=True,
                loss=float(loss),
                grad_norm=grad_norm,
                damping=self.damping,
                reason="no_progress",
            )
        exhausted = self.damping > self.config.lambda_max
        if (exhausted or stalled) and not self._settled():
            self.refreshing = True
            self.damping = self.best_damping
            return LevenbergMarquardtUpdate(
                next_params=self.best.value.copy(),
                accepted=False,
                converged=False,
                loss=float(loss),
                grad_norm=grad_norm,
                damping=self.damping,
                reason="refresh",
            )
        if exhausted:
            # The step has been shortened to nothing without finding an
            # improvement; the best point is as good as this solve gets.
            return LevenbergMarquardtUpdate(
                next_params=self.best.value.copy(),
                accepted=False,
                converged=True,
                loss=float(loss),
                grad_norm=grad_norm,
                damping=self.damping,
                reason="loss_converged" if stalled else "damping_exhausted",
            )
        return LevenbergMarquardtUpdate(
            next_params=self.next_point(self.best.value, self.best_hessian, self.best_grad),
            accepted=False,
            converged=stalled,
            loss=float(loss),
            grad_norm=grad_norm,
            damping=self.damping,
            reason="loss_converged" if stalled else reason,
        )

    def _settled(self) -> bool:
        """Whether the best point's pending change is within the loss tolerance."""
        scale = max(self.config.loss_relative_floor, abs(self.best.loss))
        return self.best_pending <= self.config.loss_relative_tolerance * scale

    def next_point(self, params: np.ndarray, hessian: np.ndarray, grad: np.ndarray) -> np.ndarray:
        """``params`` moved by the LM step, inside :attr:`bounds`."""
        if self.bounds is None:
            return params + self.solve_step(hessian, grad)
        low, high = self.bounds
        # The minimum of the damped quadratic in the box, as a scaled least-squares problem.
        damped = self._damped(hessian)
        scale = 1.0 / np.sqrt(np.diag(damped))
        with threadpool_limits(limits=SOLVE_BLAS_THREADS, user_api="blas"):
            upper = np.linalg.cholesky(damped * np.outer(scale, scale)).T
            step = lsq_linear(
                upper,
                np.linalg.solve(upper.T, -scale * grad),
                bounds=((low - params) / scale, (high - params) / scale),
                method="bvls",
                max_iter=BVLS_ITERATIONS_PER_PARAMETER * len(params),
            )
        # Rounding may leave a parameter just off the limit it stopped at.
        point = np.clip(params + scale * step.x, low, high)
        return np.select([step.active_mask < 0, step.active_mask > 0], [low, high], point)

    def solve_step(self, hessian: np.ndarray, grad: np.ndarray) -> np.ndarray:
        """Solve ``(H + lambda diag(H)) step = -grad``: by Cholesky, by LU if not positive definite."""
        damped = self._damped(hessian)
        with threadpool_limits(limits=SOLVE_BLAS_THREADS, user_api="blas"):
            # The transpose of a symmetric C-ordered copy is Fortran-ordered: factored in place.
            try:
                return cho_solve(cho_factor(damped.T, overwrite_a=True), -grad)
            except np.linalg.LinAlgError:
                logger.warning("LM matrix is not positive definite; solving it with LU")
            damped = self._damped(hessian)  # the failed factorisation overwrote it
            try:
                return np.linalg.solve(damped, -grad)
            except np.linalg.LinAlgError:
                return np.linalg.lstsq(damped, -grad, rcond=None)[0]

    def _damped(self, hessian: np.ndarray) -> np.ndarray:
        """``H + lambda diag(H)``, as a new array."""
        damped = np.array(hessian, dtype=float)
        if self.damping > 0.0:
            diag = np.abs(np.diag(damped))
            floor = 1e-12 * max(1.0, float(np.max(diag)))
            damped[np.diag_indices_from(damped)] += self.damping * np.maximum(diag, floor)
        return damped

    def state_dict(self) -> dict[str, Any]:
        """Return optimiser internal state as a serialisable dictionary."""
        return {
            "type": "levenberg_marquardt",
            "damping": float(self.damping),
            "best_loss": float(self.best.loss),
            "best_params": self.best.value.tolist(),
            "best_hessian": None if self.best_hessian is None else self.best_hessian.tolist(),
            "best_grad": None if self.best_grad is None else self.best_grad.tolist(),
            "best_pending": float(self.best_pending),
            "best_damping": float(self.best_damping),
            "refreshing": self.refreshing,
            "prev_loss": self.prev_loss,
            "stall_count": int(self.stall_count),
            "t": int(self.t),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore optimiser internal state from a dictionary."""
        if state.get("type") != "levenberg_marquardt":
            raise ValueError("State type does not match levenberg_marquardt")
        self.damping = float(state["damping"])
        self.best = BestTracker(
            value=np.array(state["best_params"], dtype=float), loss=float(state["best_loss"])
        )
        best_hessian = state.get("best_hessian")
        self.best_hessian = None if best_hessian is None else np.array(best_hessian, dtype=float)
        best_grad = state.get("best_grad")
        self.best_grad = None if best_grad is None else np.array(best_grad, dtype=float)
        self.best_pending = float(state["best_pending"])
        self.best_damping = float(state["best_damping"])
        self.refreshing = bool(state["refreshing"])
        self.prev_loss = state.get("prev_loss")
        self.stall_count = int(state["stall_count"])
        self.t = int(state["t"])

    def _increase_damping(self) -> None:
        self.damping = max(
            self.damping * self.config.lambda_increase,
            self.config.lambda_floor,
        )

    def _decrease_damping(self) -> None:
        if self.damping > self.config.lambda_floor:
            self.damping *= self.config.lambda_decrease
        else:
            self.damping = 0.0
