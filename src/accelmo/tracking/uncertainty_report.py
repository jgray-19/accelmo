"""Run a fit's uncertainty stage, report it and turn its matrices into the knob covariance."""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

import numpy as np

from accelmo.fitting.results import UncertaintyInfo
from accelmo.fitting.uncertainty import sandwich_covariance

if TYPE_CHECKING:
    from accelmo.dashboard import FitDashboard
    from accelmo.runlog import RunLog
    from accelmo.tracking.session import TrackingSession
    from accelmo.tracking.uncertainty import UncertaintyCollection

LOGGER = logging.getLogger(__name__)


def _skipped_note(collection: UncertaintyCollection) -> str:
    return "; ".join(f"{k} skipped: {v}" for k, v in collection.skipped.items())


def uncertainty_info(collection: UncertaintyCollection | None) -> UncertaintyInfo | None:
    """The fit result's account of the uncertainty stage; ``None`` if nothing ran."""
    if collection is None or not collection.matrices:
        return None
    return UncertaintyInfo(
        hessian=next(iter(collection.matrices)),
        seconds=collection.seconds,
        note=_skipped_note(collection),
    )


def knob_covariance(hessian: np.ndarray, n_params: int) -> np.ndarray:
    """Posterior covariance of the first ``n_params`` parameters from the LM chi-square ``hessian``, priors included."""
    return np.linalg.inv(0.5 * hessian)[:n_params, :n_params]


def parameter_covariance(
    collection: UncertaintyCollection | None,
    prior_precision: np.ndarray,
    chained_hessian: np.ndarray | None = None,
    jacobian: np.ndarray | None = None,
) -> np.ndarray | None:
    """``Cov = A⁻¹ B A⁻¹`` of the fitted parameters, ``None`` when nothing was computed.

    ``A`` is the normal matrix and ``B`` the measurement noise propagated through every
    observation and start coordinate. A prior is one more measurement, so
    ``prior_precision`` enters both. With starts that follow the gains ``A`` holds the
    starts fixed and misses the directions they cancel, so the LM's ``chained_hessian``
    (chi², priors included) replaces it. ``jacobian`` (knobs, parameters) takes the workers'
    knob matrices to the parameters; the prior and chained matrices are already on them.
    """
    if collection is None or not collection.matrices:
        return None
    normal, noise = collection.primary
    if jacobian is not None:
        normal, noise = jacobian.T @ normal @ jacobian, jacobian.T @ noise @ jacobian
    if chained_hessian is not None:
        return sandwich_covariance(0.5 * chained_hessian, noise + prior_precision)
    return sandwich_covariance(normal + prior_precision, noise + prior_precision)


def collect_uncertainty(
    session: TrackingSession,
    knobs: dict[str, float],
    hessians: tuple[str, ...],
    run_log: RunLog | None,
    dashboard: FitDashboard,
) -> UncertaintyCollection | None:
    """Stop ``session`` and collect its uncertainty; ``None`` if that fails, so the fit survives.

    The fitted ``knobs`` are recorded in the run log before the stage starts, then its progress.
    """
    requested = hessians[0] if hessians else None
    if run_log is not None:
        run_log.record_uncertainty(state="running", hessian=requested, knobs=knobs)

    def on_progress(done: int, total: int, elapsed: float, eta: float | None) -> None:
        dashboard.uncertainty_progress(done, total, eta)
        if run_log is not None:
            run_log.record_uncertainty(
                state="running",
                hessian="true",
                knobs=knobs,
                done=done,
                total=total,
                elapsed=elapsed,
                eta=eta,
            )

    start = time.monotonic()
    try:
        collection = session.stop_and_collect_uncertainty(len(knobs), hessians, on_progress)
    except Exception as exc:
        seconds = time.monotonic() - start
        LOGGER.exception("Uncertainty stage failed after %.1f s; the fit result is kept", seconds)
        if run_log is not None:
            run_log.record_uncertainty(
                state="failed",
                knobs=knobs,
                seconds=seconds,
                error=f"{type(exc).__name__}: {exc}"[:500],
            )
        return None
    if run_log is not None and hessians:
        run_log.record_uncertainty(
            state="done",
            knobs=knobs,
            hessian=next(iter(collection.matrices)),
            seconds=collection.seconds,
            note=_skipped_note(collection),
        )
    return collection
