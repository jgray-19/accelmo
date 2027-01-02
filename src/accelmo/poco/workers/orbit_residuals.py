"""Closed-orbit observables and their weighted least-squares blocks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from accelmo.fitting.weights import variance_to_weight

#: Observables of a closed orbit: its phase-space coordinates.
ORBIT_COORDS = ("x", "px", "y", "py")


@dataclass
class Observable:
    """One measured orbit coordinate, aligned to the series' ``bpm_names``.

    A non-finite or non-positive variance drops that point from the fit.
    """

    name: str
    targets: np.ndarray
    variances: np.ndarray


def align_observables(
    observables,
    measured_index: dict[str, int],
    model_names: list[str],
    *,
    worker_id: int,
):
    """``(observables, targets, weights)`` aligned to the model BPM ordering."""
    missing = [name for name in model_names if name not in measured_index]
    if missing:
        raise RuntimeError(
            f"Worker {worker_id}: {len(missing)} observed BPMs have no measurement, "
            f"e.g. {missing[:5]}"
        )
    order = np.array([measured_index[name] for name in model_names])
    targets = [np.asarray(o.targets, dtype=float)[order] for o in observables]
    weights = [variance_to_weight(np.asarray(o.variances, dtype=float)[order]) for o in observables]
    return list(observables), targets, weights


def _masked_residual(values: np.ndarray, target: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """``values - target`` where the weight is positive, else 0 (unmeasured BPMs may be NaN)."""
    return np.where(weight > 0.0, values - target, 0.0)


def weighted_chi2(model: np.ndarray, targets, weights) -> float:
    """Chi² of the inverse-variance weighted residuals of every orbit observable block."""
    return float(
        sum(
            np.sum(weight * _masked_residual(values, target, weight) ** 2)
            for values, target, weight in zip(model, targets, weights, strict=True)
        )
    )


def weighted_least_squares(
    model: np.ndarray, jacobian: np.ndarray, targets, weights
) -> tuple[np.ndarray, float, np.ndarray]:
    """``(gradient, chi², JᵀWJ)`` of the inverse-variance weighted residuals of every block."""
    n_knobs = jacobian.shape[-1]
    grad = np.zeros(n_knobs)
    normal_matrix = np.zeros((n_knobs, n_knobs))
    loss = 0.0
    for values, jac, target, weight in zip(model, jacobian, targets, weights, strict=True):
        residual = _masked_residual(values, target, weight)
        grad += 2.0 * (weight * residual) @ jac
        weighted_jac = jac * np.sqrt(weight)[:, None]
        normal_matrix += weighted_jac.T @ weighted_jac  # numpy uses a symmetric rank-k update
        loss += float(np.sum(weight * residual**2))
    return grad, loss, normal_matrix
