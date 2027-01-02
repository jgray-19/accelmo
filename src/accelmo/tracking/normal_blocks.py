"""Gauss-Newton blocks of one observable's weighted residuals.

``jacobian`` is ``(particles, knobs, points)``, ``start_jacobian`` ``(particles, 4, points)``
and ``weight`` ``(particles, points)``.
"""

from __future__ import annotations

import numpy as np


def knob_block(jacobian: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """``JᵀWJ`` in the knobs, ``(knobs, knobs)``."""
    return sum((j * w) @ j.T for j, w in zip(jacobian, weight))  # BLAS; einsum ran as loops


def start_blocks(
    jacobian: np.ndarray, start_jacobian: np.ndarray, weight: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Per particle the start-knob ``(particles, 4, knobs)`` and start-start ``(particles, 4, 4)``."""
    weighted = start_jacobian * weight[:, None, :]
    return (
        np.einsum("pcm,pkm->pck", weighted, jacobian),
        np.einsum("pcm,pdm->pcd", weighted, start_jacobian),
    )
