"""Summing the workers' replies to one evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from accelmo.fitting.protocol import GradReply, LossReply, TrackingReply
from accelmo.fitting.shared_block import SharedMatrix, add_shared

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass
class Reduced:
    """The sum over the workers that returned a valid loss.

    ``normal`` is ``None`` when the workers send none (no curvature asked for).
    ``particle_lost`` is set when any worker lost its particles or closed orbit;
    those workers are left out of every sum and of ``n_valid``.
    """

    loss: float
    grad: np.ndarray
    normal: np.ndarray | None
    n_valid: int
    particle_lost: bool
    #: Sum of the tracking replies' BPM readout sums, else ``None``.
    readout_sums: np.ndarray | None = None


def total_loss(replies: Sequence[object]) -> float | None:
    """The summed loss of every worker; ``None`` if any lost its particles or closed orbit."""
    if not all(isinstance(reply, LossReply) for reply in replies) or not replies:
        raise RuntimeError(f"Unexpected worker replies: {replies!r}")
    loss = float(sum(reply.loss for reply in replies))
    return None if math.isnan(loss) else loss


def reduce_replies(replies: Sequence[object], n_knobs: int) -> Reduced:
    """Sum the :class:`~accelmo.fitting.protocol.GradReply` of every worker.

    A NaN loss marks a worker that lost its particles or closed orbit; an infinite
    one a worker error, which is raised.
    """
    if not replies:
        raise RuntimeError("No workers returned results")
    with_curvature = isinstance(replies[0], GradReply) and replies[0].normal is not None
    loss = 0.0
    grad = np.zeros(n_knobs, dtype=float)
    normal = np.zeros((n_knobs, n_knobs)) if with_curvature else None
    n_valid = 0
    particle_lost = False
    readout_sums = None
    shared = []
    for reply in replies:
        if not isinstance(reply, LossReply):
            raise RuntimeError(f"Unexpected worker reply: {reply!r}")
        if reply.loss == float("inf"):
            raise RuntimeError("Worker error detected during optimisation")
        if math.isnan(float(reply.loss)):
            particle_lost = True
            continue
        if not isinstance(reply, GradReply):
            raise RuntimeError(f"Worker reply without a gradient: {reply!r}")
        grad += np.asarray(reply.grad, dtype=float).ravel()
        if isinstance(reply.normal, SharedMatrix):
            shared.append(reply.normal)
        elif with_curvature:
            normal += np.asarray(reply.normal, dtype=float)
        if isinstance(reply, TrackingReply) and reply.readout_sums is not None:
            sums = reply.readout_sums
            readout_sums = sums.copy() if readout_sums is None else readout_sums + sums
        loss += float(reply.loss)
        n_valid += 1
    if shared:
        add_shared(shared, normal)
    return Reduced(loss, grad, normal, n_valid, particle_lost, readout_sums)
