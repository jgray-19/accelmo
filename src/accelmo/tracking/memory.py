"""Memory of a first-order tracking fit, and the batch count the host's free memory requires."""

from __future__ import annotations

import logging
import math

import psutil

LOGGER = logging.getLogger(__name__)

GIB = 2**30
# Peak RSS of one worker (Python process plus its MAD-NG child) = WORKER_BASE_BYTES + the derivative
# memory of its particles. Measured on the LHC inj_rdt ACD fit (524 observed BPMs) with
# lhc_measurements/scratch_tmp/calibrate_worker_memory.py on 2026-12-19: the mixed backend at 556 knobs
# (498, 499 and 998 particles per worker: 6.16, 6.25, 11.74 GiB) and the madng backend at 1627 knobs
# (248 particles per worker: 11.62 GiB; one point, the mixed base assumed).
WORKER_BASE_BYTES = 0.65 * GIB
# Bytes of one worker per particle, observed BPM and knob.
BYTES_PER_PARTICLE_POINT_KNOB = {"mixed": 41.0, "madng": 56.0}
# Share of a worker's derivative memory that stays however many batches it is split into
# (measured at 4 and 20 batches: peak per worker 6.16, 2.19, 1.07 GiB at 498 particles and
# 11.74, 3.59, 1.60 GiB at 998 particles per worker, 556 knobs, mixed backend).
BATCH_OVERHEAD_FRACTION = 0.03
# Fraction of the host's total memory that used memory may reach while the fit runs.
MEMORY_FRACTION = 0.8


def memory_budget() -> float:
    """Bytes the fit may still add before the host's used memory reaches ``MEMORY_FRACTION`` of its total."""
    memory = psutil.virtual_memory()
    return max(0.0, memory.available - (1.0 - MEMORY_FRACTION) * memory.total)


def derivative_bytes(particle_points: int, n_knobs: int, backend: str) -> float:
    """Derivative memory of all workers in one pass over every particle.

    ``particle_points`` is the sum over the workers of particles times observed BPMs.
    """
    return BYTES_PER_PARTICLE_POINT_KNOB[backend] * particle_points * n_knobs


def required_batches(
    requested: int,
    chunks: list[tuple[int, int]],
    workers: int,
    n_knobs: int,
    backend: str,
    budget: float | None = None,
) -> int:
    """The fewest batches, at least ``requested``, for which ``workers`` workers fit in ``budget``.

    ``chunks`` is ``(turns, observed BPMs over its workers)`` of every chunk of turns. A worker
    holds the derivatives of its largest batch, so their memory falls with the batches while the
    base memory of a worker stays: batches, not workers, are what free memory.
    """
    if backend not in BYTES_PER_PARTICLE_POINT_KNOB:
        LOGGER.warning("No memory calibration for the %r backend: batches not raised", backend)
        return requested
    budget = memory_budget() if budget is None else budget

    def held(batches: int) -> float:
        points = sum(math.ceil(turns / batches) * bpms for turns, bpms in chunks)
        return derivative_bytes(points, n_knobs, backend)

    derivatives = held(1)
    fixed = workers * WORKER_BASE_BYTES + derivatives * BATCH_OVERHEAD_FRACTION
    max_batches = min(turns for turns, _ in chunks)
    needed = next((n for n in range(requested, max_batches + 1) if fixed + held(n) <= budget), None)
    if needed is None:
        raise MemoryError(
            f"The fit needs more than {max_batches} batches to fit in memory: {workers} workers, "
            f"{n_knobs} knobs, {sum(t * b for t, b in chunks)} particle-BPMs, {backend} backend need "
            f"{fixed / GIB:.1f} GiB however many batches, and {held(max_batches) / GIB:.1f} GiB more "
            f"per pass, but only {budget / GIB:.1f} GiB may be added before used memory reaches "
            f"{MEMORY_FRACTION:.0%} of the total. Fit fewer turns, knobs or workers."
        )
    if needed > requested:
        LOGGER.warning(
            "Memory needs %d batches, not the %d requested (%.1f GiB of derivatives, %.1f GiB budget)",
            needed,
            requested,
            derivatives / GIB,
            budget / GIB,
        )
    return needed
