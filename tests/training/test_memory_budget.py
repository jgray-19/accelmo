"""First-order tracking memory model against measured worker peaks, and the batch count it requires."""

from __future__ import annotations

import math

import pytest

from accelmo.tracking.memory import (
    BATCH_OVERHEAD_FRACTION,
    GIB,
    WORKER_BASE_BYTES,
    derivative_bytes,
    required_batches,
)

OBSERVED_BPMS = 524
# (backend, knobs, particles per worker, batches, measured peak RSS of one worker in GiB); 2 workers per
# chunk of turns (forward and backward), each holding every turn of the chunk
MEASURED = [
    ("mixed", 556, 498, 1, 6.16),
    ("mixed", 556, 499, 1, 6.25),
    ("mixed", 556, 998, 1, 11.74),
    ("madng", 1627, 248, 1, 11.62),
    ("mixed", 556, 998, 4, 3.59),
    ("mixed", 556, 998, 20, 1.60),
    ("mixed", 556, 498, 4, 2.19),
    ("mixed", 556, 498, 20, 1.07),
]


@pytest.mark.parametrize(("backend", "knobs", "particles", "batches", "measured"), MEASURED)
def test_worker_peak_matches_measurement(backend, knobs, particles, batches, measured):
    derivatives = derivative_bytes(particles * OBSERVED_BPMS, knobs, backend)
    estimate = WORKER_BASE_BYTES + derivatives * (1.0 / batches + BATCH_OVERHEAD_FRACTION)
    assert estimate / GIB == pytest.approx(measured, rel=0.07)


def test_absolute_6000_turns_fits_a_251_gib_host_with_enough_batches():
    """The run that filled optics1 (16 workers, 1 batch) fits once its batches are raised."""
    budget = 0.8 * 251 * GIB
    chunks = [(750, 2 * OBSERVED_BPMS)] * 7 + [(748, 2 * OBSERVED_BPMS)]

    def total(batches: int) -> float:
        largest = sum(math.ceil(turns / batches) * bpms for turns, bpms in chunks)
        points = sum(turns * bpms for turns, bpms in chunks)
        return (
            16 * WORKER_BASE_BYTES
            + derivative_bytes(largest, 1627, "madng")
            + BATCH_OVERHEAD_FRACTION * derivative_bytes(points, 1627, "madng")
        )

    batches = required_batches(1, chunks, 16, 1627, "madng", budget=budget)
    assert 1 < batches < 748
    assert total(batches) <= budget < total(batches - 1)


def test_requested_batches_kept_when_they_already_fit():
    chunks = [(998, 2 * OBSERVED_BPMS)]
    assert required_batches(5, chunks, 8, 556, "mixed", budget=100 * GIB) == 5


def test_an_uneven_split_is_sized_by_its_largest_batch():
    """9 turns in 5 to 8 batches still hold 2 turns at once: only 9 batches fit 1 turn's memory."""
    chunks = [(9, OBSERVED_BPMS)]
    room = derivative_bytes(OBSERVED_BPMS, 556, "mixed") * (1.5 + 9 * BATCH_OVERHEAD_FRACTION)
    budget = WORKER_BASE_BYTES + room
    assert required_batches(5, chunks, 1, 556, "mixed", budget=budget) == 9


def test_no_batch_count_fits_below_the_base_memory():
    chunks = [(125, OBSERVED_BPMS)] * 8
    with pytest.raises(MemoryError, match="Fit fewer turns, knobs or workers"):
        required_batches(1, chunks, 8, 556, "mixed", budget=8 * WORKER_BASE_BYTES)
