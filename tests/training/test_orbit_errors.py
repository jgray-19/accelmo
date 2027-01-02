"""One unknown orbit offset per file, BPM and plane, integrated out of the tracking chi-square."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from accelmo.tracking.orbit_errors import OrbitErrors, orbit_sums

BPMS = ["B1", "B2", "B3"]
TURNS, PARTICLES, KNOBS = 4, 3, 5
#: Files of the workers: file 0 is split between two of them, one of which sees two BPMs.
WORKERS = [(0, BPMS), (0, ["B3", "B1"]), (1, BPMS)]
N_START = 4 * PARTICLES * len(WORKERS)


def _errors(rng: np.random.Generator) -> list[pd.DataFrame]:
    """Another size for every BPM, plane and file."""
    return [
        pd.DataFrame(rng.uniform(0.5, 3.0, (3, 2)), index=BPMS, columns=["x", "y"])
        for _ in range(2)
    ]


def _worker(rng: np.random.Generator, bpms: list[str]) -> tuple[dict, dict, dict]:
    points = TURNS * len(bpms)
    results = {}
    for o in "xy":
        results[f"d{o}_dk"] = rng.normal(size=(PARTICLES, KNOBS, points))
        results[f"d{o}_dc0"] = rng.normal(size=(PARTICLES, 4, points))
    weights = {o: rng.uniform(0.5, 2.0, (PARTICLES, points)) for o in "xy"}
    weights["x"][0, 1] = 0.0  # a missing reading
    residuals = {o: rng.normal(size=(PARTICLES, points)) for o in "xy"}
    return results, weights, residuals


def test_the_chi_square_is_that_of_the_full_reading_covariance() -> None:
    """Loss, gradient and Gauss-Newton Hessian equal those of a dense covariance matrix that has
    the offsets' variance between every two readings of one file, BPM and plane."""
    rng = np.random.default_rng(3)
    errors = _errors(rng)
    data = [_worker(rng, bpms) for _, bpms in WORKERS]
    residual, jacobian, variance, offset, labels = [], [], [], [], []
    for number, ((file, bpms), (results, weights, residuals)) in enumerate(
        zip(WORKERS, data, strict=True)
    ):
        for o in "xy":
            for p, n in np.ndindex(PARTICLES, TURNS * len(bpms)):
                if not weights[o][p, n]:
                    continue
                row = np.zeros(KNOBS + N_START)
                row[:KNOBS] = results[f"d{o}_dk"][p, :, n]
                at = KNOBS + 4 * (PARTICLES * number + p)
                row[at : at + 4] = results[f"d{o}_dc0"][p, :, n]
                bpm = bpms[n % len(bpms)]
                residual.append(residuals[o][p, n])
                jacobian.append(row)
                variance.append(1 / weights[o][p, n])
                offset.append(errors[file].loc[bpm, o] ** 2)
                labels.append((file, bpm, o))
    r, jac = np.array(residual), np.array(jacobian)
    same = np.array([[a == b for b in labels] for a in labels])
    plain = np.diag(1 / np.array(variance))
    full = np.linalg.inv(np.diag(variance) + same * np.array(offset))

    replies = [
        SimpleNamespace(orbit=orbit_sums(*values, len(bpms), derivatives=True))
        for (_, bpms), values in zip(WORKERS, data, strict=True)
    ]
    orbit = OrbitErrors(errors, [f for f, _ in WORKERS], [b for _, b in WORKERS])
    slots = [[slice(PARTICLES * i, PARTICLES * (i + 1)) for i in range(len(WORKERS))]]
    rows, scaled = orbit.terms([replies], slots, KNOBS, PARTICLES * len(WORKERS))

    np.testing.assert_allclose(orbit.loss([replies]), r @ (full - plain) @ r, rtol=1e-12)
    np.testing.assert_allclose(-scaled @ scaled, r @ (full - plain) @ r, rtol=1e-12)
    np.testing.assert_allclose(-rows.T @ scaled, jac.T @ (full - plain) @ r, atol=1e-11)
    np.testing.assert_allclose(-rows.T @ rows, jac.T @ (full - plain) @ jac, atol=1e-11)


def test_the_offsets_of_two_batches_are_the_same() -> None:
    """Splitting a worker's particles into batches changes nothing: the sums are per file."""
    rng = np.random.default_rng(4)
    errors = _errors(rng)
    results, weights, residuals = _worker(rng, BPMS)
    orbit = OrbitErrors(errors, [1], [BPMS])

    def reply(particles: slice) -> SimpleNamespace:
        parts = ({k: v[particles] for k, v in d.items()} for d in (results, weights, residuals))
        return SimpleNamespace(orbit=orbit_sums(*parts, len(BPMS), derivatives=False))

    whole = orbit.loss([[reply(slice(None))]])
    assert whole < 0
    assert orbit.loss([[reply(slice(0, 1))], [reply(slice(1, None))]]) == pytest.approx(
        whole, rel=1e-13
    )


def test_a_bpm_without_an_error_is_refused() -> None:
    errors = _errors(np.random.default_rng(5))
    with pytest.raises(ValueError, match="No orbit error for"):
        OrbitErrors([errors[0].drop("B2"), errors[1]], [0, 1], [BPMS, BPMS])
