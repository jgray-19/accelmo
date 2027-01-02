"""solve_starts against a dense least squares of the same constrained problem."""

from __future__ import annotations

import numpy as np

from accelmo.tracking.start_solve import solve_starts

TUNES = [(0.27, 0.322)]
TURNS, READINGS, N_PARAMS = 12, 20, 3
ATOL = 1e-9


def _design(rows: np.ndarray) -> np.ndarray:
    design = np.zeros((len(rows), 4, 6))
    for plane, (state, tune) in enumerate(zip((1, 3), TUNES[0], strict=True)):
        phase = 2 * np.pi * tune * rows
        design[:, state, 3 * plane : 3 * plane + 3] = np.column_stack(
            [np.ones(len(rows)), np.sin(phase), np.cos(phase)]
        )
    return design


def test_starts_and_their_derivative_are_the_constrained_least_squares() -> None:
    """Residuals linear in starts and parameters: one step reaches the dense solution.

    The last row is seen from one side only, so it is solved alone.
    """
    rng = np.random.default_rng(0)
    rows = np.arange(1, TURNS + 1)
    particles = [(0, int(n), side) for n in rows for side in (-1, 1)] + [(0, 99, -1)]
    count = len(particles)
    a = rng.standard_normal((count, READINGS, 4))
    j = rng.standard_normal((count, READINGS, N_PARAMS))
    measured = rng.standard_normal((count, READINGS))
    starts = rng.standard_normal((count, 4))
    weight = rng.uniform(0.5, 2.0, (count, READINGS))

    def blocks(residual: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        aw = a * weight[..., None]
        return (
            np.einsum("pmc,pmd->pcd", aw, a),
            np.einsum("pmc,pm->pc", aw, residual),
            np.einsum("pmc,pmk->pck", aw, j),
        )

    residual = np.einsum("pmc,pc->pm", a, starts) - measured
    step, slope = solve_starts(*blocks(residual), starts, particles, TUNES)

    # Dense: unknowns are every paired turn's state before, the six kick terms and the lone state.
    design = _design(rows)
    n_unknowns = 4 * TURNS + 6 + 4
    basis = np.zeros((count, 4, n_unknowns))
    for t in range(TURNS):
        basis[2 * t, :, 4 * t : 4 * t + 4] = np.eye(4)
        basis[2 * t + 1] = basis[2 * t]
        basis[2 * t + 1, :, 4 * TURNS : 4 * TURNS + 6] = design[t]
    basis[-1, :, -4:] = np.eye(4)
    root = np.sqrt(weight).ravel()
    matrix = np.einsum("pmc,pcu->pmu", a, basis).reshape(-1, n_unknowns) * root[:, None]

    def dense(target: np.ndarray) -> np.ndarray:
        solution = np.linalg.lstsq(matrix, target.ravel() * root, rcond=None)[0]
        return basis @ solution

    np.testing.assert_allclose(starts + step, dense(measured), rtol=0, atol=ATOL)
    for k in range(N_PARAMS):
        np.testing.assert_allclose(slope[..., k], dense(-j[..., k]), rtol=0, atol=ATOL)


def test_kicker_starts_solve_the_momenta_alone() -> None:
    """The position is the launch point: px, py and their derivative solve with it held fixed."""
    rng = np.random.default_rng(1)
    count = 3
    a = rng.standard_normal((count, READINGS, 4))
    j = rng.standard_normal((count, READINGS, N_PARAMS))
    measured = rng.standard_normal((count, READINGS))
    starts = rng.standard_normal((count, 4))
    residual = np.einsum("pmc,pc->pm", a, starts) - measured
    particles = [(file_idx, 0, 0) for file_idx in range(count)]

    step, slope = solve_starts(
        np.einsum("pmc,pmd->pcd", a, a),
        np.einsum("pmc,pm->pc", a, residual),
        np.einsum("pmc,pmk->pck", a, j),
        starts,
        particles,
        None,
    )

    assert not step[:, [0, 2]].any() and not slope[:, [0, 2]].any()
    for p in range(count):
        position = a[p][:, [0, 2]] @ starts[p, [0, 2]]
        momenta = a[p][:, [1, 3]]
        solved = np.linalg.lstsq(momenta, measured[p] - position, rcond=None)[0]
        np.testing.assert_allclose(starts[p, [1, 3]] + step[p, [1, 3]], solved, rtol=0, atol=ATOL)
        dense = np.linalg.lstsq(momenta, -j[p], rcond=None)[0]
        np.testing.assert_allclose(slope[p, [1, 3]], dense, rtol=0, atol=ATOL)
