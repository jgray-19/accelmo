"""Particle starts from the BPMs next to them, and how those starts follow the fitted parameters.

The particles starting just before and just after the AC dipole on one turn share x and y, and
their px, py differ by the kick ``c + a sin(2 pi Q n) + b cos(2 pi Q n)`` of their file. Each step
is the Gauss-Newton solve of the near readings under this; see docs/start_chain_rule.md.
A kicker start has its x, y at the launch point, so only its px, py are solved.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

#: Fewer turns seen from both sides leave the kick undetermined: the sides are solved alone.
MIN_PAIRS = 3
#: Kick terms per momentum plane (constant, sine, cosine) and the state index of each plane.
KICK_TERMS = 3
MOMENTA = (1, 3)


def solve_starts(
    normal: np.ndarray,
    grad: np.ndarray,
    cross: np.ndarray,
    starts: np.ndarray,
    particles: Sequence[tuple[int, int, int]],
    drive_tunes: Sequence[tuple[float, float]] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """The step of the ``starts`` ``(P, 4)`` and their derivative ``(P, 4, K)``.

    With ``A = dr/dc0`` and ``J = dr/dp`` of each particle's near readings, ``normal`` is
    ``A^T W A`` ``(P, 4, 4)``, ``grad`` ``A^T W r`` ``(P, 4)`` and ``cross`` ``A^T W J``
    ``(P, 4, K)``. ``particles`` is (file, start row, side), side -1 before the AC dipole, 1 after, 0 at a kicker.
    """
    # Right-hand sides: the step first, then one column per parameter.
    rhs = -np.concatenate([grad[..., None], cross], axis=2)
    out = np.zeros_like(rhs)
    files: dict[int, dict[int, dict[int, int]]] = defaultdict(lambda: defaultdict(dict))
    kicked = []
    for index, (file_idx, row, side) in enumerate(particles):
        if side == 0:
            kicked.append(index)
            continue
        if side in files[file_idx][row]:
            raise ValueError(f"Two particles start at row {row} of file {file_idx}, side {side}")
        files[file_idx][row][side] = index

    alone = []
    for file_idx, rows in files.items():
        pairs = {row: sides for row, sides in rows.items() if len(sides) == 2}
        if len(pairs) < MIN_PAIRS:
            alone += [i for sides in rows.values() for i in sides.values()]
            continue
        alone += [i for sides in rows.values() if len(sides) == 1 for i in sides.values()]
        before = np.array([sides[-1] for sides in pairs.values()])
        after = np.array([sides[1] for sides in pairs.values()])
        out[before], out[after] = _solve_pairs(
            normal[before],
            normal[after],
            rhs[before],
            rhs[after],
            starts[after] - starts[before],
            _kick_design(np.array(list(pairs)), drive_tunes[file_idx]),
        )
    if alone:
        out[alone] = np.linalg.solve(normal[alone], rhs[alone])
    if kicked:
        momenta = np.ix_(kicked, MOMENTA)
        out[momenta] = np.linalg.solve(normal[np.ix_(kicked, MOMENTA, MOMENTA)], rhs[momenta])
    return out[..., 0], out[..., 1:]


def _kick_design(rows: np.ndarray, tunes: tuple[float, float]) -> np.ndarray:
    """``(turns, 4, 6)``: the state after minus before, per kick coefficient."""
    design = np.zeros((len(rows), 4, KICK_TERMS * len(MOMENTA)))
    for plane, (state, tune) in enumerate(zip(MOMENTA, tunes, strict=True)):
        phase = 2.0 * np.pi * tune * rows
        design[:, state, KICK_TERMS * plane : KICK_TERMS * (plane + 1)] = np.column_stack(
            [np.ones(len(rows)), np.sin(phase), np.cos(phase)]
        )
    return design


def _solve_pairs(
    h_before: np.ndarray,
    h_after: np.ndarray,
    rhs_before: np.ndarray,
    rhs_after: np.ndarray,
    offset: np.ndarray,
    design: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Steps of both sides: ``after + step_after = before + step_before + design @ theta``.

    Unknowns are the step before of every turn and the file's ``theta``, eliminated turn by turn.
    ``offset`` is the current after minus before, which enters the step column only.
    """
    rhs_after = rhs_after.copy()
    rhs_after[..., 0] += np.einsum("tij,tj->ti", h_after, offset)
    state_rhs = rhs_before + rhs_after
    theta_rhs = np.einsum("tik,tij->kj", design, rhs_after)
    inverse = np.linalg.inv(h_before + h_after)
    coupling = h_after @ design  # (turns, 4, 6)
    reduced = inverse @ coupling
    schur = np.einsum("tik,tij->kj", design, coupling) - np.einsum("tik,til->kl", coupling, reduced)
    theta = np.linalg.solve(schur, theta_rhs - np.einsum("tik,tij->kj", reduced, state_rhs))
    before = inverse @ (state_rhs - coupling @ theta)
    after = before + design @ theta
    after[..., 0] -= offset
    return before, after
