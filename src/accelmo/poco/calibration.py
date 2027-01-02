"""BPM readout and corrector kick calibration in closed-orbit fits.

A measured orbit change is the model's change at the kick ``nominal + (1 + g_corrector) * delta`` (the corrector
calibration acts on the kick put into the lattice), read through each BPM's readout matrix ``M = diag(1 + gx, 1 + gy)
R(θ)`` (gains and, optionally, a roll; see :mod:`accelmo.fitting.bpm_readout`). The corrector kick is a parameter of the
MAD-NG damap, so ``d(orbit)/d(kick)`` is exact and the orbit's nonlinearity in the kick is kept; the readout columns
``∂M/∂b m`` are analytic.

The parameters of a fit are ``(q, g, b)``: magnet knobs (and ``pt``), corrector gains and BPM readout, BPM by BPM.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.linalg.blas import dsyrk  # ty: ignore[missing-module-member]

from accelmo.fitting.bpm_readout import PLANES, readout_matrices

if TYPE_CHECKING:
    from accelmo.fitting.bpm_readout import ReadoutLayout

#: Rows mirrored at a time, to keep the temporaries of :func:`mirror_upper` small.
MIRROR_ROWS = 512


#: Corrector gain names: ``corrgain.<CORRECTOR>`` (upper-case, as MAD-NG names them); BPM gains are
#: named by :mod:`accelmo.fitting.bpm_readout`.
def corrector_gain_name(corrector: str) -> str:
    """Fit-parameter name of the gain of ``corrector``."""
    return f"corrgain.{corrector}"


def corrector_gain_knob_name(corrector: str) -> str:
    """Model knob (constant part 0) added to a corrector's ``1 + g``, so its Jacobian column is d(orbit)/d(g)."""
    return f"dg.{corrector}"


@dataclass(frozen=True)
class CalibrationSpec:
    """Global calibration layout shared by every series: the BPM readout, corrector names and the kick globals' prefix."""

    readout: ReadoutLayout
    correctors: tuple[str, ...]
    #: A corrector's kick global is ``<kick_prefix><corrector>`` (case-insensitive), e.g. ``k_dhz2l4``.
    kick_prefix: str = "k_"

    def corrector_of(self, global_name: str) -> str | None:
        """The upper-case corrector a kick global belongs to, or ``None`` if *global_name* is not a kick."""
        if not global_name.startswith(self.kick_prefix):
            return None
        return global_name[len(self.kick_prefix) :].upper()

    @property
    def names(self) -> list[str]:
        """The names of the gains ``g`` and the readout parameters ``b``, in fit order."""
        return [corrector_gain_name(c) for c in self.correctors] + self.readout.names


def readout_at(
    spec: CalibrationSpec,
    knobs: dict[str, float],
    names: list[str],
    absolute_planes: tuple[str, ...],
):
    """``(M, ∂M/∂b, o, offset planes)`` at each of ``names`` and their places in the readout layout.

    An offset acts only on an absolute plane (it cancels in an orbit difference): the others get ``o = 0`` and plane -1.
    """
    layout = spec.readout
    bpm_index = layout.point_index(names)
    params = layout.params(knobs)
    m, dm, _ = readout_matrices(params[:, : layout.n_matrix])
    offset = layout.offsets(params)[bpm_index]
    offset_planes = []
    for plane in layout.offset_planes:
        if plane in absolute_planes:
            offset_planes.append(PLANES.index(plane))
        else:
            offset[:, PLANES.index(plane)] = 0.0
            offset_planes.append(-1)
    return (m[bpm_index], dm[bpm_index], offset, offset_planes), bpm_index


def observed_planes(observables, spec: CalibrationSpec) -> list[int]:
    """The plane index (0 = x, 1 = y) of each observable row of a calibrated series."""
    planes = [PLANES.index(observable.name) for observable in observables]
    if spec.readout.rolls and sorted(planes) != [0, 1]:
        raise ValueError("BPM rolls need both x and y observables in every series")
    return planes


def calibrated_chi2(model: np.ndarray, targets, weights, planes: list[int], readout) -> float:
    """``sum w (M model + o - target)^2`` of one measurement, from orbit values alone."""
    m_read, _, offset, _ = readout
    full = np.zeros((2, model.shape[1]))
    full[planes] = model
    reading = np.einsum("nab,bn->an", m_read, full) + offset.T
    loss = 0.0
    for o, plane in enumerate(planes):
        residual = reading[plane] - np.asarray(targets[o], dtype=float)
        w = np.asarray(weights[o], dtype=float)
        loss += float(np.sum(w * np.where(w > 0.0, residual, 0.0) ** 2))
    return loss


def add_calibrated(
    normal: np.ndarray,
    grad: np.ndarray,
    model: np.ndarray,
    jacobian: np.ndarray,
    d_gain: np.ndarray,
    targets,
    weights,
    planes: list[int],
    readout: tuple[np.ndarray, np.ndarray, np.ndarray, list[int]],
    bpm_index: np.ndarray,
    corrector_indices: list[int],
    n_gains: int,
) -> float:
    """Add one measurement to the ``(q, g, b)`` gradient ``2 Jᵀ W r`` and normal matrix ``Jᵀ W J``; returns its chi².

    Only the upper triangle of ``normal`` is filled: call :func:`mirror_upper` once every measurement is in.

    ``model`` is the orbit change with every corrector kick scaled by ``1 + g`` (reference subtracted), row ``o`` the plane
    ``planes[o]`` (0 = x, 1 = y), and ``jacobian`` its derivatives with respect to ``q``; ``d_gain[..., j]`` is its
    derivative with respect to the gain of corrector ``corrector_indices[j]``. ``readout`` is ``(M, ∂M/∂b, o,
    offset_planes)`` at each BPM, shapes ``(n, 2, 2)``, ``(n, k_m, 2, 2)`` and ``(n, 2)``, with the plane index of each
    fitted offset, -1 if it is inactive in this series (their columns follow the ``k_m`` matrix columns), and
    ``bpm_index`` each BPM's place in the ``b`` layout. Plane ``a`` reads ``Σ_c M_ac m_c + o_a`` against the target, so a
    roll mixes in the other plane's model; a plane that is not a row contributes nothing.
    """
    n_q = jacobian.shape[-1]
    g_rows = n_q + np.asarray(corrector_indices, dtype=int)
    m_read, dm_read, offset, offset_planes = readout
    k = dm_read.shape[1] + len(offset_planes)
    rows = dict(zip(planes, range(len(planes)), strict=True))
    m_full = np.zeros((2, model.shape[1]))
    for plane, o in rows.items():
        m_full[plane] = model[o]
    readout_cols = np.zeros((2, m_full.shape[1], k))  # ∂(M m + o)_a/∂b_j
    readout_cols[:, :, : dm_read.shape[1]] = np.einsum("njab,bn->anj", dm_read, m_full)
    for i, plane in enumerate(offset_planes):
        if plane >= 0:
            readout_cols[plane, :, dm_read.shape[1] + i] = 1.0
    cols = n_q + n_gains + bpm_index[:, None] * k + np.arange(k)
    bpm_rows, bpm_cols = cols[:, :, None], cols[:, None, :]
    loss = 0.0
    for a, o in rows.items():
        mixing = [(m_read[:, a, c], rows[c]) for c in rows if (m_read[:, a, c] != 0.0).any()]
        reading = sum(factor * model[row] for factor, row in mixing) + offset[:, a]
        jac = sum(factor[:, None] * jacobian[row] for factor, row in mixing)
        d_g = sum(factor[:, None] * d_gain[row] for factor, row in mixing)
        w = np.asarray(weights[o], dtype=float)
        r = np.where(w > 0.0, reading - np.asarray(targets[o], dtype=float), 0.0)
        wr = w * r
        d_b = readout_cols[a]

        loss += float(np.sum(w * r * r))
        grad[:n_q] += 2.0 * wr @ jac
        root = np.sqrt(w)[:, None] * jac  # its Gram matrix is Jᵀ w J
        # One triangle only (half the flops of a product).
        normal[:n_q, :n_q] += dsyrk(1.0, root.T, trans=0, lower=1).T
        del root
        grad[g_rows] += 2.0 * wr @ d_g
        normal[np.ix_(g_rows, g_rows)] += (d_g.T * w) @ d_g
        normal[:n_q, g_rows] += (jac.T * w) @ d_g
        grad[cols] += 2.0 * wr[:, None] * d_b
        normal[bpm_rows, bpm_cols] += w[:, None, None] * d_b[:, :, None] * d_b[:, None, :]
        for j in range(k):
            normal[:n_q, cols[:, j]] += jac.T * (w * d_b[:, j])
            normal[np.ix_(g_rows, cols[:, j])] += (d_g * (w * d_b[:, j])[:, None]).T
    return loss


def mirror_upper(matrix: np.ndarray) -> None:
    """Copy the upper triangle of a square ``matrix`` onto its lower one, in place."""
    for start in range(0, len(matrix), MIRROR_ROWS):
        stop = start + MIRROR_ROWS
        diagonal = matrix[start:stop, start:stop]
        diagonal[:] = np.triu(diagonal) + np.triu(diagonal, 1).T
        matrix[stop:, start:stop] = matrix[start:stop, stop:].T
