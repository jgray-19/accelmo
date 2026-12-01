"""Measure map for BPM readout and corrector kick calibration in closed-orbit fits.

A measured orbit change is the model's change at the kick ``nominal + (1 + g_corrector) * delta`` (the corrector calibration acts on
the kick put into the lattice), read through each BPM's readout matrix ``M = diag(1 + gx, 1 + gy) R(θ)`` (gains and, optionally, a
roll; see :mod:`accelmo.fitting.bpm_readout`). The corrector kick is a parameter of the MAD-NG damap, so ``d(orbit)/d(kick)`` is exact
and the orbit's nonlinearity in the kick is kept; the readout columns ``∂M/∂b m`` are analytic. A BPM's readout parameters only
touch that BPM's readings, so the ``b`` Hessian is block diagonal (one ``k x k`` block per BPM, ``k`` = 2 or 3) and ``b`` is eliminated
by a Schur complement (:func:`reduce_blocks`) instead of carrying a dense matrix.

Parameter blocks: ``u = (q, g)`` (magnet knobs then corrector gains, dense) and ``b`` (BPM readout, BPM by BPM, block-diagonal Hessian).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.linalg.blas import dsyrk  # ty: ignore[missing-module-member]

from accelmo.fitting.priors import (
    ZERO_MEAN_SIGMA,
    inverse_variances,
    quadratic_prior,
    quadratic_prior_loss,
)
from accelmo.fitting.uncertainty import covariance

if TYPE_CHECKING:
    from accelmo.fitting.bpm_readout import ReadoutLayout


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


class CalibrationBlocks:
    """Summed loss, gradient and Gauss-Newton Hessian blocks (``2 JᵀWJ`` convention, unnormalised)."""

    ARRAYS = ("grad_u", "hess_uu", "hess_ub", "hess_bb", "grad_b")
    grad_u: np.ndarray
    hess_uu: np.ndarray
    hess_ub: np.ndarray
    hess_bb: np.ndarray
    grad_b: np.ndarray

    def __init__(
        self, n_q: int, n_g: int, n_b: int, per_bpm: int = 2, buffer=None, *, zero: bool = True
    ) -> None:
        """Blocks backed by ``buffer`` (a shared-memory buffer of :meth:`nbytes`) or by fresh arrays; ``zero=False`` keeps a buffer's contents.

        ``n_b`` counts every readout parameter, ``per_bpm`` of them per BPM.
        """
        self.n_q, self.n_g, self.n_b, self.per_bpm = n_q, n_g, n_b, per_bpm
        self.loss = 0.0
        shapes = self.shapes(n_q, n_g, n_b, per_bpm)
        count = self.nbytes(n_q, n_g, n_b, per_bpm) // 8
        if buffer is None:
            buffer = np.zeros(count)
        flat = np.frombuffer(buffer, dtype=np.float64, count=count)
        offset = 0
        for name, shape in shapes.items():
            size = int(np.prod(shape))
            setattr(self, name, flat[offset : offset + size].reshape(shape))
            offset += size
        if zero:
            flat[:] = 0.0

    @classmethod
    def shapes(cls, n_q: int, n_g: int, n_b: int, per_bpm: int = 2) -> dict[str, tuple[int, ...]]:
        """Array shape of each block; ``hess_bb`` holds one ``per_bpm`` square block per BPM."""
        n_u = n_q + n_g
        return {
            "grad_u": (n_u,),
            "hess_uu": (n_u, n_u),
            "hess_ub": (n_u, n_b),
            "hess_bb": (n_b // per_bpm, per_bpm, per_bpm),
            "grad_b": (n_b,),
        }

    @classmethod
    def nbytes(cls, n_q: int, n_g: int, n_b: int, per_bpm: int = 2) -> int:
        """Size in bytes of all blocks."""
        shapes = cls.shapes(n_q, n_g, n_b, per_bpm).values()
        return 8 * sum(int(np.prod(shape)) for shape in shapes)

    def add(self, other: CalibrationBlocks) -> None:
        """Add ``other`` to these blocks."""
        self.loss += other.loss
        self.grad_u += other.grad_u
        self.hess_uu += other.hess_uu
        self.hess_ub += other.hess_ub
        self.hess_bb += other.hess_bb
        self.grad_b += other.grad_b

    def to_payload(self) -> dict:
        """The scalars; the arrays travel through shared memory (a pickle would copy ~170 MB twice)."""
        return {
            "n_q": self.n_q,
            "n_g": self.n_g,
            "n_b": self.n_b,
            "per_bpm": self.per_bpm,
            "loss": self.loss,
        }

    def symmetrise(self) -> None:
        """Mirror the upper triangle of the magnet-knob block, which :func:`add_series` fills alone, onto the lower one."""
        h = self.hess_uu[: self.n_q, : self.n_q]
        h += np.triu(h, 1).T


def add_series(
    blocks: CalibrationBlocks,
    model: np.ndarray,
    jacobian: np.ndarray,
    d_gain: np.ndarray,
    targets,
    weights,
    planes: list[int],
    readout: tuple[np.ndarray, np.ndarray],
    bpm_index: np.ndarray,
    corrector_indices: list[int],
) -> None:
    """Add one series' contribution.

    The magnet-knob block of ``hess_uu`` gets its upper triangle only; call :meth:`CalibrationBlocks.symmetrise` once all series are in.

    ``model`` is the orbit change with every corrector kick scaled by ``1 + g`` (reference subtracted), row ``o`` the plane
    ``planes[o]`` (0 = x, 1 = y), and ``jacobian`` its quad derivatives; ``d_gain[..., j]`` is its derivative with respect to the gain of
    corrector ``corrector_indices[j]``. ``readout`` is ``(M, ∂M/∂b)`` at each BPM, shapes ``(n, 2, 2)`` and ``(n, k, 2, 2)``, and
    ``bpm_index`` each BPM's place in the ``b`` layout. Plane ``a`` reads ``Σ_c M_ac m_c`` against the target, so a roll mixes in the
    other plane's model; a plane that is not a row contributes nothing.
    """
    n_q = blocks.n_q
    g_rows = n_q + np.asarray(corrector_indices, dtype=int)
    m_read, dm_read = readout
    k = dm_read.shape[1]
    rows = dict(zip(planes, range(len(planes)), strict=True))
    m_full = np.zeros((2, model.shape[1]))
    for plane, o in rows.items():
        m_full[plane] = model[o]
    readout_cols = np.einsum("njab,bn->anj", dm_read, m_full)  # ∂(M m)_a/∂b_j
    cols = bpm_index[:, None] * k + np.arange(k)
    for a, o in rows.items():
        mixing = [(m_read[:, a, c], rows[c]) for c in rows if (m_read[:, a, c] != 0.0).any()]
        reading = sum(factor * model[row] for factor, row in mixing)
        jac = sum(factor[:, None] * jacobian[row] for factor, row in mixing)
        d_g = sum(factor[:, None] * d_gain[row] for factor, row in mixing)
        w = np.asarray(weights[o], dtype=float)
        r = np.where(w > 0.0, reading - np.asarray(targets[o], dtype=float), 0.0)
        wr = w * r
        d_b = readout_cols[a]

        blocks.loss += float(np.sum(w * r * r))
        blocks.grad_u[:n_q] += 2.0 * wr @ jac
        root = np.sqrt(2.0 * w)[:, None] * jac  # its Gram matrix is 2 Jᵀ w J
        blocks.hess_uu[:n_q, :n_q] += dsyrk(
            1.0, root.T, trans=0, lower=1
        ).T  # one triangle only (half the flops of a product)
        del root
        cross = (jac.T * (2.0 * w)) @ d_g
        blocks.grad_u[g_rows] += 2.0 * wr @ d_g
        blocks.hess_uu[np.ix_(g_rows, g_rows)] += 2.0 * (d_g.T * w) @ d_g
        blocks.hess_uu[:n_q, g_rows] += cross
        blocks.hess_uu[g_rows, :n_q] += cross.T
        blocks.grad_b[cols] += 2.0 * wr[:, None] * d_b
        blocks.hess_bb[bpm_index] += 2.0 * w[:, None, None] * d_b[:, :, None] * d_b[:, None, :]
        for j in range(k):
            blocks.hess_ub[:n_q, cols[:, j]] += jac.T * (2.0 * w * d_b[:, j])
            blocks.hess_ub[np.ix_(g_rows, cols[:, j])] += 2.0 * (d_g * (w * d_b[:, j])[:, None]).T


def apply_prior(
    blocks: CalibrationBlocks,
    u: np.ndarray,
    b: np.ndarray,
    sigma_g: float,
    ridge_b: np.ndarray,
    sigma_q: np.ndarray | None = None,
    *,
    zero_mean: np.ndarray | None = None,
    loss_only: bool = False,
):
    """Gaussian priors ``g²/σ_g²``, ``Σ ridge_b b²`` and ``q²/σ_q²`` added to the chi² blocks.

    ``ridge_b`` is ``1/σ²`` per readout parameter (0 leaves it free).

    ``sigma_q`` holds one absolute width per magnet knob (the knob's units); an entry of 0 leaves that knob free.
    ``loss_only`` adds the priors to ``blocks.loss`` alone (``blocks`` then needs only ``loss`` and ``n_q``): a loss-only trial
    evaluation has no gradient or Hessian blocks. ``zero_mean`` (indices into ``g``) holds the mean of those gains at 0
    with width :data:`ZERO_MEAN_SIGMA`.
    """
    n_q = blocks.n_q
    ridge = np.zeros(len(u))
    if sigma_q is not None:
        ridge[:n_q] = inverse_variances(sigma_q)
    if sigma_g > 0:
        ridge[n_q:] = 1.0 / sigma_g**2
    groups = (
        [n_q + np.asarray(zero_mean, dtype=int)] if zero_mean is not None and len(zero_mean) else []
    )
    prior = quadratic_prior(ridge, groups, 1.0 / ZERO_MEAN_SIGMA**2)
    blocks.loss += quadratic_prior_loss(u, prior)
    if not loss_only:
        blocks.grad_u += 2.0 * prior @ u
        blocks.hess_uu += 2.0 * prior
    blocks.loss += float(ridge_b @ b**2)
    if not loss_only:
        blocks.grad_b += 2.0 * ridge_b * b
        k = blocks.per_bpm
        blocks.hess_bb[:, range(k), range(k)] += 2.0 * ridge_b.reshape(-1, k)


def _bpm_blocks(blocks: CalibrationBlocks, matrix: np.ndarray) -> np.ndarray:
    """``matrix`` ``(rows, n_b)`` times the block-diagonal ``H_bb⁻¹``."""
    k = blocks.per_bpm
    inv = np.linalg.inv(blocks.hess_bb)
    return np.einsum("unk,nkl->unl", matrix.reshape(len(matrix), -1, k), inv).reshape(matrix.shape)


def reduce_blocks(blocks: CalibrationBlocks) -> tuple[np.ndarray, np.ndarray]:
    """Schur complement over ``b``: reduced ``(gradient, Hessian)`` of ``u``."""
    coupling = _bpm_blocks(blocks, blocks.hess_ub)  # H_ub H_bb⁻¹
    hess = blocks.hess_uu - coupling @ blocks.hess_ub.T
    grad = blocks.grad_u - coupling @ blocks.grad_b
    return grad, 0.5 * (hess + hess.T)


def gain_covariance(blocks: CalibrationBlocks) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Physical normal matrix of ``u``, and the 1-sigma of ``u`` and of ``b``, from blocks that include the priors.

    The blocks hold the chi² Hessian, so ``hess / 2`` is the inverse-variance normal matrix and its inverse the posterior covariance (the priors are part of the fit). ``b`` is marginalised over ``u``:
    with the block-diagonal ``H_bb``, ``Cov_bb = H_bb⁻¹ + H_bb⁻¹ H_ubᵀ Cov_u H_ub H_bb⁻¹`` and only its diagonal is formed.
    """
    scale = 0.5
    normal_u = reduce_blocks(blocks)[1] * scale
    cov_u = covariance(normal_u)
    k = blocks.per_bpm
    inv_bb = np.linalg.inv(blocks.hess_bb * scale)
    coupling = _bpm_blocks(blocks, blocks.hess_ub)  # H_ub H_bb⁻¹: the scale cancels
    var_b = inv_bb[:, range(k), range(k)].ravel() + np.einsum(
        "ij,ij->j", coupling, cov_u @ coupling
    )
    return normal_u, np.sqrt(np.clip(np.diag(cov_u), 0.0, None)), np.sqrt(np.clip(var_b, 0.0, None))


def back_substitute(blocks: CalibrationBlocks, delta_u: np.ndarray) -> np.ndarray:
    """Step of ``b`` that is optimal for the step ``delta_u`` (conditional Gauss-Newton minimiser)."""
    rhs = (blocks.grad_b + blocks.hess_ub.T @ delta_u)[None]
    return -_bpm_blocks(blocks, rhs)[0]
