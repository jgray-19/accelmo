"""Gain uncertainties are the marginal sigmas of the full (u, b) normal matrix."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import block_diag

from accelmo.poco.calibration import CalibrationBlocks, gain_covariance


@pytest.mark.parametrize("per_bpm", [2, 3])
def test_marginal_sigmas_match_the_dense_inverse(per_bpm) -> None:
    n_q, n_g, n_bpm = 4, 2, 3
    n_u, n_b = n_q + n_g, per_bpm * n_bpm
    rng = np.random.default_rng(0)
    roots = rng.normal(size=(n_bpm, per_bpm + 2, per_bpm))
    d = np.einsum("nij,nik->njk", roots, roots)  # one positive-definite block per BPM
    h_ub = rng.normal(size=(n_u, n_b))
    root = rng.normal(size=(n_u + 3, n_u))
    h_uu = h_ub @ np.linalg.inv(block_diag(*d)) @ h_ub.T + root.T @ root
    physical = np.block([[h_uu, h_ub], [h_ub.T, block_diag(*d)]])

    blocks = CalibrationBlocks(n_q, n_g, n_b, per_bpm)  # chi² Hessian: twice the normal matrix
    blocks.hess_uu[:], blocks.hess_ub[:], blocks.hess_bb[:] = 2 * h_uu, 2 * h_ub, 2 * d

    normal_u, sigma_u, sigma_b = gain_covariance(blocks)

    dense = np.sqrt(np.diag(np.linalg.inv(physical)))
    np.testing.assert_allclose(sigma_u, dense[:n_u], rtol=1e-9)
    np.testing.assert_allclose(sigma_b, dense[n_u:], rtol=1e-9)
    assert normal_u.shape == (n_u, n_u)
