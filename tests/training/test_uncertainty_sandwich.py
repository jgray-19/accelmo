"""Sandwich covariance algebra, on small matrices."""

from __future__ import annotations

import numpy as np

from accelmo.fitting.uncertainty import (
    HESSIAN_MIN_EIGENVALUE,
    sandwich_covariance,
    sandwich_uncertainties,
)
from accelmo.tracking.uncertainty import (
    UncertaintyCollection,
    UncertaintyPart,
    merge_uncertainty_parts,
    noise_matrix,
)
from accelmo.tracking.uncertainty_report import parameter_covariance


def test_sandwich_uncertainties_are_finite_and_non_negative_for_an_indefinite_normal_matrix() -> (
    None
):
    uncertainties = sandwich_uncertainties(
        np.array([[4.0, 0.0], [0.0, -1e-12]], dtype=np.float64),
        np.diag([4.0, HESSIAN_MIN_EIGENVALUE]),
    )

    assert np.all(np.isfinite(uncertainties))
    assert np.all(uncertainties >= 0.0)
    assert np.isclose(uncertainties[0], 0.5)
    assert np.isclose(uncertainties[1], 1.0 / np.sqrt(HESSIAN_MIN_EIGENVALUE))


def test_sandwich_covariance_is_the_full_matrix_behind_the_sigmas() -> None:
    normal = np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 0.5], [0.0, 0.5, 2.0]])
    noise = np.array([[5.0, 0.2, 0.0], [0.2, 4.0, 0.1], [0.0, 0.1, 3.0]])
    cov = sandwich_covariance(normal, noise)
    inverse = np.linalg.inv(normal)
    np.testing.assert_allclose(cov, inverse @ noise @ inverse, rtol=1e-12)
    np.testing.assert_allclose(np.sqrt(np.diag(cov)), sandwich_uncertainties(normal, noise))
    assert abs(cov[0, 1]) > 0.0


def test_shared_reading_noise_is_summed_before_squaring() -> None:
    # Two workers observe reading 7; worker b also starts from reading 9.
    g_a, g_b, g_start = np.array([1.0, 2.0]), np.array([3.0, -1.0]), np.array([0.5, 0.5])
    part_a = UncertaintyPart(np.eye(2), np.array([7]), g_a[None, :], np.array([0.1]))
    part_b = UncertaintyPart(
        2.0 * np.eye(2),
        np.array([7, 9, 11]),
        np.stack([g_b, g_start, g_start]),
        np.array([0.1, 0.2, np.inf]),
    )

    merged = merge_uncertainty_parts([part_a, part_b], n_knobs=2)

    shared = g_a + g_b
    np.testing.assert_allclose(merged.normal, 3.0 * np.eye(2))
    # The unobserved reading 11 (infinite variance) carries no noise.
    np.testing.assert_allclose(
        noise_matrix(merged), 0.1 * np.outer(shared, shared) + 0.2 * np.outer(g_start, g_start)
    )


def test_incremental_merge_matches_one_shot_merge() -> None:
    # The manager folds workers into a running merge chunk by chunk.
    rng = np.random.default_rng(1)
    parts = [
        UncertaintyPart(
            np.eye(3) * (i + 1),
            rng.integers(0, 30, size=50),
            rng.normal(size=(50, 3)),
            np.full(50, 0.3),
        )
        for i in range(5)
    ]

    one_shot = merge_uncertainty_parts(parts, n_knobs=3)
    running = merge_uncertainty_parts(parts[:2], n_knobs=3)
    running = merge_uncertainty_parts([*parts[2:4], running], n_knobs=3)
    running = merge_uncertainty_parts([running, parts[4]], n_knobs=3)

    np.testing.assert_array_equal(running.reading_ids, one_shot.reading_ids)
    np.testing.assert_allclose(running.normal, one_shot.normal, rtol=1e-14)
    np.testing.assert_allclose(noise_matrix(running), noise_matrix(one_shot), rtol=1e-12)


def test_sandwich_reduces_to_inverse_normal_matrix_for_independent_readings() -> None:
    rng = np.random.default_rng(0)
    jacobian = rng.normal(size=(40, 3))
    variances = rng.uniform(0.5, 2.0, size=40)
    # Each reading is used once with w = 1/σ²: B = A, so Cov = A⁻¹.
    part = UncertaintyPart(
        jacobian.T @ (jacobian / variances[:, None]),
        np.arange(40),
        -jacobian / variances[:, None],
        variances,
    )

    merged = merge_uncertainty_parts([part], n_knobs=3)
    sigmas = sandwich_uncertainties(merged.normal, noise_matrix(merged))

    np.testing.assert_allclose(sigmas, np.sqrt(np.diag(np.linalg.inv(part.normal))))


def test_priors_count_as_measurements_with_a_chained_hessian() -> None:
    """With matched noise (B = A) the covariance is the posterior (A + P)^-1, P alone without data."""
    normal = np.array([[4.0, 1.0], [1.0, 3.0]])
    precision = np.diag([1e4, 25.0])
    for data in (normal, np.zeros((2, 2))):
        collection = UncertaintyCollection({"true": (data, data)})
        cov = parameter_covariance(collection, precision, chained_hessian=2.0 * (data + precision))
        np.testing.assert_allclose(cov, np.linalg.inv(data + precision), rtol=1e-12)
