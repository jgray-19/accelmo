"""LM gain priors and uncertainties on a linear problem whose data leave a common gain scale free."""

from __future__ import annotations

import numpy as np

from accelmo.fitting.priors import (
    ZERO_MEAN_SIGMA,
    LinearPrior,
    Priors,
    mean_prior,
    ridge_prior,
)
from accelmo.fitting.uncertainty import sandwich_uncertainties

N_GAINS, N_POINTS, SIGMA = 8, 40, 0.05


def _null_common_mode_problem(rng):
    """Residuals see only gain differences: every row of J sums to zero."""
    j = rng.normal(size=(N_POINTS, N_GAINS))
    j -= j.mean(axis=1, keepdims=True)
    w = np.diag(rng.uniform(0.5, 2.0, N_POINTS)) * 1e8
    truth = rng.normal(0.0, 0.03, N_GAINS) + 0.04
    return j, w, j @ truth, truth


def test_zero_mean_group_fixes_the_free_common_gain_at_zero() -> None:
    rng = np.random.default_rng(3)
    j, w, d, truth = _null_common_mode_problem(rng)
    priors = Priors(
        [
            ridge_prior("gain", np.full(N_GAINS, SIGMA)),
            mean_prior("mean", np.arange(N_GAINS), N_GAINS, ZERO_MEAN_SIGMA),
        ],
        N_GAINS,
    )
    _, grad, hessian = priors.terms(np.zeros(N_GAINS))
    solved = np.linalg.solve(2.0 * j.T @ w @ j + hessian, 2.0 * j.T @ w @ d - grad)
    assert abs(solved.mean()) < 1e-10
    np.testing.assert_allclose(solved - solved.mean(), truth - truth.mean(), atol=1e-5)


def test_chained_sandwich_is_the_correlated_noise_covariance() -> None:
    """Knobs + gains; starts cancel the common gain; correlated noise."""
    rng = np.random.default_rng(4)
    n_knobs = 3
    j_gain, w, _, _ = _null_common_mode_problem(rng)
    j_knob = rng.normal(size=(N_POINTS, n_knobs))
    j_chained = np.hstack([j_knob, j_gain])  # starts follow the gains: it is not
    root = rng.normal(size=(N_POINTS, N_POINTS)) * 1e-5
    sigma = root @ root.T + np.diag(np.full(N_POINTS, 1e-9))
    n = n_knobs + N_GAINS
    gains = np.arange(n_knobs, n)
    priors = Priors(
        [
            ridge_prior("gain", np.r_[np.zeros(n_knobs), np.full(N_GAINS, SIGMA)]),
            mean_prior("mean", gains, n, ZERO_MEAN_SIGMA),
        ],
        n,
    )
    prior = priors.terms(np.zeros(n))[2] / 2.0
    hessian = 2.0 * (j_chained.T @ w @ j_chained + prior)  # the LM's chi-square Hessian
    noise = j_chained.T @ w @ sigma @ w @ j_chained
    got = sandwich_uncertainties(0.5 * hessian, noise)
    inverse = np.linalg.inv(j_chained.T @ w @ j_chained + prior)
    want = inverse @ (j_chained.T @ w @ sigma @ w @ j_chained) @ inverse
    np.testing.assert_allclose(got, np.sqrt(np.diag(want)), rtol=1e-8)
    white = np.sqrt(np.diag(inverse))  # Hessian answer: right only for sigma = W⁻¹
    assert np.max(np.abs(got / white - 1.0)) > 0.1


def test_priors_give_the_bayesian_linear_posterior() -> None:
    """Data plus ridge and mean priors: one Gauss-Newton step is the exact posterior."""
    rng = np.random.default_rng(5)
    j, w, d, _ = _null_common_mode_problem(rng)
    sigma = np.full(N_GAINS, SIGMA)
    centre = rng.normal(0.0, 0.01, N_GAINS)
    mean_sigma = 1e-3
    priors = Priors(
        [
            ridge_prior("gain", sigma, centre),
            mean_prior("mean", np.arange(N_GAINS), N_GAINS, mean_sigma),
        ],
        N_GAINS,
    )
    a = np.full((1, N_GAINS), 1.0 / N_GAINS)
    information = j.T @ w @ j + np.diag(1.0 / sigma**2) + a.T @ a / mean_sigma**2
    posterior = np.linalg.solve(information, j.T @ w @ d + centre / sigma**2)

    start = np.zeros(N_GAINS)
    _, grad, hessian = priors.terms(start)
    step = np.linalg.solve(2.0 * j.T @ w @ j + hessian, 2.0 * j.T @ w @ d - grad)
    np.testing.assert_allclose(start + step, posterior, rtol=0, atol=1e-12)
    _, _, hessian = priors.terms(posterior)
    np.testing.assert_allclose(j.T @ w @ j + hessian / 2.0, information, rtol=1e-14)
    pulls = priors.pulls(posterior)
    np.testing.assert_allclose(pulls["gain"], (posterior - centre) / sigma, rtol=1e-12)
    np.testing.assert_allclose(pulls["mean"], [posterior.mean() / mean_sigma], rtol=1e-12)


def test_ridge_prior_is_its_dense_linear_prior() -> None:
    """The vector form adds bit for bit what the diagonal rows would."""
    rng = np.random.default_rng(6)
    sigma = np.r_[0.0, rng.uniform(1e-3, 2.0, N_GAINS)]
    centre, params = rng.normal(size=(2, len(sigma)))
    held = sigma > 0
    dense = LinearPrior("gain", np.eye(len(sigma))[held], centre[held], sigma[held])
    ours = Priors([ridge_prior("gain", sigma, centre)], len(sigma))
    reference = Priors([dense], len(sigma))
    for got, want in zip(ours.terms(params), reference.terms(params), strict=True):
        np.testing.assert_array_equal(got, want)
    assert ours.loss(params) == reference.loss(params)
    np.testing.assert_array_equal(ours.pulls(params)["gain"], reference.pulls(params)["gain"])
    for got, want in zip(ours.priors[0].residual(params), dense.residual(params), strict=True):
        np.testing.assert_array_equal(got, want)
