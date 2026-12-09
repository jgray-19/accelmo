"""The equal-kick prior: exact derivatives, and it equalises amplitudes without touching phases."""

from __future__ import annotations

import numpy as np
import pytest

from accelmo.fitting.priors import Priors
from accelmo.tracking.kick_prior import EqualKickPrior, ZeroStartKicksError

N_FILES = 4
NAMES = ["BR.QFO11.dk1l"] + [
    f"{plane}ackicker_{part}.volt_f{f}" for f in range(N_FILES) for plane in "hv" for part in "ab"
]


def _kicks(rng: np.random.Generator, amplitude: dict[str, np.ndarray]) -> np.ndarray:
    params = np.zeros(len(NAMES))
    params[0] = 1e-3
    for f in range(N_FILES):
        for plane in "hv":
            phase = rng.uniform(0, 2 * np.pi)
            a = NAMES.index(f"{plane}ackicker_a.volt_f{f}")
            params[a : a + 2] = amplitude[plane][f] * np.array([np.cos(phase), np.sin(phase)])
    return params


def _amplitudes(params: np.ndarray) -> np.ndarray:
    a = [i for i, n in enumerate(NAMES) if "ackicker_a" in n]
    return np.hypot(params[a], params[np.array(a) + 1])


def test_jacobian_matches_finite_differences() -> None:
    rng = np.random.default_rng(0)
    params = _kicks(
        rng, {"h": rng.uniform(1, 3, N_FILES) * 1e-6, "v": rng.uniform(1, 3, N_FILES) * 1e-6}
    )
    prior = EqualKickPrior(NAMES, params, "planes", 1e-3)
    _, jac = prior.residual(params)
    step = 1e-12
    for i in range(len(NAMES)):
        up, down = params.copy(), params.copy()
        up[i] += step
        down[i] -= step
        fd = (prior.residual(up)[0] - prior.residual(down)[0]) / (2 * step)
        np.testing.assert_allclose(jac[:, i], fd, rtol=1e-6, atol=1e-6 * np.abs(jac).max())


@pytest.mark.parametrize(("groups", "ratio_free"), [("all", False), ("planes", True)])
def test_gauss_newton_equalises_the_amplitudes_and_keeps_the_phases(groups, ratio_free) -> None:
    """From unequal kicks, prior-only Gauss-Newton converges to equal amplitudes in each group
    ("planes" keeps the y/x ratio free, "all" ties it to 1) and leaves every drive phase alone."""
    rng = np.random.default_rng(1)
    params = _kicks(
        rng, {"h": rng.uniform(1, 3, N_FILES) * 1e-6, "v": rng.uniform(0.2, 0.6, N_FILES) * 1e-6}
    )
    a = [i for i, n in enumerate(NAMES) if "ackicker_a" in n]
    phases = np.arctan2(params[np.array(a) + 1], params[a])
    priors = Priors([EqualKickPrior(NAMES, params, groups, 1e-3)], len(NAMES))
    for _ in range(30):
        _, grad, hessian = priors.terms(params)
        params = params - np.linalg.lstsq(hessian, grad, rcond=None)[0]
    amp = _amplitudes(params).reshape(N_FILES, 2)
    np.testing.assert_allclose(amp[:, 0], amp[0, 0], rtol=1e-10)
    np.testing.assert_allclose(amp[:, 1], amp[0, 1], rtol=1e-10)
    assert (abs(amp[0, 1] / amp[0, 0] - 1.0) > 0.1) == ratio_free
    np.testing.assert_allclose(np.arctan2(params[np.array(a) + 1], params[a]), phases, atol=1e-12)
    assert params[0] == 1e-3


@pytest.mark.parametrize("groups", ["all", "planes"])
def test_pull_is_relative_and_does_not_favour_smaller_kicks(groups) -> None:
    """The same relative spread gives the same pulls at any overall amplitude, so the prior
    exerts no force along a common rescaling of every kick."""
    rng = np.random.default_rng(2)
    start = _kicks(rng, {"h": np.full(N_FILES, 2e-6), "v": np.full(N_FILES, 2e-6)})
    prior = EqualKickPrior(NAMES, start, groups, 1e-3)
    spread = _kicks(
        rng,
        {"h": rng.uniform(0.9, 1.1, N_FILES) * 2e-6, "v": rng.uniform(0.9, 1.1, N_FILES) * 2e-6},
    )
    shrunk = spread.copy()
    shrunk[1:] *= 0.2
    pull, jac = prior.residual(spread)
    np.testing.assert_allclose(prior.residual(shrunk)[0], pull, rtol=1e-12)
    scale_direction = np.r_[0.0, spread[1:]]
    np.testing.assert_allclose(jac @ scale_direction, 0.0, atol=1e-9 * np.abs(pull).max())


def test_zero_start_kicks_are_refused() -> None:
    with pytest.raises(ZeroStartKicksError):
        EqualKickPrior(NAMES, np.zeros(len(NAMES)), "all", 1e-3)


def test_hold_scale_keeps_the_mean_squared_kick_and_has_exact_derivatives() -> None:
    """With hold_scale the common amplitude cannot be rescaled: a rescaled kick set is pulled back
    to the start scale, and the Jacobian matches finite differences."""
    rng = np.random.default_rng(2)
    params = _kicks(
        rng, {"h": rng.uniform(1, 3, N_FILES) * 1e-6, "v": rng.uniform(1, 3, N_FILES) * 1e-6}
    )
    prior = EqualKickPrior(NAMES, params, "all", 1e-3, hold_scale=True)
    r0, jac = prior.residual(params)
    assert r0[-1] == 0.0
    step = 1e-12
    for i in range(len(NAMES)):
        up, down = params.copy(), params.copy()
        up[i] += step
        down[i] -= step
        fd = (prior.residual(up)[0] - prior.residual(down)[0]) / (2 * step)
        np.testing.assert_allclose(jac[:, i], fd, rtol=1e-6, atol=1e-6 * np.abs(jac).max())
    scaled = params.copy()
    kicks = [i for i, n in enumerate(NAMES) if "ackicker" in n]
    scaled[kicks] *= 1.1
    assert prior.residual(scaled)[0][-1] == pytest.approx((1.1**2 - 1.0) / 2e-3)
    free = EqualKickPrior(NAMES, params, "all", 1e-3)
    np.testing.assert_allclose(free.residual(scaled)[0], free.residual(params)[0], rtol=1e-9)
