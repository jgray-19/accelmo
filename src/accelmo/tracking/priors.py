"""The Gaussian priors of a tracking fit, on its magnet knobs and BPM readout parameters."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from accelmo.fitting.bpm_readout import readout_sigmas
from accelmo.fitting.priors import Prior, readout_mean_priors, ridge_prior

if TYPE_CHECKING:
    from accelmo.config import TrackingParameters
    from accelmo.fitting.priors import Priors

LOGGER = logging.getLogger(__name__)


def prior_widths(
    knob_sigma: np.ndarray, readout_names: list[str], parameters: TrackingParameters
) -> np.ndarray:
    """Zero-centred prior width per fitted parameter (0 = none): magnet knobs, then the readout.

    ``knob_sigma`` covers both, from ``knob_sigmas``; a readout parameter named there
    overrides ``bpm_gain_sigma`` / ``bpm_roll_sigma``.
    """
    default = np.zeros(len(knob_sigma))
    default[len(knob_sigma) - len(readout_names) :] = readout_sigmas(
        readout_names,
        parameters.bpm_gain_sigma,
        parameters.bpm_roll_sigma,
        parameters.bpm_offset_sigma,
    )
    return np.where(knob_sigma > 0, knob_sigma, default)


def constraint_priors(
    knob_names: list[str], start: dict[str, float], parameters: TrackingParameters
) -> list[Prior]:
    """The priors other than the zero-centred widths; ``start`` holds every start value."""
    priors: list[Prior] = []
    params = np.array([start[name] for name in knob_names])
    if held := parameters.held_knobs:
        widths = np.array([held.get(name, 0.0) for name in knob_names])
        priors.append(ridge_prior("held knobs", widths, centre=params))
    priors += readout_mean_priors(
        knob_names, parameters.zero_mean_gain_planes, parameters.zero_mean_gain_sigma
    )
    return priors


def log_pulls(priors: Priors, params: np.ndarray) -> None:
    """Log how far ``params`` pull on every prior."""
    for name, pull in priors.pulls(params).items():
        LOGGER.info(
            "Prior %s: pull rms %.3g, max |pull| %.3g",
            name,
            np.sqrt(np.mean(pull**2)),
            np.abs(pull).max(),
        )
