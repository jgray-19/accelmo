"""Closed-orbit series and fitters with BPM and corrector calibration."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from accelmo.fitting.config import SequenceConfig
from accelmo.machine.accelerators import PSB
from accelmo.poco import (
    ClosedOrbitFitter,
    ClosedOrbitMeasurement,
    ClosedOrbitSeries,
    LevenbergMarquardtConfig,
)
from tests.support.closed_orbit import KWARGS, STATES, TRIM, _orbit, _quad_globals, _truth

if TYPE_CHECKING:
    from pathlib import Path

CORRECTORS = ("kbr3dhz2l4", "kbr3dhz8l1", "kbr3dvt2l4")
KICKS = ((1e-3, -8e-4, 6e-4), (-6e-4, 1e-3, -9e-4))
GAIN_ERRORS = {plane: np.random.default_rng(3).uniform(-0.03, 0.03, 16) for plane in ("x", "y")}


def _series(
    seq_k: Path, truth: dict[str, float], label: str, corrector: str, gain: float = 0.0
) -> ClosedOrbitSeries:
    """The orbit change from the model's own state to quadrupole state ``label`` with ``corrector`` trimmed.

    The machine puts ``(1 + gain) * TRIM`` into the lattice; the series' state records the requested ``TRIM``.
    """
    state = {**_quad_globals(seq_k, STATES[label]), corrector: TRIM}
    signal = _orbit(seq_k, truth, {**state, corrector: (1.0 + gain) * TRIM})
    reference = _orbit(seq_k, truth, {})
    return ClosedOrbitSeries(
        (ClosedOrbitMeasurement(signal, reference=reference),), machine_state=state, label=label
    )


def _fitter(seq_k: Path, series: list[ClosedOrbitSeries], **kwargs) -> ClosedOrbitFitter:
    return ClosedOrbitFitter(
        accelerator=PSB(ring=3, sequence_file=seq_k, **KWARGS),
        sequence_config=SequenceConfig(magnet_range="$start/$end"),
        series=series,
        lm_config=LevenbergMarquardtConfig(max_iterations=40),
        **{"sigma_bpm": 1e-2, "sigma_corrector": 1e-2, **kwargs},
    )


def orbit_fitter(seq: Path, labels: list[str], **kwargs):
    """Absolute orbits of a perfect machine read with ``GAIN_ERRORS``."""
    truth = dict.fromkeys(_truth(seq), 0.0)
    series = []
    for label in labels:
        for kick in KICKS:
            state = {
                **_quad_globals(seq, STATES[label]),
                **dict(zip(CORRECTORS, kick, strict=True)),
            }
            orbit = _orbit(seq, truth, state)
            orbit["X"] *= 1.0 + GAIN_ERRORS["x"]
            orbit["Y"] *= 1.0 + GAIN_ERRORS["y"]
            orbit[["ERRX", "ERRY"]] = 1e-6
            series.append(
                ClosedOrbitSeries(
                    (ClosedOrbitMeasurement(orbit),),
                    machine_state=state,
                    absolute_planes=("x", "y"),
                    label=f"{label}{kick[0]:+g}",
                )
            )
    return _fitter(
        seq,
        series,
        sigma_corrector=None,
        sigma_bpm=0.1,
        knob_sigmas={"dx": 1e-9, "dy": 1e-9},
        kick_prefix="kbr3",
        **kwargs,
    )
