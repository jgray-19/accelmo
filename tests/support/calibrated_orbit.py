"""Calibrated closed-orbit series and fitter."""

from __future__ import annotations

from typing import TYPE_CHECKING

from accelmo.fitting.config import SequenceConfig
from accelmo.machine.accelerators import PSB
from accelmo.poco import (
    ClosedOrbitMeasurement,
    ClosedOrbitSeries,
    LevenbergMarquardtConfig,
)
from accelmo.poco.calibrated import CalibratedClosedOrbitFitter
from tests.support.closed_orbit import KWARGS, STATES, TRIM, _orbit, _quad_globals

if TYPE_CHECKING:
    from pathlib import Path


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


def _fitter(seq_k: Path, series: list[ClosedOrbitSeries], **kwargs) -> CalibratedClosedOrbitFitter:
    return CalibratedClosedOrbitFitter(
        accelerator=PSB(ring=3, sequence_file=seq_k, **KWARGS),
        sequence_config=SequenceConfig(magnet_range="$start/$end"),
        series=series,
        lm_config=LevenbergMarquardtConfig(max_iterations=40),
        **kwargs,
    )
