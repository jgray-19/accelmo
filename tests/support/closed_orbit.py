"""Closed orbits of a machine in several states."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from accelmo.fitting.config import SequenceConfig
from accelmo.machine.accelerators import PSB
from accelmo.poco import (
    ClosedOrbitFitter,
    ClosedOrbitMeasurement,
    ClosedOrbitSeries,
    LevenbergMarquardtConfig,
)

if TYPE_CHECKING:
    from pathlib import Path

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

from typing import TYPE_CHECKING

from accelmo.backend.madng import MadInterface
from tests.support.closed_twiss import _knob_names

if TYPE_CHECKING:
    from pathlib import Path


KWARGS = {"misalignments": {"quad": {"dx", "dy"}}}


TRUTH_HALF_WIDTH = 5e-5


BPM_RESOLUTION = 5e-5  # m


TRIM = 2e-4  # rad


#: Quadrupole settings as multiples of the model's own kbrqf/kbrqd.
STATES = {
    "nominal": (1.0, 1.0),
    "focusing-up": (1.08, 1.0),
    "defocusing-down": (1.0, 0.92),
    "both": (1.05, 0.95),
    "opposite": (0.94, 1.06),
}


def _quad_globals(seq_psb: Path, scales: tuple[float, float]) -> dict[str, float]:
    probe = MadInterface(
        PSB(ring=3, sequence_file=seq_psb, **KWARGS), py_name="py", create_knobs=True
    )
    values = {}
    for name in ("kbrqf", "kbrqd"):
        probe.mad.send(f"py:send(MADX['{name}'])")
        values[name] = float(probe.mad.recv())
    del probe
    return {
        name: values[name] * scale for name, scale in zip(("kbrqf", "kbrqd"), scales, strict=True)
    }


def _orbit(
    seq_psb: Path, truth: dict[str, float], machine_state: dict[str, float], pt: float = 0.0
) -> pd.DataFrame:
    """The orbit of the misaligned machine at ``machine_state`` and momentum ``pt``, as a measurement."""
    iface = MadInterface(
        PSB(ring=3, sequence_file=seq_psb, **KWARGS), py_name="py", create_knobs=True
    )
    iface.update_knob_values(truth)
    for name, value in machine_state.items():
        iface.mad.send(f"MADX['{name}'] = {value:.15e}")
    iface.mad.send(
        f"motws = twiss{{sequence=loaded_sequence, observe=1, X0={{pt={pt:.15e}}}, coupling=true, method=6}}"
    )
    twiss = iface.mad.motws.to_df(columns=["name", "x", "y"]).set_index("name")
    del iface
    return pd.DataFrame(
        {"X": twiss["x"], "Y": twiss["y"], "ERRX": BPM_RESOLUTION, "ERRY": BPM_RESOLUTION}
    )


def _truth(seq_psb: Path, seed: int = 0) -> dict[str, float]:
    names = _knob_names(seq_psb, KWARGS)
    rng = np.random.default_rng(seed)
    return {
        name: float(value)
        for name, value in zip(
            names, rng.uniform(-TRUTH_HALF_WIDTH, TRUTH_HALF_WIDTH, len(names)), strict=True
        )
    }


def _absolute_series(seq_psb: Path, truth: dict[str, float], label: str) -> ClosedOrbitSeries:
    machine_state = _quad_globals(seq_psb, STATES[label])
    return ClosedOrbitSeries(
        measurements=(ClosedOrbitMeasurement(_orbit(seq_psb, truth, machine_state)),),
        machine_state=machine_state,
        absolute_planes=("x", "y"),
        label=label,
    )


def _fitted(
    seq_psb: Path, series: list[ClosedOrbitSeries], **kwargs
) -> tuple[dict[str, float], ClosedOrbitFitter]:
    fitter = ClosedOrbitFitter(
        accelerator=PSB(ring=3, sequence_file=seq_psb, **KWARGS),
        sequence_config=SequenceConfig(magnet_range="$start/$end"),
        series=series,
        lm_config=LevenbergMarquardtConfig(max_iterations=40),
        knob_sigmas=dict.fromkeys(("dx", "dy"), TRUTH_HALF_WIDTH / np.sqrt(3)),
        **kwargs,
    )
    try:
        knobs = fitter.run().knobs
    finally:
        fitter.close()
    return knobs, fitter
