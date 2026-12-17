"""The xtrack corrector-gain Jacobian columns (differences) on the PSB ring 3.

They equal independent small-step differences of the xtrack orbit, and MAD-NG's TPSA columns to
the accuracy at which the two backends' orbits agree.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from accelmo.backend import get_backend
from accelmo.fitting.worker import WorkerConfig
from accelmo.machine.accelerators import PSB
from accelmo.poco.calibration import corrector_gain_knob_name

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.serial

KICKS = {"kbr3dhz2l4": 1e-4, "kbr3dvt3l4": -1e-4}  # rad
GAIN = 0.1  # the corrector delivers 10 % more than asked
OBSERVABLES = ["x", "y"]
FD_STEP = 1e-3
TOL_FD = 1e-6  # relative to the largest column entry
TOL_BACKENDS = 3e-4  # relative; the two backends' orbits differ by 2.3e-4 here


def _open(backend: str, seq_psb: Path):
    accelerator = PSB(ring=3, sequence_file=seq_psb, errors={"quad": {"k1"}}, backend=backend)
    module = get_backend(backend)
    model = module.open_model(accelerator, magnet_range="$start/$end")
    knobs = dict.fromkeys(model.knob_names, 0.0)
    model.close()
    gain_knobs = [corrector_gain_knob_name(name) for name in KICKS]
    engine = module.ClosedOrbitEngine(
        WorkerConfig(accelerator=accelerator, magnet_range="$start/$end"),
        knobs,
        optics_names=[],
        orbit_coords=OBSERVABLES,
        worker_id=0,
        extra_knobs=gain_knobs,
        live_variables=list(KICKS),
    )
    engine.set_pt(0.0)
    engine.set_warm_start("gain")
    engine.set_vars(KICKS)
    scaled = [(n, k, 1.0 + GAIN, g) for (n, k), g in zip(KICKS.items(), gain_knobs, strict=True)]
    engine.scale_globals(scaled)
    engine.set_knobs(knobs)
    return engine, len(knobs)


def _gain_columns(backend: str, seq_psb: Path):
    engine, n_magnet = _open(backend, seq_psb)
    try:
        solution = engine.solve(OBSERVABLES)
    finally:
        engine.close()
    assert solution.jacobian.shape[2] == n_magnet + len(KICKS)
    return solution.values, solution.jacobian[..., n_magnet:]


def test_gain_columns_match_small_step_differences(seq_psb: Path) -> None:
    engine, n_magnet = _open("xtrack", seq_psb)
    try:
        columns = engine.solve(OBSERVABLES).jacobian[..., n_magnet:]
        for i, (name, kick) in enumerate(KICKS.items()):
            orbits = []
            for sign in (1, -1):
                engine.set_vars({name: kick * (1.0 + GAIN + sign * FD_STEP)})
                orbits.append(engine.solve(OBSERVABLES, jacobian=False).values)
            engine.set_vars({name: kick * (1.0 + GAIN)})
            difference = (orbits[0] - orbits[1]) / (2 * FD_STEP)
            assert np.abs(difference).max() > 1e-4
            assert np.abs(columns[..., i] - difference).max() / np.abs(difference).max() < TOL_FD
    finally:
        engine.close()


def test_gain_columns_match_madng(seq_psb: Path) -> None:
    orbit_x, columns_x = _gain_columns("xtrack", seq_psb)
    orbit_m, columns_m = _gain_columns("madng", seq_psb)
    assert np.abs(orbit_x - orbit_m).max() / np.abs(orbit_m).max() < TOL_BACKENDS
    assert np.abs(columns_m).max() > 1e-4
    assert np.abs(columns_x - columns_m).max() / np.abs(columns_m).max() < TOL_BACKENDS
