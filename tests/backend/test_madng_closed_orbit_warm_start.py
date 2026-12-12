"""MAD-NG closed orbit: a warm-started (predicted) solve gives the cold solve's orbit and Jacobian."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from accelmo.backend import get_backend
from accelmo.fitting.worker import WorkerConfig
from accelmo.machine.accelerators import PSB

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.serial

CORRECTOR_STATE = {"kbr3dvt3l4": 1e-4, "kbr3dhz2l4": 1e-4}
KNOB_SCALE = 2e-4
# Measured 1.5e-14 (Jacobian, scale 1e-2) and 1e-15 (orbit, scale 9e-4); a Jacobian taken at
# the unconverged predicted start was 2.1e-7 off.
JACOBIAN_TOL = 1e-12
ORBIT_TOL = 1e-14


def test_warm_solve_equals_cold_solve(seq_psb: Path) -> None:
    accelerator = PSB(ring=3, sequence_file=seq_psb, errors={"quad": {"k1"}})
    backend = get_backend("madng")
    model = backend.open_model(accelerator, magnet_range="$start/$end")
    names = list(model.knob_names)
    model.close()
    config = WorkerConfig(
        accelerator=accelerator, magnet_range="$start/$end", machine_state=CORRECTOR_STATE
    )
    engine = backend.ClosedOrbitEngine(
        config, dict.fromkeys(names, 0.0), optics_names=[], orbit_coords=["x", "y"], worker_id=0
    )
    engine.set_pt(0.0)
    rng = np.random.default_rng(8)
    jumped = {name: rng.uniform(-KNOB_SCALE, KNOB_SCALE) for name in names}

    engine.set_warm_start("warm")
    engine.solve(["x", "y"])  # stores the orbit and its knob sensitivity
    engine.set_knobs(jumped)
    warm = engine.solve(["x", "y"])  # starts from the predicted orbit
    engine.set_warm_start("cold")
    cold = engine.solve(["x", "y"])
    engine.close()

    assert np.abs(cold.values).max() > 5e-4
    np.testing.assert_allclose(warm.values, cold.values, rtol=0, atol=ORBIT_TOL)
    np.testing.assert_allclose(warm.jacobian, cold.jacobian, rtol=0, atol=JACOBIAN_TOL)
