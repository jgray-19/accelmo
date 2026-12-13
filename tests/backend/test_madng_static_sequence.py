"""A static MAD-NG sequence: live variables still act, every other variable is refused.

The skew quadrupole circuit is zero in the initial state, so switching it on later needs its
magnets still in the sequence and still following the variable.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from pymadng_utils.io.utils import read_knobs

from accelmo.backend import get_backend
from accelmo.fitting.worker import WorkerConfig
from accelmo.machine.accelerators import LHC

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.serial

SKEW = "kqs.a23b1"
STRENGTH = 1e-4
KICK = "acbh12.r2b1"
MIN_EFFECT = 1e-6  # [m]
TOL = 1e-12  # [m]


def _orbit(seq: Path, state: dict[str, float], live: list[str], later: dict[str, float]):
    acc = LHC(beam=1, sequence_file=seq, errors={"quad": {"k1"}}, backend="madng")
    config = WorkerConfig(accelerator=acc, magnet_range="$start/$end", machine_state=state)
    probe = get_backend("madng").open_model(acc, magnet_range="$start/$end")
    knobs = dict.fromkeys(probe.knob_names, 0.0)
    probe.close()
    engine = get_backend("madng").ClosedOrbitEngine(
        config, knobs, optics_names=[], orbit_coords=["x", "y"], worker_id=0, live_variables=live
    )
    try:
        engine.set_pt(0.0)
        engine.set_vars(later)
        engine.set_knobs(knobs)
        return engine.solve(("x", "y")).values
    finally:
        engine.close()


def test_a_live_variable_set_later_acts_as_in_the_machine_state(
    seq_b1: Path, tune_knobs: Path
) -> None:
    state = {**read_knobs(tune_knobs), KICK: 2e-5}
    off = _orbit(seq_b1, state, [], {})
    in_state = _orbit(seq_b1, {**state, SKEW: STRENGTH}, [], {})
    later = _orbit(seq_b1, state, [SKEW], {SKEW: STRENGTH})
    assert np.abs(in_state - off).max() > MIN_EFFECT
    assert np.abs(later - in_state).max() < TOL


def test_setting_a_static_variable_is_refused(seq_b1: Path, tune_knobs: Path) -> None:
    with pytest.raises(ValueError, match="live_variables"):
        _orbit(seq_b1, read_knobs(tune_knobs), [], {SKEW: STRENGTH})
