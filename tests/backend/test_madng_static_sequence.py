"""A static MAD-NG sequence: live variables still act, every other variable is refused.

The skew quadrupole circuit is zero in the initial state, so switching it on later needs its
magnets still in the sequence and still following the variable.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from pymadng import MAD
from pymadng_utils.io.utils import read_knobs

from accelmo.backend import get_backend
from accelmo.backend.madng import engines
from accelmo.backend.madng.engines import make_sequence_static
from accelmo.backend.madng.machine_state import set_vars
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


def test_a_strength_following_a_live_element_attribute_stays_deferred() -> None:
    with MAD() as mad:
        mad.send("""
            local sequence, quadrupole in MAD.element
            loaded_sequence = sequence 'live' { l=4, refer='entry',
                quadrupole 'Q1' { at=0, l=1, k1=0.1 },
                quadrupole 'Q2' { at=2, l=1, k1 := 2 * loaded_sequence.Q1.k1 },
            }
            knob_names = {}
        """)
        make_sequence_static(mad, ["q1.k1"])
        set_vars(mad, {"q1.k1": 0.3})
        mad.send("py:send(loaded_sequence.Q1.k1):send(loaded_sequence.Q2.k1)")
        assert (mad.recv(), mad.recv()) == (0.3, 0.6)


def test_a_deferred_length_becomes_a_number() -> None:
    with MAD() as mad:
        mad.send("""
            local sequence, quadrupole in MAD.element
            MADX.lq = 1.5
            loaded_sequence = sequence 'len' { l=4, refer='entry',
                quadrupole 'Q1' { at=0, l := MADX.lq, k1=0.1 },
            }
            knob_names = {}
        """)
        make_sequence_static(mad, [])
        mad.send("py:send(type(loaded_sequence.Q1:var_get('l'))):send(loaded_sequence.Q1.l)")
        assert (mad.recv(), mad.recv()) == ("number", 1.5)


def test_only_elements_which_can_never_act_are_removed() -> None:
    with MAD() as mad:
        mad.send("""
            local sequence, quadrupole, sbend, hkicker, marker, monitor in MAD.element
            local observed in MAD.element.flags
            MADX.kzero, MADX.klive = 0, 0
            loaded_sequence = sequence 'prune' { l=20, refer='entry',
                marker 'M0' { at=0 },
                quadrupole 'ZERO' { at=1, l=1 },
                quadrupole 'ZERO_DEFERRED' { at=2, l=1, k1 := MADX.kzero },
                hkicker 'ZERO_KICK' { at=3, l=1, kick=0 },
                quadrupole 'POWERED' { at=4, l=1, k1=0.1 },
                sbend 'BEND' { at=5, l=1, angle=0.1 },
                quadrupole 'KNOB' { at=6, l=1, k1 := loaded_sequence.knob },
                quadrupole 'LIVE_VARIABLE' { at=7, l=1, k1 := MADX.klive },
                quadrupole 'LIVE_ATTRIBUTE' { at=8, l=1 },
                quadrupole 'OBSERVED' { at=9, l=1 },
                monitor 'BPM' { at=10 },
            }
            loaded_sequence.knob = 0
            loaded_sequence.OBSERVED:select(observed)
            loaded_sequence:cycle('M0')
            knob_names = {'knob'}
        """)
        make_sequence_static(mad, ["klive", "live_attribute.k1"])
        mad.send("""
            local names = {}
            for i = 1, #loaded_sequence do
                local name = loaded_sequence[i].name
                if name:sub(1, 1) ~= "$" then names[#names + 1] = name end
            end
            py:send(table.concat(names, " ")):send(loaded_sequence.__cycle)
        """)
        assert set(mad.recv().split()) == {
            "M0", "POWERED", "BEND", "KNOB", "LIVE_VARIABLE", "LIVE_ATTRIBUTE", "OBSERVED", "BPM",
        }  # fmt: skip
        assert mad.recv() == "M0"


def test_the_static_sequence_has_the_orbit_of_the_untouched_one(
    seq_b1: Path, tune_knobs: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = {**read_knobs(tune_knobs), KICK: 2e-5}
    static = _orbit(seq_b1, state, [], {})
    untouched = tmp_path / "untouched.mad"
    untouched.write_text("")
    monkeypatch.setattr(engines, "OPTIMISE_FOR_TRACKING", untouched)
    reference = _orbit(seq_b1, state, [], {})
    assert np.abs(reference).max() > MIN_EFFECT
    assert np.abs(static - reference).max() < TOL
