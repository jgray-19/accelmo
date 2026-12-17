"""A series knob ``<element>.dk1l@<tag>`` acts like the element's own ``dk1l`` where ``gate_<tag>`` is 1 and not at all where it is 0."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from accelmo.backend.madng import MadInterface
from accelmo.machine.accelerators import PSB
from accelmo.machine.accelerators.base import SeriesKnob

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.serial, pytest.mark.slow]

ELEMENT = "BR.QDE14"
CORRECTOR = "kbr3dhz2l4"
KICK = 2e-4  # rad
DK1L = 3e-3  # 1/m


class SeriesPSB(PSB):
    def series_knobs(self) -> tuple[SeriesKnob, ...]:
        return (SeriesKnob(ELEMENT, "k1", "a"), SeriesKnob(ELEMENT, "k1", "b"))


def _orbit(seq_psb: Path, knobs: dict[str, float], gates: dict[str, float]) -> np.ndarray:
    iface = MadInterface(
        SeriesPSB(ring=3, sequence_file=seq_psb, errors={"quad": {"k1"}}),
        py_name="py",
        create_knobs=True,
    )
    iface.update_knob_values(knobs)
    for name, value in {CORRECTOR: KICK, **gates}.items():
        iface.mad.send(f"MADX['{name}'] = {value!r}")
    iface.mad.send("co = twiss{sequence=loaded_sequence, observe=1, coupling=true, method=6}")
    twiss = iface.mad.co.to_df(columns=["name", "x", "y"])
    del iface
    return twiss[["x", "y"]].to_numpy()


def test_series_knob_acts_only_where_its_gate_is_on(seq_psb: Path) -> None:
    own = _orbit(seq_psb, {f"{ELEMENT}.dk1l": DK1L}, {})
    nominal = _orbit(seq_psb, {}, {})
    extra = {f"{ELEMENT}.dk1l@a": DK1L}
    assert np.abs(own - nominal).max() > 1e-6
    np.testing.assert_allclose(_orbit(seq_psb, extra, {"gate_a": 1.0}), own, rtol=0, atol=1e-12)
    np.testing.assert_allclose(_orbit(seq_psb, extra, {"gate_a": 0.0}), nominal, rtol=0, atol=1e-12)
    np.testing.assert_allclose(_orbit(seq_psb, extra, {"gate_b": 1.0}), nominal, rtol=0, atol=1e-12)
    both = _orbit(seq_psb, {**extra, f"{ELEMENT}.dk1l": DK1L}, {"gate_a": 1.0})
    twice = _orbit(seq_psb, {f"{ELEMENT}.dk1l": 2 * DK1L}, {})
    np.testing.assert_allclose(both, twice, rtol=0, atol=1e-12)


def test_series_knob_needs_the_attribute_fitted_on_its_element(seq_psb: Path) -> None:
    with pytest.raises(ValueError, match="needs that attribute fitted"):
        MadInterface(
            SeriesPSB(ring=3, sequence_file=seq_psb, errors={"quad": {"k1s"}}), create_knobs=True
        )
