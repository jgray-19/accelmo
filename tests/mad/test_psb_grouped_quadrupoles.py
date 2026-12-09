"""Native PSB quadrupole grouping creates real shared optimisation knobs."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from accelmo.backend.madng import MadInterface
from accelmo.machine.accelerators import PSB

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.serial


@pytest.mark.slow
def test_grouping_changes_48_gradient_knobs_to_32(seq_psb: Path) -> None:
    counts = []
    positions = []
    for grouped in (False, True):
        interface = MadInterface(
            PSB(
                ring=3,
                sequence_file=seq_psb,
                errors={"quad": {"k1"}},
                group_quadrupoles_by_cell=grouped,
            ),
            create_knobs=True,
        )
        try:
            counts.append(len(interface.knob_names))
            positions.append(dict(zip(interface.knob_names, interface.elem_spos, strict=True)))
        finally:
            interface.close()
    assert counts == [48, 32]
    assert positions[1]["BR.QFOCELL1.dk1l"] == pytest.approx(
        (positions[0]["BR.QFO11.dk1l"] + positions[0]["BR.QFO12.dk1l"]) / 2.0
    )


@pytest.mark.slow
def test_one_grouped_gradient_knob_moves_both_qfo_members(seq_psb: Path) -> None:
    interface = MadInterface(
        PSB(
            ring=3,
            sequence_file=seq_psb,
            errors={"quad": {"k1"}},
            group_quadrupoles_by_cell=True,
        ),
        create_knobs=True,
    )
    try:
        interface.update_knob_values({"BR.QFOCELL1.dk1l": 1.25e-4})
        values = interface.mad.recv_vars(
            "loaded_sequence['BR.QFO11'].dknl[2]",
            "loaded_sequence['BR.QFO12'].dknl[2]",
        )
    finally:
        interface.close()
    assert values == pytest.approx((1.25e-4, 1.25e-4))


@pytest.mark.slow
@pytest.mark.parametrize("attribute", ["dx", "dy", "tilt"])
def test_direct_quadrupole_families_are_grouped_independently(
    seq_psb: Path, attribute: str
) -> None:
    kwargs = {"misalignments": {"quad": {attribute}}}
    interface = MadInterface(
        PSB(
            ring=3,
            sequence_file=seq_psb,
            group_quadrupoles_by_cell=True,
            **kwargs,
        ),
        create_knobs=True,
    )
    try:
        assert len(interface.knob_names) == 32
        assert f"BR.QFOCELL1.{attribute}" in interface.knob_names
    finally:
        interface.close()


@pytest.mark.slow
def test_differential_cell_tilt_knob_rolls_qfo_and_qde_oppositely(seq_psb: Path) -> None:
    interface = MadInterface(
        PSB(
            ring=3,
            sequence_file=seq_psb,
            errors={"quad": {"k1"}},
            misalignments={"quad": {"tilt"}},
            group_quadrupoles_by_cell=True,
            differential_cell_tilt=True,
        ),
        create_knobs=True,
    )
    try:
        tilts = [k for k in interface.knob_names if k.endswith(".tilt")]
        interface.update_knob_values({"BR.QCELL1.tilt": 1e-3})
        values = interface.mad.recv_vars(
            "loaded_sequence['BR.QFO11'].tilt",
            "loaded_sequence['BR.QFO12'].tilt",
            "loaded_sequence['BR.QDE1'].tilt",
            "loaded_sequence['BR.QFO21'].tilt",
        )
    finally:
        interface.close()
    assert len(tilts) == 16
    assert len(interface.knob_names) == 48
    assert values[:3] == pytest.approx((1e-3, 1e-3, -1e-3), abs=1e-15)
    assert abs(values[3]) < 1e-8


@pytest.mark.slow
def test_differential_cell_dy_knob_offsets_qfo_and_qde_oppositely(seq_psb: Path) -> None:
    interface = MadInterface(
        PSB(
            ring=3,
            sequence_file=seq_psb,
            errors={"quad": {"k1"}},
            misalignments={"quad": {"dy"}},
            group_quadrupoles_by_cell=True,
            differential_cell_dy=True,
        ),
        create_knobs=True,
    )
    try:
        dys = [k for k in interface.knob_names if k.endswith(".dy")]
        interface.update_knob_values({"BR.QCELL1.dy": 1e-4})
        values = interface.mad.recv_vars(
            "loaded_sequence['BR.QFO11'].dy",
            "loaded_sequence['BR.QFO12'].dy",
            "loaded_sequence['BR.QDE1'].dy",
            "loaded_sequence['BR.QFO21'].dy",
        )
    finally:
        interface.close()
    assert len(dys) == 16
    assert values[:3] == pytest.approx((1e-4, 1e-4, -1e-4), abs=1e-15)
    assert abs(values[3]) < 1e-12


@pytest.mark.slow
def test_grouped_bend_kick_knob_kicks_both_bends_of_a_cell(seq_psb: Path) -> None:
    interface = MadInterface(
        PSB(ring=3, sequence_file=seq_psb, errors={"bend": {"k0"}}, group_bends_by_cell=True),
        create_knobs=True,
    )
    names = (
        "loaded_sequence['BR.BHZ101'].dknl[1]",
        "loaded_sequence['BR.BHZ102'].dknl[1]",
        "loaded_sequence['BR.BHZ11'].dknl[1]",
    )
    try:
        kicks = [k for k in interface.knob_names if k.endswith(".dk0l")]
        before = interface.mad.recv_vars(*names)
        interface.update_knob_values({"BR.BHZCELL10.dk0l": 1e-3})
        after = interface.mad.recv_vars(*names)
    finally:
        interface.close()
    assert len(kicks) == 16
    assert after[0] - before[0] == pytest.approx(1e-3, abs=1e-12)
    assert after[1] - before[1] == pytest.approx(1e-3, abs=1e-12)
    assert after[2] == before[2]
