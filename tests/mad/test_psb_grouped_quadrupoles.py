"""Native PSB quadrupole grouping creates real shared optimisation knobs."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from accelmo.backend.madng import MadInterface
from accelmo.machine.accelerators import PSB
from accelmo.machine.accelerators.base import KnobGroupRule

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.serial


@pytest.mark.slow
def test_grouping_changes_48_gradient_knobs_to_32(seq_psb: Path) -> None:
    counts = []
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
        finally:
            interface.close()
    assert counts == [48, 32]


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


@pytest.mark.slow
def test_triplet_knob_shifts_both_qfo_and_the_qde_of_a_cell_equally(seq_psb: Path) -> None:
    interface = MadInterface(
        PSB(ring=3, sequence_file=seq_psb, errors={"quad": {"k1"}}, group_triplets_by_cell=True),
        create_knobs=True,
    )
    names = tuple(
        f"loaded_sequence['BR.{magnet}'].dknl[2]" for magnet in ("QFO11", "QFO12", "QDE1", "QFO21")
    )
    try:
        knobs = [k for k in interface.knob_names if k.endswith(".dk1l")]
        before = interface.mad.recv_vars(*names)
        interface.update_knob_values({"BR.QCELL1.dk1l": 1e-3})
        after = interface.mad.recv_vars(*names)
    finally:
        interface.close()
    assert len(knobs) == 16
    changes = [a - b for a, b in zip(after, before, strict=True)]
    assert changes == pytest.approx((1e-3, 1e-3, 1e-3, 0.0), abs=1e-12)


class _WeightedTriplet(PSB):
    """One shared dk1l per cell; the QDE takes -0.5 of it."""

    def knob_group_rules(self):
        k1 = frozenset({"k1"})
        return (
            KnobGroupRule("quadrupole", k1, r"^BR%.QFO(%d+)%d$", "BR.QCELL%1"),
            KnobGroupRule("quadrupole", k1, r"^BR%.QDE(%d+)$", "BR.QCELL%1", -0.5),
        )


@pytest.mark.slow
@pytest.mark.parametrize(("triplets", "gradients"), [(False, 48), (True, 16)])
def test_differential_cell_tilt_without_grouped_qfo_gradients(
    seq_psb: Path, triplets: bool, gradients: int
) -> None:
    interface = MadInterface(
        PSB(
            ring=3,
            sequence_file=seq_psb,
            errors={"quad": {"k1"}},
            misalignments={"quad": {"tilt"}},
            differential_cell_tilt=True,
            group_triplets_by_cell=triplets,
        ),
        create_knobs=True,
    )
    try:
        names = interface.knob_names
        interface.update_knob_values({"BR.QCELL1.tilt": 1e-3})
        values = interface.mad.recv_vars(
            "loaded_sequence['BR.QFO11'].tilt",
            "loaded_sequence['BR.QFO12'].tilt",
            "loaded_sequence['BR.QDE1'].tilt",
            "loaded_sequence['BR.QFO21'].tilt",
        )
    finally:
        interface.close()
    assert len([k for k in names if k.endswith(".tilt")]) == 16
    assert len([k for k in names if k.endswith(".dk1l")]) == gradients
    assert values[:3] == pytest.approx((1e-3, 1e-3, -1e-3), abs=1e-15)
    assert abs(values[3]) < 1e-8


@pytest.mark.slow
def test_group_rule_weight_scales_each_member_of_a_shared_knob(seq_psb: Path) -> None:
    interface = MadInterface(
        _WeightedTriplet(ring=3, sequence_file=seq_psb, errors={"quad": {"k1"}}),
        create_knobs=True,
    )
    names = tuple(
        f"loaded_sequence['BR.{magnet}'].dknl[2]" for magnet in ("QFO11", "QFO12", "QDE1", "QFO21")
    )
    try:
        before = interface.mad.recv_vars(*names)
        interface.update_knob_values({"BR.QCELL1.dk1l": 1e-3})
        after = interface.mad.recv_vars(*names)
    finally:
        interface.close()
    changes = [a - b for a, b in zip(after, before, strict=True)]
    assert changes == pytest.approx((1e-3, 1e-3, -0.5e-3, 0.0), abs=1e-12)
