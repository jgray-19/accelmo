"""``plan_knobs`` applies the accelerator's knob rules: shared names, signs and refusals."""

from __future__ import annotations

from typing import TYPE_CHECKING

from accelmo.machine.accelerators import PSB
from accelmo.machine.knobs import Element, plan_knobs

if TYPE_CHECKING:
    from pathlib import Path

QUADS = ("BR.QFO111", "BR.QFO112", "BR.QDE11")


def _members(accelerator: PSB) -> dict[tuple[str, str], tuple[str, float]]:
    elements = [Element(name, "quadrupole", frozenset({"k1"})) for name in QUADS]
    plan = plan_knobs(accelerator, elements)
    return {(m.element, m.attribute): (m.knob, m.weight) for m in plan.members}


def test_differential_cell_tilt_shares_one_knob_with_opposite_signs(seq_psb: Path) -> None:
    accelerator = PSB(
        ring=3,
        sequence_file=seq_psb,
        misalignments={"quad": {"tilt"}},
        group_quadrupoles_by_cell=True,
        differential_cell_tilt=True,
    )
    members = _members(accelerator)
    assert members[("BR.QFO111", "tilt")] == ("BR.QCELL11.tilt", 1.0)
    assert members[("BR.QFO112", "tilt")] == ("BR.QCELL11.tilt", 1.0)
    assert members[("BR.QDE11", "tilt")] == ("BR.QCELL11.tilt", -1.0)


def test_cell_grouped_k1_pairs_the_qfo_halves_and_leaves_qde_alone(seq_psb: Path) -> None:
    accelerator = PSB(
        ring=3,
        sequence_file=seq_psb,
        errors={"quad": {"k1"}},
        group_quadrupoles_by_cell=True,
    )
    members = _members(accelerator)
    assert members[("BR.QFO111", "k1")][0] == members[("BR.QFO112", "k1")][0]
    assert members[("BR.QFO111", "k1")][1] == 1.0
    assert members[("BR.QDE11", "k1")][0] != members[("BR.QFO111", "k1")][0]
    assert members[("BR.QDE11", "k1")][1] == 1.0


def test_ungrouped_quadrupoles_keep_their_own_knobs(seq_psb: Path) -> None:
    accelerator = PSB(ring=3, sequence_file=seq_psb, misalignments={"quad": {"tilt"}})
    members = _members(accelerator)
    assert len({knob for knob, _ in members.values()}) == len(QUADS)
    assert all(sign == 1.0 for _, sign in members.values())


def test_k1_stays_unsigned_with_differential_tilt(seq_psb: Path) -> None:
    accelerator = PSB(
        ring=3,
        sequence_file=seq_psb,
        errors={"quad": {"k1"}},
        group_quadrupoles_by_cell=True,
        differential_cell_tilt=True,
    )
    elements = [Element(name, "quadrupole", frozenset({"k1"})) for name in QUADS]
    assert all(m.weight == 1.0 for m in plan_knobs(accelerator, elements).members)
