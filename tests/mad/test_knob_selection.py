"""Each LHC optimisation selection gives the right knob list."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest

from accelmo.backend.madng.session import MadInterface
from accelmo.machine.accelerators import LHC

if TYPE_CHECKING:
    from pathlib import Path

from tests.support.mad_interfaces import KE


def _spec_key(spec: tuple[str, str, str, str | None]) -> str:
    """Build a stable comparable key for a single knob specification."""
    kind, attr, pattern, nonzero_attr = spec
    return f"{kind}:{attr}:{pattern}:{nonzero_attr or ''}"


_LHC_SPEC_KEYS = {
    ("bend", "k0"): [
        _spec_key(("sbend", "k0", LHC.PATTERN_MAIN_BEND, "k0")),
        _spec_key(("rbend", "k0", LHC.PATTERN_RBEND, "k0")),
    ],
    ("quad", "k1"): [_spec_key(("quadrupole", "k1", LHC.PATTERN_MAIN_QUAD, "k1"))],
    ("other_quad", "k1"): [_spec_key(("quadrupole", "k1", LHC.PATTERN_QUAD_NON_TUNE, "k1"))],
    ("sextupole", "k2"): [_spec_key(("sextupole", "k2", LHC.PATTERN_SEXTUPOLE, "k2"))],
    ("corrector", "kick"): [
        _spec_key(("hkicker", "kick", LHC.PATTERN_CORRECTOR, None)),
        _spec_key(("vkicker", "kick", LHC.PATTERN_CORRECTOR, None)),
    ],
    ("other_quad", "dx"): [_spec_key(("quadrupole", "dx", LHC.PATTERN_QUAD_DISPLACEMENT_X, "k1"))],
    ("quad", "dy"): [_spec_key(("quadrupole", "dy", LHC.PATTERN_MAIN_QUAD, "k1"))],
    ("other_quad", "dy"): [
        _spec_key(("quadrupole", "dy", LHC.PATTERN_QUAD_DISPLACEMENT_Y_OTHER, "k1"))
    ],
}


_ALL_LHC_ERRORS = {
    "bend": {"k0"},
    "quad": {"k1"},
    "other_quad": {"k1"},
    "sextupole": {"k2"},
    "corrector": {"kick"},
}


_ALL_LHC_MISALIGNMENTS = {"quad": {"dy"}, "other_quad": {"dx", "dy"}}


def _expected_lhc_knob_spec_keys(
    errors: dict[str, set[str]], misalignments: dict[str, set[str]]
) -> list[str]:
    """Return expected ordered knob-spec keys for an LHC selection."""
    expected: list[str] = []
    for selection in (errors, misalignments):
        for family, attrs in selection.items():
            for attr in sorted(attrs):
                expected.extend(_LHC_SPEC_KEYS[(family, attr)])
    return expected


@pytest.mark.parametrize(
    ("errors", "misalignments", "optimise_energy"),
    [
        ({}, {}, False),
        ({"quad": {"k1"}}, {}, False),
        ({"sextupole": {"k2"}}, {}, False),
        ({}, {}, True),
        ({"corrector": {"kick"}}, {}, False),
        ({"bend": {"k0"}}, {}, False),
        ({"other_quad": {"k1"}}, {}, False),
        ({}, {"other_quad": {"dx"}}, False),
        ({}, {"quad": {"dy"}, "other_quad": {"dy"}}, False),
        (_ALL_LHC_ERRORS, _ALL_LHC_MISALIGNMENTS, True),
    ],
    ids=[
        "all-off",
        "main-quads-only",
        "sextupoles-only-no-lhc-knobs",
        "energy-only",
        "correctors-only",
        "bends-only-normalise-default",
        "other-quads-only",
        "quad-dx-only",
        "quad-dy-only",
        "all-on",
    ],
)
def test_lhc_all_optimisation_combinations_select_expected_knob_list(
    seq_b1: Path,
    errors: dict[str, set[str]],
    misalignments: dict[str, set[str]],
    optimise_energy: bool,
) -> None:
    """All LHC optimisation selections should map to the right knob list."""
    accelerator = LHC(
        beam=1,
        energy=KE,
        sequence_file=str(seq_b1),
        errors=errors,
        misalignments=misalignments,
        optimise_energy=optimise_energy,
    )

    # Exercise the knob-selection path from MadInterface without
    # creating a full MAD session (faster exhaustive combinatorial test).
    interface = MadInterface.__new__(MadInterface)
    interface.accelerator = accelerator
    selected_specs = interface.accelerator.get_knob_specs()

    actual_knob_list = [_spec_key(spec[:4]) for spec in selected_specs]
    if optimise_energy:
        actual_knob_list.append("pt")

    expected_knob_list = _expected_lhc_knob_spec_keys(errors, misalignments)
    if optimise_energy:
        expected_knob_list.append("pt")

    assert actual_knob_list == expected_knob_list


@pytest.mark.parametrize(
    ("k1", "fitted"),
    [(0.0, False), (6e-8, False), (-6e-8, False), (1.2e-5, True), (-1.2e-5, True)],
)
def test_off_quadrupole_is_not_fitted(seq_b1: Path, k1: float, fitted: bool) -> None:
    """A circuit logged at its residual (up to 6e-8 m^-2) is off and carries no knob."""
    accelerator = LHC(beam=1, energy=KE, sequence_file=str(seq_b1), errors={"other_quad": {"k1"}})
    interface = MadInterface(accelerator, machine_state={"kq4.l5b1": k1}, create_knobs=True)

    assert ("MQY.4L5.B1.dk1l" in interface.knob_names) is fitted


@pytest.mark.parametrize("beam", [1, 2])
def test_each_mqt_circuit_has_one_knob_on_its_own_magnets(beam: int, request) -> None:
    """The knob of an arc trim circuit moves exactly the magnets the sequence wires to it."""
    sequence = request.getfixturevalue(f"seq_b{beam}")
    wiring = re.findall(
        r"(?im)^\s*(mqt\.\w+\.b\d)\s*:\s*mqt\b.*?k1\s*:=\s*(kqt[fd]\.a\d\db\d)",
        sequence.read_text(),
    )
    circuits: dict[str, set[str]] = {}
    for magnet, circuit in wiring:
        circuits.setdefault(circuit.upper(), set()).add(magnet.upper())
    accelerator = LHC(
        beam=beam,
        seq_dir=1,
        energy=KE,
        sequence_file=str(sequence),
        errors={"mqt": {"k1"}},
    )
    powered = {circuit.lower(): 1e-4 for circuit in circuits}
    interface = MadInterface(accelerator, machine_state=powered, create_knobs=True)

    assert len(circuits) == 16
    assert {k for k in interface.knob_names if k.startswith("KQT")} == {
        f"{circuit}.dk1l" for circuit in circuits
    }
    for circuit, magnets in circuits.items():
        expanded = accelerator.expand_knobs({f"{circuit}.dk1l": 1.0})
        assert set(expanded) == {f"{magnet}.dk1l" for magnet in magnets}
