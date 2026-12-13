"""Each LHC optimisation selection gives the right knob list."""

from __future__ import annotations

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
        kinetic_energy=KE,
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
