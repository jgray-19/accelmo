"""MAD-NG and xtrack build the same knobs from the accelerator's ``knob_group_rules``."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest

from accelmo.backend import get_backend
from accelmo.machine.accelerators import LHC, PSB

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.serial

CASES = {
    "grouped_differential_tilt_acd": {
        "errors": {"quad": {"k1"}, "acd": {"volt"}},
        "misalignments": {"quad": {"tilt"}},
        "group_quadrupoles_by_cell": True,
        "differential_cell_tilt": True,
        "acd_drive_tunes": ((0.16, 0.24),),
    },
    "grouped_tilt": {
        "errors": {"quad": {"k1"}},
        "misalignments": {"quad": {"tilt"}},
        "group_quadrupoles_by_cell": True,
    },
    "bend_k0": {"errors": {"bend": {"k0"}}},
    "grouped_bend_k0": {"errors": {"bend": {"k0"}}, "group_bends_by_cell": True},
}
#: Measured knob counts, per case.
COUNTS = {
    "grouped_differential_tilt_acd": 52,
    "grouped_tilt": 64,
    "bend_k0": 32,
    "grouped_bend_k0": 16,
}
#: 1232 MB grouped per half-cell plus the ungrouped rbends, measured.
LHC_NORMALISED_BEND_KNOBS = 492


@pytest.mark.parametrize("case", list(CASES))
def test_same_knob_names(seq_psb: Path, case: str) -> None:
    names = {}
    for backend in ("madng", "xtrack"):
        accelerator = PSB(
            ring=3, sequence_file=seq_psb, dipole_fshift=False, backend=backend, **CASES[case]
        )
        model = get_backend(backend).open_model(accelerator, magnet_range="$start/$end")
        names[backend] = list(model.knob_names)
        model.close()
    assert len(names["madng"]) == len(set(names["madng"])) == COUNTS[case]
    assert set(names["xtrack"]) == set(names["madng"])


def test_lhc_normalised_bends_same_knobs(seq_b1: Path) -> None:
    """The MB.A/B/C/D bends of a half-cell share one k0 knob."""
    names = {}
    for backend in ("madng", "xtrack"):
        accelerator = LHC(
            beam=1,
            sequence_file=seq_b1,
            errors={"bend": {"k0"}},
            normalise_bends=True,
            dipole_fshift=False,
            backend=backend,
        )
        model = get_backend(backend).open_model(accelerator, magnet_range="$start/$end")
        names[backend] = list(model.knob_names)
        model.close()
    assert len(names["madng"]) == len(set(names["madng"])) == LHC_NORMALISED_BEND_KNOBS
    assert not any(re.match(r"MB\.[ABCD]", name) for name in names["madng"])
    assert set(names["xtrack"]) == set(names["madng"])
