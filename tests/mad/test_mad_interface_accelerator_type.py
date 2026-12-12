"""MadInterface refuses a pymadng-utils accelerator, which has no fit configuration."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pymadng_utils.accelerators as machine_accelerators
import pytest

from accelmo.backend.madng.session import MadInterface

if TYPE_CHECKING:
    from pathlib import Path


def test_pymadng_utils_accelerator_is_refused(seq_psb: Path) -> None:
    with pytest.raises(TypeError, match="pymadng_utils.*PSB"):
        MadInterface(machine_accelerators.PSB(sequence_file=seq_psb, ring=3))
