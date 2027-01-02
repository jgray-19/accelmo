"""LHC gradient errors (dipole b2 and a2): fixed K1L and K1SL offsets per element, applied by each backend to its base strength."""

from __future__ import annotations

from typing import TYPE_CHECKING

import tfs

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from accelmo.machine.machine_state import MachineState


def read_b2_errors(path: Path, machine_state: MachineState | None) -> dict[str, float]:
    """Element name to K1L from an OMC3-style ``.errors`` table; b2 errors need a machine state."""
    if machine_state is None:
        raise ValueError(
            "The tune knobs in the machine state are designed to compensate for the known b2 errors."
            "Therefore it makes no sense to apply b2 errors without also applying a machine state."
        )
    table = tfs.read(path, index="NAME")
    return {str(name): float(value) for name, value in table["K1L"].items()}  # ty: ignore[missing-attribute]


def read_skew_errors(path: Path) -> dict[str, float]:
    """Element name to K1SL from the same table, without the zeros."""
    table = tfs.read(path, index="NAME")
    if "K1SL" not in table:
        return {}
    return {str(name): float(value) for name, value in table["K1SL"].items() if value != 0}  # ty: ignore[missing-attribute]


def check_b2_elements(missing: Iterable[str], path: Path) -> None:
    """Raise if the table names elements that the model does not contain."""
    missing = sorted(missing)
    if missing:
        raise ValueError(
            f"B2 error table {path} contains elements not in the sequence: {missing[:8]}"
        )
