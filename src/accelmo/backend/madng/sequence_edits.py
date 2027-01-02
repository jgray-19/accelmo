"""Edits MAD-NG makes to the loaded sequence before it is used: the b2 errors and the cycle marker."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from accelmo.machine.b2_errors import check_b2_elements, read_b2_errors, read_skew_errors

if TYPE_CHECKING:
    from pathlib import Path

    from accelmo.machine.machine_state import MachineState

    from .session import MadInterface

LOGGER = logging.getLogger(__name__)


def ensure_cycleable_start_element(
    iface: MadInterface,
    start_bpm: str,
    observed_bpms: list[str],
) -> None:
    """Replace a non-BPM start element with a same-name marker for MAD cycling."""
    if start_bpm in observed_bpms:
        return
    iface.mad.send(f"""
correct_elm = MADX['{start_bpm}']
local new_elm = MAD.element.marker ('{start_bpm}') {{ at=loaded_sequence:upos(correct_elm) }}
local replaced = loaded_sequence:replace({{new_elm}}, '{start_bpm}')
MADX['{start_bpm}'] = new_elm
{iface.py_name}:send(replaced and #replaced or 0)
correct_elm = nil
    """)
    if iface.mad.recv() != 1:
        raise ValueError(f"Failed to replace start element {start_bpm} with a marker")
    LOGGER.debug("Replaced non-BPM start element with cycle marker: %s", start_bpm)


def apply_b2_errors_to_sequence(
    mad, py_name: str, b2_errors: Path | None, machine_state: MachineState | None
) -> None:
    """Add each K1L of the table to ``knl[2]`` and each K1SL to ``ksl[2]`` of its element in ``loaded_sequence``."""
    if b2_errors is None:
        return
    b2_table = read_b2_errors(b2_errors, machine_state)
    for attribute, gradients in (("knl", b2_table), ("ksl", read_skew_errors(b2_errors))):
        if not gradients:
            continue
        mad.send(
            f"""
local gradients = {py_name}:recv()
local missing = {{}}
for name, value in pairs(gradients) do
    local element = loaded_sequence[name]
    if element == nil then
        table.insert(missing, name)
    elseif value ~= 0 then
        local old = element.{attribute} or {{}}
        -- A fresh table: the old one may be inherited from the shared parent class.
        local new = {{old[1] or 0.0, old[2] or 0.0, table.unpack(old, 3)}}
        new[2] = new[2] + value
        element.{attribute} = new
    end
end
{py_name}:send(missing, true)
"""
        )
        mad.send(gradients)
        check_b2_elements(mad.recv(), b2_errors)
    LOGGER.debug("Applied %d b2 dipole error entries from %s", len(b2_table), b2_errors)
