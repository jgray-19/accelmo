"""One AC-dipole tracking of the model line with a set of knobs."""

from __future__ import annotations

from typing import TYPE_CHECKING

from accelmo.backend.xtrack.model import XtrackModel
from accelmo.machine.patterns import lua_to_regex

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    import pandas as pd

    from accelmo.analysis.acd_optics import AcdDrive
    from accelmo.machine.accelerators import Accelerator


def track_acd(
    accelerator: Accelerator,
    machine_state: Mapping[str, float],
    knobs: Mapping[str, float],
    drive: AcdDrive,
    b2_errors: Path | None = None,
) -> pd.DataFrame:
    """Flat-top ``name/turn/x/y`` at the BPMs with the AC dipole driving."""
    from xtrack_tools.acd import run_ac_dipole_tracking
    from xtrack_tools.monitors import process_tracking_data

    model = XtrackModel(accelerator, machine_state=dict(machine_state), b2_errors=b2_errors)
    unknown = sorted(set(knobs) - set(model.knob_names))
    if unknown:
        raise ValueError(f"knobs the accelerator does not have: {unknown}")
    model.set_knob_values(knobs)
    monitored = run_ac_dipole_tracking(
        line=model.line,
        acd_marker=accelerator.ac_dipole_name.lower(),
        sequence_name=accelerator.seq_name,
        tws=model.line.twiss(method="4d"),
        ramp_turns=drive.ramp_turns,
        flattop_turns=drive.flattop_turns,
        driven_tunes=list(drive.driven_tunes),
        bpm_pattern=f"(?i){lua_to_regex(accelerator.bpm_pattern).pattern}",
        horizontal_excitation=drive.horizontal_excitation,
        vertical_excitation=drive.vertical_excitation,
    )
    return process_tracking_data(
        monitored,
        ramp_turns=drive.ramp_turns,
        flattop_turns=drive.flattop_turns,
        add_variance_columns=False,
    )
