"""Fits whose starts are solved from the near BPMs (start_bpms)."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from tests.support.multiturn import DRIVE_TUNES

if TYPE_CHECKING:
    from accelmo.config import TrackingParameters
    from accelmo.tracking.fitter import TrackingFitter

#: BPMs that set the start.
START_BPMS = 8


def solving_starts(fitter: TrackingFitter) -> TrackingParameters:
    """``fitter``'s parameters with its starts solved from the near BPMs."""
    return replace(fitter.parameters, start_bpms=START_BPMS, start_drive_tunes=(DRIVE_TUNES,))
