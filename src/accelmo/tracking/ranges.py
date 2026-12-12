"""The BPM ranges a tracking fit tracks between."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from accelmo.fitting.setup import MachineSetup
    from accelmo.tracking.plans import TrackingPlan

LOGGER = logging.getLogger(__name__)


def extract_bpm_range_names(
    all_bpms: list[str],
    start_bpm: str,
    end_bpm: str,
    sdir: int,
) -> list[str]:
    """BPM names from ``start_bpm`` to ``end_bpm`` round the ring, reversed for ``sdir`` -1."""
    if start_bpm not in all_bpms:
        raise ValueError(f"Start BPM '{start_bpm}' not found in BPM list")
    start_pos = all_bpms.index(start_bpm)

    if end_bpm not in all_bpms:
        raise ValueError(f"End BPM '{end_bpm}' not found in BPM list")
    end_pos = all_bpms.index(end_bpm) + 1

    if end_pos <= start_pos:
        # Circular wrapping
        extracted = all_bpms[start_pos:] + all_bpms[:end_pos]
    else:
        extracted = all_bpms[start_pos:end_pos]
    # Reverse for negative direction
    if sdir == -1:
        extracted = extracted[::-1]

    return extracted


def create_bpm_range_specs(
    bpm_start_points: list[str],
    bpm_end_points: list[str],
    use_fixed_bpm: bool,
    fixed_start: str | None = None,
    fixed_end: str | None = None,
) -> list[tuple[str, str, int]]:
    """``(start, end, sdir)`` of every worker range: every pair both ways, or the fixed pairs."""
    if use_fixed_bpm:
        LOGGER.warning(
            "Using fixed BPM pairs for optimisation. This will create fewer, more constrained measurement combinations."
        )
        if fixed_start is None or fixed_end is None:
            raise ValueError("fixed_start and fixed_end must be provided when use_fixed_bpm=True")
        # Forward: start -> fixed_end; Backward: fixed_start -> end
        range_specs = [(s, fixed_end, 1) for s in bpm_start_points] + [
            (fixed_start, e, -1) for e in bpm_end_points
        ]
    else:
        # Cartesian product: every start with every end in both directions
        range_specs = [
            (s, e, sdir) for s in bpm_start_points for e in bpm_end_points for sdir in (1, -1)
        ]

    # MAD tracks "A/A" as the single element A: the worker would observe only its own
    # start point and constrain nothing.
    degenerate = sorted({s for s, e, _ in range_specs if s == e})
    if degenerate:
        raise ValueError(
            f"BPM ranges must not start and end at the same BPM: {degenerate}. "
            "Choose start and end points that differ (with use_fixed_bpm, the fixed start "
            "and end BPMs must also not appear among the end and start points)."
        )
    return range_specs


def bpm_behind(all_bpms: list[str], bpm: str) -> str:
    """Return the BPM immediately behind ``bpm`` in ring order."""
    if bpm not in all_bpms:
        raise ValueError(f"Start BPM '{bpm}' not found in model BPM list")
    return all_bpms[all_bpms.index(bpm) - 1]


def bpm_ahead(all_bpms: list[str], bpm: str) -> str:
    """Return the BPM immediately ahead of ``bpm`` in ring order."""
    if bpm not in all_bpms:
        raise ValueError(f"Start BPM '{bpm}' not found in model BPM list")
    return all_bpms[(all_bpms.index(bpm) + 1) % len(all_bpms)]


def filter_bad_bpms(
    bpm_start_points: list[str],
    bpm_end_points: list[str],
    bad_bpms: list[str] | None,
) -> tuple[list[str], list[str]]:
    """Remove bad BPMs from start and end point lists.

    Args:
        bpm_start_points: List of starting BPM names
        bpm_end_points: List of ending BPM names
        bad_bpms: Optional list of BPM names to remove

    Returns:
        Tuple of (filtered_start_points, filtered_end_points)
    """
    if bad_bpms is None:
        return bpm_start_points, bpm_end_points

    filtered_start = bpm_start_points.copy()
    filtered_end = bpm_end_points.copy()

    for bpm in bad_bpms:
        if bpm in filtered_start:
            filtered_start.remove(bpm)
            LOGGER.warning("Removed bad BPM %s from start points", bpm)
        if bpm in filtered_end:
            filtered_end.remove(bpm)
            LOGGER.warning("Removed bad BPM %s from end points", bpm)

    return filtered_start, filtered_end


@dataclass
class BpmRanges:
    """The start and end points of a tracking fit, restricted to the observed range.

    ``fixed_start``/``fixed_end`` are the fixed BPM window taken from the magnet
    range when ``use_fixed_bpm`` is set and the plan uses one; empty otherwise.
    """

    plan: TrackingPlan
    start_bpms: list[str]
    end_bpms: list[str]
    all_bpms: list[str]
    use_fixed_bpm: bool
    fixed_start: str = ""
    fixed_end: str = ""


def resolve_bpm_ranges(
    machine: MachineSetup,
    plan: TrackingPlan,
    bpm_start_points: list[str],
    bpm_end_points: list[str],
    use_fixed_bpm: bool,
) -> BpmRanges:
    """Drop bad BPMs and those outside the observed range, and set the fixed BPM window."""
    sequence_config = machine.sequence_config
    start_bpms, end_bpms = filter_bad_bpms(
        bpm_start_points, bpm_end_points, sequence_config.bad_bpms
    )
    LOGGER.debug(
        "%s after filtering bad BPMs: start points %s; end points %s",
        type(plan).__name__,
        start_bpms,
        end_bpms,
    )

    # Marker-anchored modes start from markers, not BPMs in the observed range.
    allowed_starts = set(plan.start_points)
    in_range = set(machine.bpms_in_range)
    ranges = BpmRanges(
        plan=plan,
        start_bpms=[b for b in start_bpms if b in in_range or b in allowed_starts],
        end_bpms=[b for b in end_bpms if b in in_range],
        all_bpms=machine.all_bpms,
        use_fixed_bpm=use_fixed_bpm,
    )

    # With use_fixed_bpm the fixed BPM window comes from magnet_range; otherwise
    # it stays empty and ranges come from start_bpms/end_bpms.
    magnet_range = sequence_config.magnet_range
    if use_fixed_bpm:
        ranges.fixed_start, ranges.fixed_end = magnet_range.split("/", 1)
        if ranges.fixed_start not in in_range or ranges.fixed_end not in in_range:
            range_label = (
                "full cycled sequence ($start/$end)"
                if magnet_range == "$start/$end"
                else magnet_range
            )
            LOGGER.warning(
                "Fixed BPMs from range %s not found in model, using first available",
                range_label,
            )
            ranges.fixed_start = ranges.start_bpms[0] if ranges.start_bpms else ranges.fixed_start
            ranges.fixed_end = ranges.end_bpms[0] if ranges.end_bpms else ranges.fixed_end
    return ranges
