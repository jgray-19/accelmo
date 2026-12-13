"""Which measurement files are held out for the validation loss, and which turns train."""

from __future__ import annotations

from typing import TYPE_CHECKING

from accelmo.machine.machine_state import resolve_machine_state
from accelmo.tracking.dispatch.turn_planner import group_turns_by_file

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Sequence

    from accelmo.tracking.config.models import MeasurementDetails


def measurement_setting(details: MeasurementDetails) -> Hashable:
    """What the machine was set to: files with equal settings are repeats of one measurement."""
    state = resolve_machine_state(details.machine_state) if details.machine_state else {}
    return details.machine_deltap, tuple(sorted(state.items())), details.b2_errors


def held_out_indices(settings: Sequence[Hashable], fraction: float) -> set[int]:
    """Indices of the first ``fraction`` of the files of each setting.

    A setting with several files holds out at least one and trains at least one; a setting
    with a single file trains on it.
    """
    by_setting: dict[Hashable, list[int]] = {}
    for index, setting in enumerate(settings):
        by_setting.setdefault(setting, []).append(index)
    held: set[int] = set()
    if fraction > 0:
        for files in by_setting.values():
            held.update(files[: min(max(1, round(fraction * len(files))), len(files) - 1)])
    return held


def sample_turns(
    turns: list[int],
    file_map: dict[int, int],
    fraction: float,
    shuffle: Callable[[list[int]], None],
) -> list[int]:
    """``fraction`` of each file's turns, at least one per file."""
    if fraction >= 1.0:
        return sorted(turns)
    kept: list[int] = []
    for _, group in sorted(group_turns_by_file(turns, file_map).items()):
        shuffle(group)
        kept.extend(group[: max(1, round(fraction * len(group)))])
    return sorted(kept)
