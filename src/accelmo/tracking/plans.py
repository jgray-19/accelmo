"""Tracking-mode planning for arc-by-arc, kicker- and AC-dipole-excited runs.

This module owns everything mode-specific about a training run: one
:class:`TrackingPlan` per mode fixes the simulation-config entries and start points
that are not free choices for the mode, and expands BPM points into worker ranges.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from accelmo.tracking.ranges import (
    bpm_ahead,
    bpm_behind,
    create_bpm_range_specs,
    extract_bpm_range_names,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from accelmo.config import TrackingDataConfig
    from accelmo.tracking.ranges import BpmRanges


def _boundary_turns_for_track(track_turns: list, margin: int) -> list:
    """Return the boundary turns (first/last ``margin`` entries) for one track."""
    if len(track_turns) <= 2 * margin:
        return track_turns
    return track_turns[:margin] + track_turns[-margin:]


def _window_starts(
    bunch_turns_by_file: dict[int, dict[int, list[int]]], window: int
) -> tuple[dict[int, set[int]], list[int]]:
    """Start turns ``first, first + window, ...`` of every file whose track fits in the file.

    One bunch per file: the AC-kicker phase is counted from the file's first turn.
    """
    starts = []
    for file_idx, bunches in bunch_turns_by_file.items():
        if len(bunches) != 1:
            raise ValueError(
                f"File {file_idx} has {len(bunches)} bunches; ACD multi-turn needs one"
            )
        (turns,) = bunches.values()
        starts.extend(range(min(turns), max(turns) - window + 1, window))
    return {file_idx: set() for file_idx in bunch_turns_by_file}, sorted(starts)


def _first_turn_per_bunch(
    bunch_turns_by_file: dict[int, dict[int, list[int]]],
) -> tuple[dict[int, set[int]], list[int]]:
    """One track per bunch, seeded from its first turn; no boundary turns."""
    boundary_turns_by_file = {file_idx: set() for file_idx in bunch_turns_by_file}
    start_turns = [
        min(bunch_turns)
        for bunches in bunch_turns_by_file.values()
        for bunch_turns in bunches.values()
    ]
    return boundary_turns_by_file, sorted(start_turns)


@dataclass(frozen=True)
class WorkerRangeSpec:
    """Logical BPM range assigned to a worker."""

    start_bpm: str
    end_bpm: str
    sdir: int

    @property
    def init_bpm(self) -> str:
        """Return the BPM used to initialise tracking for this direction."""
        return self.start_bpm if self.sdir > 0 else self.end_bpm


class TrackingPlan:
    """Mode-specific tracking policy.

    Subclasses override the class-level flags and the range-planning hooks below.
    """

    #: Whether ranges start at markers (``start_points``) rather than at chosen BPMs.
    marker_anchored: ClassVar[bool] = True

    enable_validation: ClassVar[bool] = True
    #: Turns tracked from each start; an arc range is one turn.
    turns_per_track: ClassVar[int] = 1
    tracking_anchor_mode: ClassVar[str | None] = None

    @property
    def init_marker(self) -> str | None:
        """Element supplying tracking initial conditions instead of a range BPM."""
        return None

    @property
    def cycle_marker(self) -> str | None:
        """Optional unobserved element used only for sequence cycling."""
        return None

    @property
    def extra_markers(self) -> tuple[str, ...]:
        """Non-BPM markers that must be kept in measurement data."""
        return ()

    @property
    def start_points(self) -> tuple[str, ...]:
        """Fixed tracking start points of marker-anchored modes."""
        return ()

    @property
    def range_points(self) -> tuple[tuple[str, ...], tuple[str, ...], bool]:
        """Start points, end points and whether each pairs with one fixed BPM."""
        return self.start_points, (), False

    @property
    def first_bpm_fallback(self) -> str | None:
        """Per-file fallback for the BPM the measurement turns are recorded from."""
        return None

    @property
    def splits_batches(self) -> bool:
        """Whether a worker's turns can be tracked in several batches."""
        return True

    def configure(self, tracking_data: TrackingDataConfig) -> TrackingDataConfig:
        """``tracking_data`` with the entries this mode fixes; a mode without batches fixes 1."""
        return (
            tracking_data
            if self.splits_batches
            else dataclasses.replace(tracking_data, num_batches=1)
        )

    @property
    def tracking_anchor_sources(self) -> tuple[str, ...]:
        """Elements the model prepares for marker-anchored tracking."""
        return self.extra_markers

    def initial_condition_marker(self, range_spec: WorkerRangeSpec) -> str | None:
        """Return the measured marker used for a worker's initial coordinates."""
        del range_spec
        return self.init_marker

    def init_turn_shift(self, range_spec: WorkerRangeSpec) -> int:
        """Turns from a planned start turn to the turn a worker reads its start coordinates at."""
        del range_spec
        return 0

    def closure_marker(self, range_spec: WorkerRangeSpec) -> str | None:
        """Element whose first-pass state a worker returns for the start closure; none here."""
        del range_spec
        return None

    @property
    def closure(self) -> bool:
        """Whether the fitted starts of paired forward/backward tracks are tied (start closure)."""
        return False

    def observed_bpms(self, bpms_in_range: list[str], all_bpms: list[str]) -> list[str]:
        """Return the BPMs compared against measurements."""
        return bpms_in_range

    def select_available_turns(
        self,
        *,
        bunch_turns_by_file: dict[int, dict[int, list[int]]],
        available_turns: list[int],
    ) -> tuple[dict[int, set[int]], list[int]]:
        """Return boundary turns and the filtered list of usable start turns.

        A start turn is unusable when the multi-turn track it seeds would cross a
        bunch boundary. Each bunch's first/last turns are therefore removed, using
        the per-file ``bunch_number`` grouping read from the measurement data.
        """
        margin = self.turns_per_track
        turns_to_remove = set()
        boundary_turns_by_file: dict[int, set[int]] = {}

        for file_idx, bunches in bunch_turns_by_file.items():
            for bunch_turns in bunches.values():
                boundary_turns = _boundary_turns_for_track(sorted(bunch_turns), margin)
                boundary_turns_by_file.setdefault(file_idx, set()).update(boundary_turns)
                turns_to_remove.update(boundary_turns)

        return boundary_turns_by_file, [t for t in available_turns if t not in turns_to_remove]

    def build_range_specs(self, ctx: BpmRanges) -> list[WorkerRangeSpec]:
        """Return the worker range specs for this plan."""
        raise NotImplementedError

    def get_range_bpm_names(
        self,
        *,
        all_bpms: list[str],
        start_bpm: str,
        end_bpm: str,
        sdir: int,
        bad_bpms: list[str] | None,
    ) -> list[str]:
        """Return the BPMs in one logical observation range."""
        bpm_names = extract_bpm_range_names(all_bpms, start_bpm, end_bpm, sdir)
        excluded = set(bad_bpms or [])
        return [bpm for bpm in bpm_names if bpm not in excluded]


@dataclass(frozen=True)
class ArcByArcTrackingPlan(TrackingPlan):
    """Forward and backward over ranges between chosen BPMs, one turn each.

    With ``use_fixed_bpm`` every start pairs with one fixed end and every end with one fixed
    start, from ``magnet_range``; without it every start pairs with every end in both
    directions (many more, more correlated ranges).
    """

    bpm_start_points: Sequence[str]
    bpm_end_points: Sequence[str]
    use_fixed_bpm: bool = True

    marker_anchored = False

    def __post_init__(self) -> None:
        for name in ("bpm_start_points", "bpm_end_points"):
            points = tuple(getattr(self, name))
            if not points:
                raise ValueError(f"Arc-by-arc tracking requires {name}.")
            object.__setattr__(self, name, points)

    @property
    def range_points(self) -> tuple[tuple[str, ...], tuple[str, ...], bool]:
        """The chosen BPMs."""
        return self.bpm_start_points, self.bpm_end_points, self.use_fixed_bpm

    def build_range_specs(self, ctx: BpmRanges) -> list[WorkerRangeSpec]:
        """The ranges between the start and end BPMs."""
        return [
            WorkerRangeSpec(start_bpm, end_bpm, sdir)
            for start_bpm, end_bpm, sdir in create_bpm_range_specs(
                ctx.start_bpms, ctx.end_bpms, ctx.use_fixed_bpm, ctx.fixed_start, ctx.fixed_end
            )
        ]


@dataclass(frozen=True)
class KickerTrackingPlan(TrackingPlan):
    """Forward-only tracking starting from a kicker initial-condition marker.

    The measured kicker marker supplies the initial coordinates, while the MAD
    sequence is cycled to an unobserved centre marker so the observed BPM order
    begins just after the kicker; only real BPMs are compared.
    """

    kicker_name: str
    #: Turns tracked from the kicker.
    turns_per_track: int

    enable_validation = False
    tracking_anchor_mode = "kicker"

    def __post_init__(self) -> None:
        if self.turns_per_track < 1:
            raise ValueError("turns_per_track must be >= 1")

    @property
    def splits_batches(self) -> bool:
        """One batch: each bunch gives a single track, so batches cannot split the turns."""
        return False

    @property
    def start_points(self) -> tuple[str, ...]:
        """The kicker marker."""
        return (self.kicker_name,)

    @property
    def first_bpm_fallback(self) -> str:
        """Kicker files are recorded from the kicker marker."""
        return self.kicker_name

    @property
    def init_marker(self) -> str:
        """The kicker marker."""
        return self.kicker_name

    @property
    def extra_markers(self) -> tuple[str, ...]:
        """The kicker marker."""
        return (self.kicker_name,)

    @property
    def cycle_marker(self) -> str:
        """Marker at the kicker centre."""
        return f"{self.kicker_name}_centre"

    def observed_bpms(self, bpms_in_range: list[str], all_bpms: list[str]) -> list[str]:
        """Every BPM."""
        return all_bpms

    def select_available_turns(
        self,
        *,
        bunch_turns_by_file: dict[int, dict[int, list[int]]],
        available_turns: list[int],
    ) -> tuple[dict[int, set[int]], list[int]]:
        """Each bunch contributes exactly one track, seeded from its first turn."""
        return _first_turn_per_bunch(bunch_turns_by_file)

    def build_range_specs(self, ctx: BpmRanges) -> list[WorkerRangeSpec]:
        """One forward range from the first BPM round the ring."""
        start = ctx.all_bpms[0]
        return [WorkerRangeSpec(start, bpm_behind(ctx.all_bpms, start), sdir=1)]


@dataclass(frozen=True)
class _AcdPlan(TrackingPlan):
    """Shared AC-dipole marker naming and MAD preparation mode."""

    acd_name: str

    tracking_anchor_mode = "acd"

    @property
    def acd_after(self) -> str:
        return f"{self.acd_name}_after"

    @property
    def acd_before(self) -> str:
        return f"{self.acd_name}_before"

    @property
    def extra_markers(self) -> tuple[str, ...]:
        """The ``after`` and ``before`` markers."""
        return (self.acd_after, self.acd_before)

    def get_range_bpm_names(
        self,
        *,
        all_bpms: list[str],
        start_bpm: str,
        end_bpm: str,
        sdir: int,
        bad_bpms: list[str] | None,
    ) -> list[str]:
        """Observe physical BPMs only; the AC-dipole markers are never compared."""
        return super().get_range_bpm_names(
            all_bpms=all_bpms,
            start_bpm=start_bpm,
            end_bpm=end_bpm,
            sdir=sdir,
            bad_bpms=[*(bad_bpms or []), self.acd_after, self.acd_before],
        )


@dataclass(frozen=True)
class ACDTrackingPlan(_AcdPlan):
    """Bidirectional tracking initialised at AC-dipole markers."""

    @property
    def start_points(self) -> tuple[str, ...]:
        """The ``after`` and ``before`` markers."""
        return (self.acd_after, self.acd_before)

    def observed_bpms(self, bpms_in_range: list[str], all_bpms: list[str]) -> list[str]:
        """Every BPM."""
        return all_bpms

    def build_range_specs(self, ctx: BpmRanges) -> list[WorkerRangeSpec]:
        """Forward from ``after`` and backward from ``before``."""
        return [
            WorkerRangeSpec(start_bpm=self.acd_after, end_bpm=self.acd_before, sdir=sdir)
            for sdir in (1, -1)
        ]

    def initial_condition_marker(self, range_spec: WorkerRangeSpec) -> str:
        """Initialise each direction from the marker at its tracking start."""
        return range_spec.init_bpm


@dataclass(frozen=True)
class ACDMultiTurnTrackingPlan(_AcdPlan):
    """Multi-turn tracking from the AC-dipole markers through the AC kickers.

    Each file is cut into back-to-back windows of ``turns_per_track`` turns: one starts at the
    file's first turn and a new one every ``turns_per_track`` turns. Each window is tracked
    forward from the measured before-marker at its start turn and, with ``track_backward``,
    backward from the measured after-marker ``turns_per_track`` turns later; both cover the
    same BPM readings. The two fitted starts of a window are tied by the closure: the forward
    track's end matches the backward track at ``before`` on its first pass, and the backward
    track's end matches the forward track at ``after`` on its first pass, each weighted by the
    reconstructed variance at that marker and turn. The kick comes from
    the model AC kickers ``AC_KICKERS`` (``acd_drive_tunes``).
    """

    #: Turns tracked from each start, and the spacing of the starts.
    turns_per_track: int
    #: Also track every window backward, its start tied to the forward one by the closure.
    track_backward: bool = False

    enable_validation = False

    def __post_init__(self) -> None:
        if self.turns_per_track < 1:
            raise ValueError("turns_per_track must be >= 1")

    @property
    def splits_batches(self) -> bool:
        """One batch: each worker holds one track (its own AC-kicker phase)."""
        return False

    @property
    def start_points(self) -> tuple[str, ...]:
        """The track starts."""
        return (self.acd_before, self.acd_after) if self.track_backward else (self.acd_before,)

    def closure_marker(self, range_spec: WorkerRangeSpec) -> str | None:
        """``after`` forward, ``before`` backward: where the other direction's track ends."""
        if not self.track_backward:
            return None
        return self.acd_after if range_spec.sdir > 0 else self.acd_before

    @property
    def closure(self) -> bool:
        """``track_backward``."""
        return self.track_backward

    @property
    def init_marker(self) -> str:
        """The forward start, the ``before`` marker."""
        return self.acd_before

    def initial_condition_marker(self, range_spec: WorkerRangeSpec) -> str:
        """``before`` forward, ``after`` backward."""
        return range_spec.init_bpm

    def init_turn_shift(self, range_spec: WorkerRangeSpec) -> int:
        """A backward track starts at its window's end, ``turns_per_track`` turns on."""
        return 0 if range_spec.sdir > 0 else self.turns_per_track

    def select_available_turns(
        self,
        *,
        bunch_turns_by_file: dict[int, dict[int, list[int]]],
        available_turns: list[int],
    ) -> tuple[dict[int, set[int]], list[int]]:
        """Start turns every ``turns_per_track`` turns of each file."""
        return _window_starts(bunch_turns_by_file, self.turns_per_track)

    def build_range_specs(self, ctx: BpmRanges) -> list[WorkerRangeSpec]:
        """Forward from ``before`` round the ring; backward from ``after`` when asked."""
        specs = [WorkerRangeSpec(self.acd_before, bpm_behind(ctx.all_bpms, self.acd_before), 1)]
        if self.track_backward:
            specs.append(
                WorkerRangeSpec(bpm_ahead(ctx.all_bpms, self.acd_after), self.acd_after, -1)
            )
        return specs


@dataclass(frozen=True)
class ACDArcByArcTrackingPlan(ArcByArcTrackingPlan, _AcdPlan):
    """Arc-by-arc tracking of AC-dipole data over ordinary BPM ranges.

    Unlike :class:`ACDTrackingPlan` (which tracks bidirectionally from the AC-dipole
    ``before``/``after`` markers), this plan tracks the ranges between ``bpm_start_points``
    and ``bpm_end_points``. The exciter is a driven, turn-varying
    element, so a range that crosses it would compare BPMs on opposite sides of a kick
    the free-oscillation model cannot reproduce.

    Rather than drop such a range, this plan **reroutes** it: two BPMs are joined by two
    arcs around the ring, and only one contains the AC dipole, so a crossing pair keeps
    ``start`` and ``end`` connected via the complementary long-way-round arc (in both
    tracking directions).

    The ``before``/``after`` monitors are installed (``tracking_anchor_mode`` == ``"acd"``)
    only so they appear in ``all_bpms`` and mark the exciter's ring position for the
    crossing test; they are not observed against the measurement.
    """

    extra_markers = ()

    def observed_bpms(self, bpms_in_range: list[str], all_bpms: list[str]) -> list[str]:
        """BPMs in the range, without the AC-dipole markers."""
        markers = {self.acd_after, self.acd_before}
        return [bpm for bpm in bpms_in_range if bpm not in markers]

    def _range_crosses_acd(self, all_bpms: list[str], start_bpm: str, end_bpm: str) -> bool:
        """Return whether the forward span ``start_bpm`` -> ``end_bpm`` straddles the exciter.

        The ``before``/``after`` monitors sit adjacent in ring order, bracketing the AC
        dipole, so a contiguous forward span crosses the exciter exactly when it contains
        both of them.
        """
        if self.acd_before not in all_bpms or self.acd_after not in all_bpms:
            return False
        span = extract_bpm_range_names(all_bpms, start_bpm, end_bpm, 1)
        return self.acd_before in span and self.acd_after in span

    def _reroute_pair(self, all_bpms: list[str], start_bpm: str, end_bpm: str) -> tuple[str, str]:
        """Return the (start, end) whose forward span avoids the AC dipole.

        If the natural ``start`` -> ``end`` arc crosses the exciter, swap the endpoints so
        the range follows the complementary long-way-round arc instead. The AC dipole lies
        in exactly one of the two arcs joining a pair, so the swapped span never crosses.
        """
        if self._range_crosses_acd(all_bpms, start_bpm, end_bpm):
            return end_bpm, start_bpm
        return start_bpm, end_bpm

    def build_range_specs(self, ctx: BpmRanges) -> list[WorkerRangeSpec]:
        """Arc ranges, rerouted round the ring when they contain the AC dipole."""
        specs = super().build_range_specs(ctx)
        rerouted: list[WorkerRangeSpec] = []
        seen: set[tuple[str, str, int]] = set()
        n_rerouted = 0
        for spec in specs:
            start, end = self._reroute_pair(ctx.all_bpms, spec.start_bpm, spec.end_bpm)
            if (start, end) != (spec.start_bpm, spec.end_bpm):
                n_rerouted += 1
            key = (start, end, spec.sdir)
            if key in seen:
                continue
            seen.add(key)
            rerouted.append(WorkerRangeSpec(start_bpm=start, end_bpm=end, sdir=spec.sdir))
        if n_rerouted:
            logger.warning(
                "Rerouted %d ACD-crossing range(s) of %d the long way round the ring; "
                "ranges that would straddle the AC dipole (%s) are tracked via the "
                "complementary arc instead.",
                n_rerouted,
                len(specs),
                self.acd_name,
            )
        return rerouted
