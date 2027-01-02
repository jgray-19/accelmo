"""Measurement data loading and turn batching for the tracking optimisation.

A measurement file becomes a :class:`FileTracks`: a dense ``(turn, marker)`` grid
of coordinate arrays plus the index maps needed to address it. Everything
downstream -- worker payloads, initial conditions, momentum refreshes -- reads
that grid directly, so there is exactly one place where measurement rows are put
into their tracking order.
"""

from __future__ import annotations

import concurrent.futures
import logging
import random
import time
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from accelmo.config import FILE_COLUMNS
from accelmo.tracking.dispatch.split import held_out_indices, sample_turns
from accelmo.tracking.dispatch.turn_planner import group_turns_by_file, plan_turn_batches

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Sequence
    from pathlib import Path

    from accelmo.config import TrackingDataConfig
    from accelmo.tracking.plans import TrackingPlan

    ShuffleTurns = Callable[[list[int]], None]

LOGGER = logging.getLogger(__name__)
#: Seed of the default turn shuffle.
TURN_SHUFFLE_SEED = 42

#: Attempts (and initial backoff) for a measurement-parquet read. Measurement
#: parquets live on AFS/NFS, where a transient ``OSError`` clears on its own;
#: without a retry one blip aborts an hour-long fit.
_READ_ATTEMPTS = 3
_READ_BACKOFF_SECONDS = 1.0

#: The observables stored per marker, paired with their variance columns.
COORDINATES: tuple[str, ...] = ("x", "px", "y", "py")
VARIANCES: tuple[str, ...] = ("var_x", "var_px", "var_y", "var_py")
GRID_COLUMNS: tuple[str, ...] = COORDINATES + VARIANCES


@dataclass
class FileTracks:
    """One measurement file as a dense ``(turn, marker)`` grid.

    ``values[name][i, j]`` is observable ``name`` at ``turns[i]`` and
    ``markers[j]``. Markers are in ring order cycled to the BPM the file's turns
    were recorded from, so a contiguous tracking range maps to a monotonic column
    sequence that crosses the ring boundary exactly once -- which is how the
    payload builder infers per-turn wraps. ``turns`` are global; ``file_start`` is the
    number of the first one in the file itself.
    """

    turns: np.ndarray
    markers: list[str]
    values: dict[str, np.ndarray]
    kick_plane: str
    file_start: int

    turn_row: dict[int, int] = field(init=False)
    marker_col: dict[str, int] = field(init=False)

    def __post_init__(self) -> None:
        self.turn_row = {int(turn): row for row, turn in enumerate(self.turns)}
        self.marker_col = {name: col for col, name in enumerate(self.markers)}

    @property
    def first_turn(self) -> int:
        """Return the lowest global turn number in this file."""
        return int(self.turns[0])

    def rows(self, turns: list[int]) -> np.ndarray:
        """Return the grid rows for the given global turn numbers."""
        return np.array([self.turn_row[t] for t in turns], dtype=np.int64)

    def cols(self, markers: list[str]) -> np.ndarray:
        """Return the grid columns for the given marker names."""
        return np.array([self.marker_col[m] for m in markers], dtype=np.int64)

    def with_updated_states(self, reconstructed: pd.DataFrame) -> FileTracks:
        """Return a copy with the coordinates (and variances) of ``reconstructed`` patched in.

        ``reconstructed`` is a long-form frame of ``turn, name`` and any of
        :data:`GRID_COLUMNS` with the turn numbers of the file itself, as produced by the
        reconstruction. Names are matched case-insensitively; rows naming a
        marker or turn this file does not hold are ignored, and markers the
        reconstruction does not cover keep their existing values.
        """
        upper_to_col = {name.upper(): col for name, col in self.marker_col.items()}
        values = {name: array.copy() for name, array in self.values.items()}

        frame = pd.DataFrame(reconstructed)
        shift = self.first_turn - self.file_start
        rows = [self.turn_row.get(int(t) + shift) for t in frame["turn"]]
        cols = [upper_to_col.get(str(name).upper()) for name in frame["name"]]
        keep = [i for i, (r, c) in enumerate(zip(rows, cols)) if r is not None and c is not None]
        if not keep:
            return self

        row_idx = np.array([rows[i] for i in keep], dtype=np.int64)
        col_idx = np.array([cols[i] for i in keep], dtype=np.int64)
        for column in (c for c in GRID_COLUMNS if c in frame):
            updated = frame[column].to_numpy(dtype="float64")[keep]
            present = ~np.isnan(updated)
            values[column][row_idx[present], col_idx[present]] = updated[present]

        return replace(self, values=values)


def infer_kick_plane(frame: pd.DataFrame) -> str:
    """Infer whether a measurement file is excited in x, y, or both planes.

    A plane counts as excited when its coordinate or momentum spans a measurable
    range; when both do, the larger has to dominate by an order of magnitude for
    the file to be treated as single-plane.
    """

    def span(coord: str, momentum: str) -> float:
        spans = []
        for column in (coord, momentum):
            values = frame[column].dropna().to_numpy(dtype="float64", copy=False)
            spans.append(float(values.max() - values.min()) if values.size else 0.0)
        return max(spans)

    x_span = span("x", "px")
    y_span = span("y", "py")

    minimum_span = 1e-12
    if x_span <= minimum_span and y_span <= minimum_span:
        return "xy"
    if x_span <= minimum_span:
        return "y"
    if y_span <= minimum_span:
        return "x"
    if max(x_span, y_span) / min(x_span, y_span) >= 10.0:
        return "x" if x_span > y_span else "y"
    return "xy"


def _read_parquet(source: Path | str, markers: list[str]) -> pd.DataFrame:
    """Read a measurement parquet's in-range marker rows, retrying transient I/O."""
    for attempt in range(_READ_ATTEMPTS):
        try:
            df = pd.read_parquet(
                source, columns=list(FILE_COLUMNS), filters=[("name", "in", markers)]
            )
            break
        except OSError as error:
            if attempt == _READ_ATTEMPTS - 1:
                raise
            backoff = _READ_BACKOFF_SECONDS * 2**attempt
            LOGGER.warning(
                "Transient I/O error reading %s (attempt %d/%d): %s. Retrying in %.1fs.",
                source,
                attempt + 1,
                _READ_ATTEMPTS,
                error,
                backoff,
            )
            time.sleep(backoff)

    missing = [c for c in FILE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing columns in track data {source}: {missing}. "
            "Regenerate the measurement parquet."
        )
    return df


def _marker_order(frame: pd.DataFrame, ring_bpms: list[str], first_bpm: str | None) -> list[str]:
    """Return the file's markers in ring order, cycled to where its turns start.

    The ring boundary that matters is the one the *measurement* was generated
    from: the BPM each recorded turn begins at. A tracking arc straddling that
    boundary has its early BPMs at the end of one turn and its later BPMs at the
    start of the next, and only a wrap placed at the generation boundary reads
    each side from the right turn.

    ``first_bpm`` names that BPM when the file's own row order is unreliable (ACD
    marker rows are written after all the BPMs); it is projected forward to the
    next ring BPM this file actually holds. Otherwise the file's first recorded
    ring BPM is used. Markers outside the ring order (a kicker's initial-condition
    marker) are placed immediately before the first ring BPM -- their real
    physical position, since such a marker is recorded right before tracking
    starts.
    """
    appearance = list(dict.fromkeys(frame["name"].astype(str)))
    present = set(appearance)
    ring = [bpm for bpm in ring_bpms if bpm in present]
    if not ring:
        return appearance

    natural = next(b for b in appearance if b in set(ring))
    start = natural
    if first_bpm in ring_bpms:
        n = len(ring_bpms)
        begin = ring_bpms.index(first_bpm)
        start = next(
            (
                ring_bpms[(begin + offset) % n]
                for offset in range(n)
                if ring_bpms[(begin + offset) % n] in set(ring)
            ),
            natural,
        )

    pivot = ring.index(start)
    cycled = ring[pivot:] + ring[:pivot]
    extras = [name for name in appearance if name not in set(ring)]
    return extras + cycled


def _build_grid(frame: pd.DataFrame, markers: list[str]) -> dict[str, np.ndarray]:
    """Reshape a long-form frame into dense ``(turn, marker)`` arrays.

    Rows absent from the measurement become zero-weight: the coordinate is zeroed
    and its variance set to infinity, so a missing plane at a single-plane BPM
    drops out of the loss without dropping the whole row.
    """
    turns = np.sort(frame["turn"].unique())
    grid = frame.set_index(["turn", "name"]).reindex(
        pd.MultiIndex.from_product([turns, markers], names=["turn", "name"])
    )
    shape = (len(turns), len(markers))
    # Copy to prevent a view being returned.
    values = {
        column: grid[column].to_numpy(dtype="float64", copy=True).reshape(shape)
        for column in GRID_COLUMNS
    }
    for coordinate, variance in zip(COORDINATES, VARIANCES, strict=True):
        missing = np.isnan(values[coordinate])
        values[variance][missing] = np.inf
        values[coordinate][missing] = 0.0
    return values


class DataManager:
    """Loads measurement files and plans the turn batches workers receive."""

    def __init__(
        self,
        bpms_in_range: list[str],
        all_bpms: list[str],
        tracking_data: TrackingDataConfig,
        num_workers: int,
        measurement_files: list[Path],
        tracking_plan: TrackingPlan,
        first_bpms: list[str | None] | None = None,
        extra_markers: list[str] | None = None,
        shuffle_turns: ShuffleTurns | None = None,
        settings: Sequence[Hashable] | None = None,
    ):
        """Create a data manager for one optimisation run.

        Args:
            settings: Each file's machine setting, which validation files are held out
                within. Default: one setting for every file.
            shuffle_turns: In-place turn ordering.
                Defaults to a shuffle seeded with :data:`TURN_SHUFFLE_SEED`, so
                every run with the same data uses the same turns.
        """
        self.all_bpms = all_bpms
        self.tracking_data = tracking_data
        self.num_workers = num_workers
        self.settings = list(settings or [None] * len(measurement_files))
        self.measurement_files = measurement_files
        self.tracking_plan = tracking_plan
        self.first_bpms = first_bpms or [None] * len(measurement_files)
        self.observed_markers = list(dict.fromkeys(bpms_in_range + (extra_markers or [])))
        self.shuffle_turns = shuffle_turns or random.Random(TURN_SHUFFLE_SEED).shuffle

        self.tracks: dict[int, FileTracks]
        self.available_turns: list[int]
        self.turn_batches: list[list[int]]
        # Held-out validation turns grouped into per-file batches. These turns are
        # removed from ``turn_batches`` entirely so validation loss is genuinely
        # out-of-sample. Empty when validation is disabled or there is too little data.
        self.validation_turn_batches: list[list[int]] = []
        # {file_index -> {bunch_number -> sorted global turns}}
        self.bunch_turns_by_file: dict[int, dict[int, list[int]]]
        self.boundary_turns_by_file: dict[int, set[int]]
        self.file_map: dict[int, int]  # {turn -> file_index}

    # ---------- Loading ----------

    def load_track_data(self) -> None:
        """Read every measurement file into a :class:`FileTracks` grid.

        Each file keeps its own turn numbering on disk; here it is shifted into a
        disjoint global block so a turn number identifies a file as well as a turn.
        Bunch structure comes from the ``bunch_number`` column.
        """
        sources = list(self.measurement_files)
        LOGGER.debug("Loading %d measurement file(s)...", len(sources))

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(sources)) as pool:
            frames = list(pool.map(lambda s: _read_parquet(s, self.observed_markers), sources))

        self.tracks = {}
        self.bunch_turns_by_file = {}
        self.file_map = {}
        offset = 0
        for file_idx, frame in enumerate(frames):
            frame, file_start = frame.copy(), int(frame["turn"].min())
            frame["turn"] = (frame["turn"] - file_start + offset).astype("int32")
            offset = int(frame["turn"].max()) + 1

            per_turn = frame[["turn", "bunch_number"]].drop_duplicates("turn")
            bunches: dict[int, list[int]] = {}
            for turn, bunch in zip(per_turn["turn"], per_turn["bunch_number"]):
                bunches.setdefault(int(bunch), []).append(int(turn))
            self.bunch_turns_by_file[file_idx] = {b: sorted(t) for b, t in bunches.items()}

            frame = frame.drop(columns=["bunch_number"])
            markers = _marker_order(frame, self.all_bpms, self.first_bpms[file_idx])
            turns = np.sort(frame["turn"].unique())
            values = _build_grid(frame, markers)
            self.tracks[file_idx] = FileTracks(
                turns=turns,
                markers=markers,
                values=values,
                kick_plane=infer_kick_plane(frame),
                file_start=file_start,
            )
            self.file_map.update(dict.fromkeys((int(t) for t in turns), file_idx))

        self.available_turns = sorted(self.file_map)
        LOGGER.debug(
            "Loaded track data: %s",
            ", ".join(
                f"file_{idx}={len(t.turns)} turns, {len(t.markers)} markers ({t.kick_plane})"
                for idx, t in sorted(self.tracks.items())
            ),
        )

    def with_updated_states(
        self, reconstructions: dict[int, pd.DataFrame]
    ) -> dict[int, FileTracks]:
        """Return the track grids with the reconstructed states patched in.

        Files absent from ``reconstructions`` are passed through unchanged, so a
        reconstruction that failed for one file this epoch keeps its last states.
        """
        return {
            idx: tracks.with_updated_states(reconstructions[idx])
            if idx in reconstructions
            else tracks
            for idx, tracks in self.tracks.items()
        }

    # ---------- Turn batching ----------

    def split_training_turns(self, num_workers: int, workers_per_batch: int) -> None:
        """Split the training turns into the turn batches that keep ``num_workers`` workers busy."""
        self.turn_batches = plan_turn_batches(
            self.train_turns,
            self.file_map,
            num_workers=num_workers,
            workers_per_batch=workers_per_batch,
            shuffle_turns=self.shuffle_turns,
        )

    def prepare_turn_batches(self, workers_per_batch: int) -> None:
        """Split the turns into training and validation batches; one training batch fans out to
        at most ``workers_per_batch`` workers."""
        LOGGER.debug("Preparing turn batches for worker distribution")

        self.boundary_turns_by_file, self.available_turns = (
            self.tracking_plan.select_available_turns(
                bunch_turns_by_file=self.bunch_turns_by_file,
                available_turns=self.available_turns,
            )
        )
        if not self.available_turns:
            raise ValueError(
                "No turns available after removing boundary turns. Check that each "
                "bunch in the measurement data has more than one turn."
            )
        LOGGER.debug(
            "Removed %d boundary turns (turns_per_track=%d), %d available",
            sum(len(turns) for turns in self.boundary_turns_by_file.values()),
            self.tracking_plan.turns_per_track,
            len(self.available_turns),
        )

        validates = self.tracking_plan.enable_validation
        usable = sorted({self.file_map[t] for t in self.available_turns})
        held = {
            usable[i]
            for i in held_out_indices(
                [self.settings[f] for f in usable],
                self.tracking_data.validation_fraction if validates else 0.0,
            )
        }
        train_turns = [t for t in self.available_turns if self.file_map[t] not in held]
        validation_turns = [t for t in self.available_turns if self.file_map[t] in held]
        train_turns = sample_turns(
            train_turns, self.file_map, self.tracking_data.data_fraction, self.shuffle_turns
        )
        validation_turns = sample_turns(
            validation_turns, self.file_map, self.tracking_data.data_fraction, self.shuffle_turns
        )
        self.validation_turn_batches = [
            turns
            for _, turns in sorted(group_turns_by_file(validation_turns, self.file_map).items())
        ]
        self.train_turns = train_turns
        self.split_training_turns(self.num_workers, workers_per_batch)
        LOGGER.debug(
            "Turn usage: %d training, %d held-out validation of %d available",
            sum(len(batch) for batch in self.turn_batches),
            len(validation_turns),
            len(self.available_turns),
        )
        if validates and not validation_turns and self.tracking_data.validation_fraction > 0:
            LOGGER.warning(
                "No machine setting has a second file to hold out: the fit has no validation loss"
            )
