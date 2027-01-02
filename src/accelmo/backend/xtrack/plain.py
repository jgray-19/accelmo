"""Plain xtrack tracking: observables only, no derivatives (the loss-only trial points of a fit)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import xtrack as xt

from accelmo.backend.protocol import TrackResult
from accelmo.backend.xtrack.ac_kickers import AC_FIRST_TURN
from accelmo.backend.xtrack.closed_orbit import COORD_INDEX
from accelmo.backend.xtrack.model import XtrackModel
from accelmo.backend.xtrack.starts import ParticleStarts

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from accelmo.backend.protocol import TrackRequest
    from accelmo.fitting.worker import WorkerConfig

LOGGER = logging.getLogger(__name__)


class PlainTrackingEngine(ParticleStarts):
    """One ``xt.Particles`` track per particle of a marker-started, full-ring track.

    Only :meth:`track_plain` exists: the derivatives stay with the MAD-NG engine. A backward
    track (``sdir`` -1) is a forced backtrack started at ``at_turn = n_turns``, so its turns
    count down to 0: the monitor and the AC kickers see non-negative turns.
    """

    def __init__(
        self,
        config: WorkerConfig,
        plan: TrackRequest,
        init_knobs: Mapping[str, float],
        *,
        worker_id: int,
        logfile: Path | None = None,
    ) -> None:
        del worker_id, logfile
        geometry = plan.geometry
        if geometry.tracking_range is not None:
            raise NotImplementedError("xtrack plain engine: full-ring tracking from a marker only")
        self.backward = geometry.sdir < 0
        self.plan = plan
        self.model = XtrackModel(
            config.accelerator,
            magnet_range=config.magnet_range,
            bpm_range=geometry.bpm_range,
            bad_bpms=config.bad_bpms,
            machine_state=config.machine_state,
            initial_model_values=init_knobs,
            file_index=plan.file_index,
            b2_errors=config.b2_errors,
            acd_markers=geometry.anchor_mode == "acd",
        )
        self.model.cycle_to_start(geometry.cycle_target)
        self.model.recount_bpms()
        accelerator = config.accelerator
        if accelerator.has_ac_kickers:
            self.freqs = accelerator.ac_kicker_freqs(plan.file_index)
            self.set_turn_offset(plan.turn_offset)
        missing = set(self.model.knob_names) - set(init_knobs)
        if missing:
            raise ValueError(
                f"{len(missing)} knobs have no initial value, e.g. {sorted(missing)[:5]}"
            )
        self.knob_names = list(self.model.knob_names)
        self.observed = [name.lower() for name in self.model.all_bpms]
        self.nbpms = len(self.observed)
        self.closure_marker = geometry.closure_marker
        if self.closure_marker is not None:
            self.observed.append(self.closure_marker.lower())

    def set_turn_offset(self, turn_offset: int) -> None:
        """See :meth:`accelmo.backend.protocol.TrackingEngine.set_turn_offset`."""
        if self.backward:
            # Backward turn k acts as forward turn 2 AC_FIRST_TURN - k (as MAD-NG).
            shift = turn_offset + AC_FIRST_TURN - self.plan.geometry.n_turns
            self.model.set_ac_drive(self.freqs, shift, reverse=True)
        else:
            self.model.set_ac_drive(self.freqs, turn_offset)

    def set_knobs(self, knobs: Mapping[str, float]) -> None:
        """Set the knobs this model has; names of other engines (``pt``, readout) are ignored."""
        self.model.set_knob_values({k: v for k, v in knobs.items() if k in self.knob_names})

    def _track_one(self, start: np.ndarray, pt: float) -> tuple[np.ndarray, np.ndarray] | None:
        """``(turns * nbpms, 4)`` x, px, y, py at the BPMs in tracking order and ``(2, 4)`` at the
        closure marker's first pass then at the end (NaN without one); ``None`` when lost."""
        line, ref = self.model.line, self.model.particle_ref
        n_turns = self.plan.geometry.n_turns
        particle = xt.Particles(
            p0c=ref.p0c[0],
            mass0=ref.mass0,
            q0=ref.q0,
            x=start[0],
            px=start[1],
            y=start[2],
            py=start[3],
            zeta=0.0,
            ptau=pt,
            at_turn=n_turns if self.backward else 0,
        )
        line.track(
            particle,
            num_turns=n_turns,
            multi_element_monitor_at=self.observed,
            backtrack="force" if self.backward else False,
            with_progress=False,
        )
        if particle.state[0] <= 0:
            return None
        # (turns, 1, 7, points) -> (turns, points, 4), turns and points in tracking order
        data = np.asarray(line.tracker.record_multi_element_last_track.data)[:, 0, :4, :]
        data = data.transpose(0, 2, 1)
        if self.backward:
            data = data[::-1]
        closure = np.full((2, 4), np.nan)
        if self.closure_marker is not None:
            closure[0] = data[0, -1]  # the marker's slot on the first turn
            data = data[:, :-1]
            closure[1] = [particle.x[0], particle.px[0], particle.y[0], particle.py[0]]
        if self.backward:
            data = data[:, ::-1]
        return data.reshape(-1, 4), closure

    def preflight(self) -> dict[str, int | bool]:
        """See :meth:`accelmo.backend.protocol.TrackingEngine.preflight`."""
        record = self._track_one(self.coords[0][0], float(self.pts[0][0]))
        expected = self.nbpms * self.plan.geometry.n_turns
        if record is None:
            return {"observed": 0, "expected": expected, "lost": True}
        return {"observed": len(record[0]), "expected": expected, "lost": False}

    def track_plain(self, batch: int) -> TrackResult:
        """See :meth:`accelmo.backend.protocol.TrackingEngine.track_plain`."""
        coords, pts = self.coords[batch], self.pts[batch]
        n_points = self.nbpms * self.plan.geometry.n_turns
        records = np.full((len(coords), n_points, 4), np.nan)
        closure = np.full((len(coords), 2, 4), np.nan)
        n_lost = 0
        for i, (start, pt) in enumerate(zip(coords, pts)):
            record = self._track_one(start, float(pt))
            if record is None:
                n_lost += 1
            else:
                records[i], closure[i] = record
        obs = {o: records[:, :, COORD_INDEX[o]] for o in self.plan.observables}
        result = TrackResult(obs, n_lost=n_lost, n_total=len(coords))
        if self.closure_marker is not None:
            result.closure = closure
        return result

    def close(self) -> None:
        """Release the line."""
        self.model.close()
