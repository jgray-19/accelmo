"""Mixed backend: xtrack plain tracking agrees with MAD-NG plain tracking (PSB ACD multi-turn model)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from accelmo.backend import get_backend
from accelmo.backend.protocol import TrackGeometry, TrackRequest
from accelmo.fitting.worker import WorkerConfig
from accelmo.machine.accelerators import LHC
from tests.support.mixed import OBS, SOFT_EDGE_TOL, _assert_within, _closure_diffs, _forward_diffs

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.serial

TURN_OFFSET = 7


@pytest.mark.parametrize(
    ("turn_offset", "file_index"), [(0, 0), (TURN_OFFSET, 0), (0, 1), (TURN_OFFSET, 1)]
)
def test_xtrack_plain_matches_madng_plain(seq_psb: Path, turn_offset: int, file_index: int) -> None:
    _assert_within(_forward_diffs(seq_psb, turn_offset, file_index), SOFT_EDGE_TOL)


@pytest.mark.parametrize("sdir", [1, -1])
@pytest.mark.parametrize(("turn_offset", "file_index"), [(0, 0), (TURN_OFFSET, 1)])
def test_xtrack_plain_closure_matches_madng_plain(
    seq_psb: Path, sdir: int, turn_offset: int, file_index: int
) -> None:
    _assert_within(_closure_diffs(seq_psb, sdir, turn_offset, file_index), SOFT_EDGE_TOL)


LHC_TURNS = 20
LHC_TOLERANCE = (
    3e-11  # measured 1.2e-11 (x) with b2 errors and AC kickers; the kick effect is 1e-5 m
)


def test_xtrack_plain_matches_madng_plain_lhc(data_dir: Path) -> None:
    """LHC beam 1 with b2 errors, tune knobs and the AC kickers at the thick MKQA.6L4.B1."""
    accelerator = LHC(
        beam=1,
        kinetic_energy=6800.0,
        sequence_file=data_dir / "sequences" / "b1_120cm_crossing.seq",
        errors={"quad": {"k1"}, "acd": {"volt"}},
        acd_drive_tunes=((0.28, 0.31),),
        dipole_fshift=False,  # xtrack has no fshift
    )
    before, after = accelerator.acd_marker_name("before"), accelerator.acd_marker_name("after")
    model = get_backend("madng").open_model(
        accelerator, magnet_range="$start/$end", anchor_mode="acd", anchor_markers=[after, before]
    )
    names = list(model.knob_names)
    bpms = [bpm for bpm in model.all_bpms if bpm not in (before, after)]
    model.close()
    rng = np.random.default_rng(1)
    knobs = {name: 1e-4 if ".volt" in name else rng.uniform(-1e-5, 1e-5) for name in names}
    config = WorkerConfig(
        accelerator=accelerator,
        magnet_range="$start/$end",
        bad_bpms=[after, before],
        machine_state=data_dir / "strengths" / "tune_knobs.txt",
        b2_errors=data_dir / "strengths" / "MB2022_6800.0GeV_0133cm.errors",
    )
    plan = TrackRequest(
        geometry=TrackGeometry(
            start_bpm=before,
            end_bpm=bpms[-1],
            initial_condition_marker=before,
            anchor_mode="acd",
            anchor_sources=(after, before),
            n_turns=LHC_TURNS,
        ),
        observables=OBS,
        batch_size=1,
        num_batches=1,
        validation=False,
        file_index=0,
        turn_offset=TURN_OFFSET,
    )
    engine = get_backend("mixed").TrackingEngine(config, plan, knobs, worker_id=0)
    engine.load_particles([[[1e-4, 1e-6, -1e-4, 5e-7, 0, 0]]], [[0.0]])
    engine.set_knobs(knobs)
    engine.set_pts(0.0, 0, 0)
    madng, xtrack = engine.madng.track_plain(0), engine.plain.track_plain(0)
    engine.close()
    for observable in OBS:
        diff = np.abs(madng.obs[observable] - xtrack.obs[observable]).max()
        assert diff < LHC_TOLERANCE, f"{observable}: {diff:.2e}"
