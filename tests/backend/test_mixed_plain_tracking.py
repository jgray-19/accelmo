"""Mixed backend: xtrack plain tracking agrees with MAD-NG plain tracking (PSB ACD multi-turn model)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import tfs
from pymadng_utils.io.utils import read_knobs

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


#: Logged strengths of the size of a 2025 injection fill, on top of which the circuits are fitted.
SKEW_CIRCUITS = {"kqs.l8b1": -1.7e-3, "kqs.a45b1": 1.5e-4, "kqsx3.l1": 1.15e-3}


#: Sextupole feed-down (1/m): the largest that the 1.2 m crossing bumps make, on both thick families.
FEED_DOWN = {"MS.20R1.B1": (1.5e-4, 2.0e-4), "MS.21L5.B1": (-8e-5, -1.2e-4)}


def _error_table(b2_table: Path, folder: Path) -> Path:
    """The b2 table with a normal and a skew gradient on sextupoles."""
    b2 = tfs.read(b2_table, index="NAME")
    names = [*b2.index, *FEED_DOWN]
    k1l = [*b2["K1L"], *(k for k, _ in FEED_DOWN.values())]
    k1sl = [*b2["K1SL"], *(k for _, k in FEED_DOWN.values())]
    path = folder / "feed_down.errors"
    tfs.write(path, tfs.TfsDataFrame({"NAME": names, "K1L": k1l, "K1SL": k1sl}))
    return path


@pytest.mark.parametrize("feed_down", [False, True])
@pytest.mark.parametrize(("kickers", "skew"), [(True, False), (False, False), (False, True)])
def test_xtrack_plain_matches_madng_plain_lhc(
    data_dir: Path, tmp_path: Path, kickers: bool, skew: bool, feed_down: bool
) -> None:
    """LHC beam 1 with b2 errors and tune knobs, ACD-anchored at the thick MKQA.6L4.B1.

    ``skew``: powered skew quadrupole circuits, fitted with the quad tilts and the arcs' dipole skew gradient.
    ``feed_down``: the error table holds normal and skew gradients of sextupoles too.
    """
    errors = {"quad": {"k1"}}
    if kickers:
        errors["acd"] = {"volt"}
    if skew:
        errors |= {"skew_quad": {"k1s"}, "bend_skew": {"k1s"}}
    accelerator = LHC(
        beam=1,
        energy=6800.0,
        sequence_file=data_dir / "sequences" / "b1_120cm_crossing.seq",
        errors=errors,
        misalignments={"quad": {"tilt"}} if skew else None,
        acd_drive_tunes=((0.28, 0.31),) if kickers else None,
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
    size = {"volt": 1e-4, "tilt": 3e-4}
    knobs = {name: size.get(name.rsplit(".")[-1], 1e-5) * rng.uniform(-1, 1) for name in names}
    b2_errors = data_dir / "strengths" / "MB2022_6800.0GeV_0133cm.errors"
    config = WorkerConfig(
        accelerator=accelerator,
        magnet_range="$start/$end",
        bad_bpms=[after, before],
        machine_state=read_knobs(data_dir / "strengths" / "tune_knobs.txt")
        | (SKEW_CIRCUITS if skew else {}),
        b2_errors=_error_table(b2_errors, tmp_path) if feed_down else b2_errors,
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
