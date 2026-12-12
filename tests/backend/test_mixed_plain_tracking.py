"""Mixed backend: xtrack plain tracking agrees with MAD-NG plain tracking (PSB ACD multi-turn model)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from accelmo.backend import get_backend
from accelmo.backend.protocol import TrackGeometry, TrackRequest, TrackResult
from accelmo.fitting.worker import WorkerConfig
from accelmo.machine.accelerators import LHC, PSB

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.serial

TURNS = 200
# MAD-NG's y^3 soft-edge dipole term (absent in xtrack) and the cell tilts, per plane
# measured worst case over the cases: x 2.6e-7, px 9.6e-8, y 3.9e-6, py 1.5e-6, closure 1.0e-6
SOFT_EDGE_TOL = {"x": 4e-7, "px": 1.5e-7, "y": 6e-6, "py": 2.5e-6, "closure": 1.6e-6}
EXACT_TOL = dict.fromkeys(SOFT_EDGE_TOL, 3e-11)  # measured 1e-11 before MAD-NG 1.2.0
TURN_OFFSET = 7
OBS = ("x", "px", "y", "py")


def _psb_setup(seq_psb: Path) -> tuple[PSB, dict[str, float], list[str]]:
    """PSB ring 3 with grouped quad k1, cell tilts and AC-kicker volts; random knobs; the BPMs."""
    accelerator = PSB(
        ring=3,
        sequence_file=seq_psb,
        errors={"quad": {"k1"}, "acd": {"volt"}},
        misalignments={"quad": {"tilt"}},
        group_quadrupoles_by_cell=True,
        differential_cell_tilt=True,
        acd_drive_tunes=((0.16, 0.24), (0.18, 0.22)),
        dipole_fshift=False,  # xtrack has no fshift
    )
    before, after = accelerator.acd_marker_name("before"), accelerator.acd_marker_name("after")
    mad_model = get_backend("madng").open_model(
        accelerator, magnet_range="$start/$end", anchor_mode="acd", anchor_markers=[after, before]
    )
    names = list(mad_model.knob_names)
    bpms = [b for b in mad_model.all_bpms if b not in (before, after)]
    mad_model.close()
    rng = np.random.default_rng(3)
    knobs = {}
    for n in names:
        if ".volt" in n:
            knobs[n] = 7e-5 * rng.uniform(0.5, 1.0)
        elif n.endswith(".tilt"):
            knobs[n] = rng.uniform(-3e-4, 3e-4)
        else:
            knobs[n] = rng.uniform(-5e-4, 5e-4)
    return accelerator, knobs, bpms


def _track_both(
    accelerator: PSB,
    knobs: dict[str, float],
    geometry: TrackGeometry,
    turn_offset: int,
    file_index: int,
) -> tuple[TrackResult, TrackResult]:
    """MAD-NG and xtrack ``track_plain`` of two particles from the mixed engine."""
    before, after = accelerator.acd_marker_name("before"), accelerator.acd_marker_name("after")
    plan = TrackRequest(
        geometry=geometry,
        observables=OBS,
        batch_size=2,
        num_batches=1,
        validation=False,
        file_index=file_index,
        turn_offset=turn_offset,
    )
    config = WorkerConfig(
        accelerator=accelerator, magnet_range="$start/$end", bad_bpms=[after, before]
    )
    engine = get_backend("mixed").TrackingEngine(config, plan, knobs, worker_id=0)
    engine.load_particles(
        [[[1e-3, 1e-4, -1e-3, 5e-5, 0, 0], [-5e-4, 0, 2e-4, -1e-4, 0, 0]]], [[0.0, 1e-3]]
    )
    engine.set_knobs(knobs)
    engine.set_pts(0.0, 0, 0)
    mad = engine.madng.track_plain(0)
    xtrack = engine.plain.track_plain(0)
    engine.close()
    return mad, xtrack


def _forward_diffs(seq_psb: Path, turn_offset: int, file_index: int) -> dict[str, float]:
    accelerator, knobs, bpms = _psb_setup(seq_psb)
    before, after = accelerator.acd_marker_name("before"), accelerator.acd_marker_name("after")
    geometry = TrackGeometry(
        start_bpm=before,
        end_bpm=bpms[-1],
        initial_condition_marker=before,
        anchor_mode="acd",
        anchor_sources=(after, before),
        n_turns=TURNS,
    )
    mad, xtrack = _track_both(accelerator, knobs, geometry, turn_offset, file_index)
    assert (mad.n_lost, xtrack.n_lost) == (0, 0)
    for o in OBS:
        assert mad.obs[o].shape == xtrack.obs[o].shape == (2, TURNS * len(bpms))
    return {o: float(np.abs(mad.obs[o] - xtrack.obs[o]).max()) for o in OBS}


def _closure_diffs(seq_psb: Path, sdir: int, turn_offset: int, file_index: int) -> dict[str, float]:
    """ACD multi-turn windows forward from ``before`` and backward from ``after``, with closure."""
    accelerator, knobs, bpms = _psb_setup(seq_psb)
    before, after = accelerator.acd_marker_name("before"), accelerator.acd_marker_name("after")
    start, closure = (before, after) if sdir > 0 else (after, before)
    geometry = TrackGeometry(
        start_bpm=before if sdir > 0 else bpms[0],
        end_bpm=bpms[-1] if sdir > 0 else after,
        initial_condition_marker=start,
        sdir=sdir,
        anchor_mode="acd",
        anchor_sources=(after, before),
        n_turns=TURNS,
        init_turn_shift=0 if sdir > 0 else TURNS,
        closure_marker=closure,
    )
    mad, xtrack = _track_both(accelerator, knobs, geometry, turn_offset, file_index)
    assert (mad.n_lost, xtrack.n_lost) == (0, 0)
    for o in OBS:
        assert mad.obs[o].shape == xtrack.obs[o].shape == (2, TURNS * len(bpms))
    assert mad.closure is not None and xtrack.closure is not None
    assert mad.closure.shape == xtrack.closure.shape == (2, 2, 4)
    diffs = {o: float(np.abs(mad.obs[o] - xtrack.obs[o]).max()) for o in OBS}
    diffs["closure"] = float(np.abs(mad.closure - xtrack.closure).max())
    return diffs


def _assert_within(diffs: dict[str, float], tol: dict[str, float]) -> None:
    bad = {k: f"{v:.2e}" for k, v in diffs.items() if v >= tol[k]}
    assert not bad, f"over the bound {bad}; all: { {k: f'{v:.2e}' for k, v in diffs.items()} }"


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
