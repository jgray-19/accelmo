"""MAD-NG tracking engine: the plain (loss-only) track is the constant part of the TPSA track."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from accelmo.backend import get_backend
from accelmo.backend.protocol import TrackGeometry, TrackRequest
from accelmo.fitting.worker import WorkerConfig
from accelmo.machine.accelerators import PSB

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.serial

OBSERVABLES = ("x", "px", "y", "py")
COORDS = [[[1e-3, 1e-4, -1e-3, 5e-5, 0, 0], [-5e-4, 0, 2e-4, -1e-4, 0, 0]]]
PTS = [[0.0, 1e-3]]
KNOB_SCALE = 2e-3


def _engine(seq_psb: Path):
    """A training engine on PSB ring 3 with two particles, and its random knob sets."""
    accelerator = PSB(ring=3, sequence_file=seq_psb, errors={"quad": {"k1"}})
    model = get_backend("madng").open_model(accelerator, magnet_range="$start/$end")
    names, bpms = list(model.knob_names), list(model.all_bpms)
    model.close()
    rng = np.random.default_rng(1)
    knobs = [{n: float(rng.uniform(-KNOB_SCALE, KNOB_SCALE)) for n in names} for _ in range(2)]
    plan = TrackRequest(
        geometry=TrackGeometry(start_bpm=bpms[0], end_bpm=bpms[-1]),
        observables=OBSERVABLES,
        batch_size=2,
        num_batches=1,
        validation=False,
        file_index=0,
        turn_offset=0,
    )
    config = WorkerConfig(accelerator=accelerator, magnet_range="$start/$end")
    engine = get_backend("madng").TrackingEngine(config, plan, knobs[0], worker_id=0)
    engine.load_particles(COORDS, PTS)
    return engine, knobs


def _at(engine, knobs: dict[str, float], *, plain: bool):
    engine.set_knobs(knobs)
    engine.set_pts(0.0, 0, 0)
    if plain:
        return engine.track_plain(0)
    return engine.track(0, start_derivatives=False)


def test_plain_track_equals_tpsa_and_leaves_the_derivatives_intact(seq_psb: Path) -> None:
    engine, (first, second) = _engine(seq_psb)
    tpsa = _at(engine, first, plain=False)
    plain = _at(engine, first, plain=True)
    plain_second = _at(engine, second, plain=True)
    tpsa_after = _at(engine, first, plain=False)
    tpsa_second = _at(engine, second, plain=False)
    engine.close()

    assert plain.d_dk is None
    assert (plain.n_lost, plain.n_total) == (0, 2)
    assert np.abs(tpsa_second.obs["x"] - tpsa.obs["x"]).max() > 1e-5
    for o in OBSERVABLES:
        assert np.abs(tpsa.obs[o]).max() > 1e-4
        assert np.array_equal(plain.obs[o], tpsa.obs[o])
        assert np.array_equal(plain_second.obs[o], tpsa_second.obs[o])
        assert np.array_equal(tpsa_after.obs[o], tpsa.obs[o])
        assert np.array_equal(tpsa_after.d_dk[o], tpsa.d_dk[o])
