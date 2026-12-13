"""xtrack-backend against MAD-NG comparisons."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from accelmo.backend import get_backend
from accelmo.backend.protocol import TrackGeometry, TrackRequest
from accelmo.fitting.worker import WorkerConfig
from accelmo.machine.accelerators import PSB

if TYPE_CHECKING:
    from pathlib import Path


ERRORS = {"quad": {"k1"}}


def _accelerator(seq_psb: Path, backend: str, dipole_fshift: bool = False) -> PSB:
    """xtrack has no fshift, so the comparisons run MAD-NG without it."""
    return PSB(
        ring=3, sequence_file=seq_psb, errors=ERRORS, backend=backend, dipole_fshift=dipole_fshift
    )


def _knob_names(seq_psb: Path, backend: str) -> tuple[list[str], list[str]]:
    model = get_backend(backend).open_model(
        _accelerator(seq_psb, backend), magnet_range="$start/$end"
    )
    names, bpms = list(model.knob_names), list(model.all_bpms)
    model.close()
    return names, bpms


def _orbit(
    seq_psb: Path,
    backend: str,
    state: dict[str, float],
    knobs: dict[str, float],
    dipole_fshift: bool = False,
):
    config = WorkerConfig(
        accelerator=_accelerator(seq_psb, backend, dipole_fshift),
        magnet_range="$start/$end",
        machine_state=state,
    )
    engine = get_backend(backend).ClosedOrbitEngine(
        config, knobs, optics_names=[], orbit_coords=["x", "y"], worker_id=0
    )
    engine.set_pt(0.0)
    solution = engine.solve(["x", "y"])
    engine.close()
    return solution


def _tracking(seq_psb: Path, backend: str, knobs: dict[str, float]):
    _, bpms = _knob_names(seq_psb, "madng")
    config = WorkerConfig(accelerator=_accelerator(seq_psb, backend), magnet_range="$start/$end")
    plan = TrackRequest(
        geometry=TrackGeometry(start_bpm=bpms[0], end_bpm=bpms[-1]),
        observables=("x", "px", "y", "py"),
        batch_size=2,
        num_batches=1,
        validation=False,
        file_index=0,
        turn_offset=0,
    )
    engine = get_backend(backend).TrackingEngine(config, plan, knobs, worker_id=0)
    engine.load_particles(
        [[[1e-3, 1e-4, -1e-3, 5e-5, 0, 0], [-5e-4, 0, 2e-4, -1e-4, 0, 0]]], [[0.0, 1e-3]]
    )
    engine.set_knobs(knobs)
    engine.set_pts(0.0, 0, 0)
    result = engine.track(0, start_derivatives=True)
    order = [engine.knob_names.index(name) for name in sorted(knobs)]
    engine.close()
    return result, order


def _both_tracks(seq_psb: Path):
    rng = np.random.default_rng(1)
    names = _knob_names(seq_psb, "madng")[0]
    knobs = {name: float(rng.uniform(-2e-3, 2e-3)) for name in names}
    return tuple(_tracking(seq_psb, b, knobs) for b in ("madng", "xtrack"))


def _assert_observables(seq_psb: Path, planes: tuple[str, ...], atol: float) -> None:
    (madng, _), (xtrack, _) = _both_tracks(seq_psb)
    for o in planes:
        np.testing.assert_allclose(xtrack.obs[o], madng.obs[o], rtol=0, atol=atol)


def _tpsa_equals_differences(seq_psb: Path, backend: str) -> None:
    """d(x)/d(knob) of one tracked batch vs central differences of its constant part."""
    names = _knob_names(seq_psb, backend)[0]
    knobs = dict.fromkeys(names, 0.0)
    result, order = _tracking(seq_psb, backend, knobs)
    knob = sorted(knobs)[3]
    step = 1e-7
    shifted = [
        _tracking(seq_psb, backend, {**knobs, knob: sign * step})[0].obs["x"] for sign in (1, -1)
    ]
    fd = (shifted[0] - shifted[1]) / (2 * step)
    np.testing.assert_allclose(result.d_dk["x"][:, order[3]], fd, rtol=0, atol=1e-8)
    assert np.abs(fd).max() > 1e-3
