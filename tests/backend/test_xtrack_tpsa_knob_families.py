"""xtrack TPSA backend: grouped PSB knobs against MAD-NG; refused knob fields named.

xtrack 0.119.3's TPSA tracking drops the strength derivative inside element edges: the k1 term of
the quadrupole fringe (so the grouped-quadrupole comparison runs with the fringe off) and the k0
term of the bend edge (``edge="linear"`` or ``"full"``; exact with the edges suppressed).
"""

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

KNOB_SCALE = 2e-3
ORBIT_TOL = 1e-12  # measured 3.1e-13 m on 5 mm
JACOBIAN_TOL = 5e-11  # measured 1.1e-11 on 7e-2; 5.7e-7 with the quadrupole fringe on


def _accelerator(seq_psb: Path, backend: str, **kwargs) -> PSB:
    return PSB(
        ring=3,
        sequence_file=seq_psb,
        errors={"quad": {"k1"}},
        group_quadrupoles_by_cell=True,
        dipole_fshift=False,  # xtrack has no fshift
        backend=backend,
        **kwargs,
    )


def _track(seq_psb: Path, backend: str, knobs: dict[str, float], bpms: list[str], **kwargs):
    config = WorkerConfig(
        accelerator=_accelerator(seq_psb, backend, **kwargs), magnet_range="$start/$end"
    )
    plan = TrackRequest(
        geometry=TrackGeometry(start_bpm=bpms[0], end_bpm=bpms[-1]),
        observables=("x", "px"),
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
    result = engine.track(0, start_derivatives=False)
    order = [engine.knob_names.index(name) for name in sorted(knobs)]
    engine.close()
    return result, order


def test_grouped_quadrupole_knobs_match_madng(seq_psb: Path) -> None:
    """Horizontal one-pass tracking and its knob Jacobian (the vertical plane differs: soft edge)."""
    model = get_backend("madng").open_model(
        _accelerator(seq_psb, "madng", quadrupole_fringe=False), magnet_range="$start/$end"
    )
    names, bpms = list(model.knob_names), list(model.all_bpms)
    model.close()
    assert any("CELL" in name for name in names)
    rng = np.random.default_rng(1)
    knobs = {name: float(rng.uniform(-KNOB_SCALE, KNOB_SCALE)) for name in names}
    (madng, m_order), (xtrack, x_order) = (
        _track(seq_psb, b, knobs, bpms, quadrupole_fringe=False) for b in ("madng", "xtrack")
    )
    for o in ("x", "px"):
        np.testing.assert_allclose(xtrack.obs[o], madng.obs[o], rtol=0, atol=ORBIT_TOL)
    assert np.abs(madng.d_dk["x"]).max() > 1e-2
    np.testing.assert_allclose(
        xtrack.d_dk["x"][:, x_order], madng.d_dk["x"][:, m_order], rtol=0, atol=JACOBIAN_TOL
    )


def test_tilt_knob_is_refused_by_name(seq_psb: Path) -> None:
    """xtrack holds ``rot_s_rad`` as a plain double: the error names the knob and the field."""
    accelerator = _accelerator(seq_psb, "xtrack", misalignments={"quad": {"tilt"}})
    model = get_backend("xtrack").open_model(accelerator, magnet_range="$start/$end")
    names, bpms = list(model.knob_names), list(model.all_bpms)
    model.close()
    tilt = next(name for name in names if name.endswith(".tilt"))
    with pytest.raises(NotImplementedError, match=rf"{tilt}.*rot_s_rad"):
        _track(seq_psb, "xtrack", dict.fromkeys(names, 0.0), bpms, misalignments={"quad": {"tilt"}})


BEND_KNOB = "BR.BHZCELL3.dk0l"
BEND_JACOBIAN_TOL = 2e-8  # MAD-NG vs its own central differences: 4.8e-9 on 11.7


def _bend_orbit_jacobian(seq_psb: Path, backend: str):
    accelerator = PSB(
        ring=3,
        sequence_file=seq_psb,
        errors={"bend": {"k0"}},
        group_bends_by_cell=True,
        dipole_fshift=False,
        backend=backend,
    )
    model = get_backend(backend).open_model(accelerator, magnet_range="$start/$end")
    knobs = dict.fromkeys(model.knob_names, 0.0)
    model.close()
    knobs[BEND_KNOB] = 1e-4
    engine = get_backend(backend).ClosedOrbitEngine(
        WorkerConfig(accelerator=accelerator, magnet_range="$start/$end"),
        knobs,
        optics_names=[],
        orbit_coords=["x"],
        worker_id=0,
    )
    engine.set_pt(0.0)
    solution = engine.solve(["x"])
    column = list(engine.knob_names).index(BEND_KNOB)
    engine.close()
    return solution.values[0], solution.jacobian[0, :, column]


@pytest.mark.xfail(
    strict=True,
    reason="xtrack TPSA drops the k0 derivative in the bend edge (1.7e-3 on 11.7); XPASS = fixed",
)
def test_grouped_bend_orbit_jacobian_matches_madng(seq_psb: Path) -> None:
    """Closed orbit of a grouped PSB bend knob; the orbits agree to 5e-15 m."""
    madng, xtrack = (_bend_orbit_jacobian(seq_psb, b) for b in ("madng", "xtrack"))
    np.testing.assert_allclose(xtrack[0], madng[0], rtol=0, atol=1e-13)
    assert np.abs(madng[1]).max() > 1.0
    np.testing.assert_allclose(xtrack[1], madng[1], rtol=0, atol=BEND_JACOBIAN_TOL)
