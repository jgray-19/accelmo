"""Natural tunes of the tune prior and their knob derivatives, against twiss and the beta integral."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from accelmo.analysis.optics_comparison import (
    MAGNET_RANGE,
    PHASE_OBSERVABLES,
    FittedModel,
    solve_closed_twiss,
)
from accelmo.backend import get_backend
from accelmo.backend.madng import engines
from accelmo.backend.madng.session import MadInterface
from accelmo.backend.protocol import END_MARKER
from accelmo.fitting.worker import WorkerConfig
from accelmo.machine.accelerators import PSB

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.serial


def _beta_mean(beta: float, alpha: float, k: float, length: float) -> float:
    """Mean beta over a quadrupole of strength ``k`` (focusing > 0) from its entry optics."""
    s = np.linspace(0, length, 2001)
    w = np.sqrt(complex(k))
    c, sn = np.cos(w * s).real, (np.sin(w * s) / w).real
    values = beta * c**2 - 2 * alpha * c * sn + (1 + alpha**2) / beta * sn**2
    return float((values[:-1] + values[1:]).sum() / 2 / (len(s) - 1))


def test_tunes_and_derivatives(seq_psb: Path) -> None:
    accelerator = PSB(ring=3, sequence_file=str(seq_psb), errors={"quad": {"k1"}})
    iface = MadInterface(accelerator, create_knobs=True)
    knob = next(k for k in iface.knob_names if k.endswith(".dk1l"))
    quad = knob.removesuffix(".dk1l")
    iface.mad.send(f"""
    local tws = twiss{{sequence=loaded_sequence, observe=0}}
    local i
    for j = 1, #tws do if tws[j].name == '{quad}' then i = j break end end
    local e = loaded_sequence['{quad}']
    py:send({{tws.q1 % 1, tws.q2 % 1, tws[i-1].beta11, tws[i-1].alfa11,
              tws[i-1].beta22, tws[i-1].alfa22, e.k1, e.l}}, true)
    """)
    q1, q2, bx, ax, by, ay, k1, length = iface.mad.recv()

    model = get_backend("madng").RingTunes(accelerator, {}, [knob])
    tunes, slopes = model([0.0])

    np.testing.assert_allclose(tunes, [q1, q2], atol=1e-9)
    expected = [_beta_mean(bx, ax, k1, length), -_beta_mean(by, ay, -k1, length)]
    np.testing.assert_allclose(slopes[:, 0], np.array(expected) / (4 * np.pi), rtol=1e-5)


def test_tunes_and_derivatives_on_a_closed_orbit(seq_psb: Path, tmp_path: Path) -> None:
    """A corrector's orbit through a powered sextupole moves the tunes, and with every quadrupole."""
    accelerator = PSB(ring=3, sequence_file=str(seq_psb), errors={"quad": {"k1"}})
    state = {"kbr3xno311l1": 0.05, "BR3.DHZ2L4.kick": 2e-4}
    _names, values, jacobian, _, _ = solve_closed_twiss(
        accelerator,
        FittedModel("orbit", tmp_path, state),
        PHASE_OBSERVABLES,
        MAGNET_RANGE,
        observe=(END_MARKER,),
    )
    iface = MadInterface(accelerator, machine_state=state, create_knobs=True)
    knobs = list(iface.knob_names)
    iface.close()

    flat, _ = get_backend("madng").RingTunes(accelerator, {"kbr3xno311l1": 0.05}, knobs)(
        [0.0] * len(knobs)
    )
    tunes, slopes = get_backend("madng").RingTunes(accelerator, state, knobs)([0.0] * len(knobs))

    assert np.abs(tunes - flat).max() > 1e-6  # the orbit matters here
    np.testing.assert_allclose(tunes, values[:, -1] % 1, rtol=0, atol=1e-9)
    np.testing.assert_allclose(slopes, jacobian[:, -1], rtol=1e-6, atol=1e-9)


def test_no_tunes_without_a_stable_orbit(seq_psb: Path) -> None:
    """NaN makes the fit reject the step; the same model then still gives the tunes of a good one."""
    accelerator = PSB(ring=3, sequence_file=str(seq_psb), errors={"quad": {"k1"}})
    iface = MadInterface(accelerator, create_knobs=True)
    knob = next(k for k in iface.knob_names if k.endswith(".dk1l"))
    iface.close()
    model = get_backend("madng").RingTunes(accelerator, {}, [knob])
    before = model([0.0])
    lost = model([5.0])
    after = model([0.0])
    assert np.isnan(lost[0]).all() and np.isnan(lost[1]).all()
    np.testing.assert_array_equal(after[0], before[0])
    np.testing.assert_array_equal(after[1], before[1])


def test_no_tunes_when_the_orbit_search_loses_its_particle(seq_psb: Path) -> None:
    """A bend error that throws the beam out gives NaN, and the model then still gives the tunes of a good step."""
    accelerator = PSB(ring=3, sequence_file=str(seq_psb), errors={"bend": {"k0"}})
    iface = MadInterface(accelerator, create_knobs=True)
    knob = next(k for k in iface.knob_names if k.endswith(".dk0l"))
    iface.close()
    model = get_backend("madng").RingTunes(accelerator, {}, [knob])
    before = model([0.0])
    lost = model([0.1])
    after = model([0.0])
    assert np.isnan(lost[0]).all() and np.isnan(lost[1]).all()
    np.testing.assert_array_equal(after[0], before[0])


def test_derivatives_do_not_depend_on_the_sectors(
    seq_psb: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rolled quadrupoles on an orbit, knobs shared round the ring: the same derivatives in one sector and in many."""
    accelerator = PSB(
        ring=3,
        sequence_file=str(seq_psb),
        errors={"quad": {"k1"}},
        misalignments={"quad": {"tilt", "dy"}},
        group_quadrupoles_by_cell=True,
    )
    state = {"kbr3xno311l1": 0.05, "BR3.DHZ2L4.kick": 2e-4}
    iface = MadInterface(accelerator, create_knobs=True)
    knobs = [k for k in iface.knob_names if k.endswith((".dk1l", ".tilt"))]
    iface.close()
    values = np.random.default_rng(1).normal(0.0, 1e-3, len(knobs))

    monkeypatch.setattr(engines, "SECTOR_KNOBS", len(knobs))
    whole = get_backend("madng").RingTunes(accelerator, state, knobs)
    monkeypatch.setattr(engines, "SECTOR_KNOBS", 2)
    cut = get_backend("madng").RingTunes(accelerator, state, knobs)
    assert len(whole._sectors) == 1
    assert len(cut._sectors) > len(knobs) / 2
    tunes, slopes = whole(values)
    cut_tunes, cut_slopes = cut(values)

    np.testing.assert_allclose(cut_tunes, tunes, rtol=0, atol=1e-13)
    tilts = [k.endswith(".tilt") for k in knobs]
    for group in (np.array(tilts), ~np.array(tilts)):
        scale = np.abs(slopes[:, group]).max()
        assert scale > 0
        np.testing.assert_allclose(
            cut_slopes[:, group], slopes[:, group], rtol=0, atol=1e-10 * scale
        )


def test_orbit_knobs_and_momentum_move_the_tunes(seq_psb: Path) -> None:
    """Bends and quadrupole offsets act through the orbit in a sextupole: tunes and slopes as the closed twiss."""
    accelerator = PSB(
        ring=3,
        sequence_file=str(seq_psb),
        errors={"quad": {"k1"}, "bend": {"k0"}},
        misalignments={"quad": {"dy"}},
    )
    state = {"kbr3xno311l1": 0.05}
    pt = 1e-3
    iface = MadInterface(accelerator, machine_state=state, create_knobs=True)
    knobs = list(iface.knob_names)
    iface.close()
    values = np.random.default_rng(2).normal(0.0, 1e-4, len(knobs))
    engine = get_backend("madng").ClosedOrbitEngine(
        WorkerConfig(
            accelerator=accelerator, magnet_range=MAGNET_RANGE, machine_state=state, b2_errors=None
        ),
        dict(zip(knobs, values, strict=True)),
        optics_names=list(PHASE_OBSERVABLES),
        orbit_coords=[],
        worker_id=0,
        observe=(END_MARKER,),
    )
    try:
        engine.set_pt(pt)
        engine.set_knobs(dict(zip(knobs, values, strict=True)))
        solution = engine.solve(tuple(PHASE_OBSERVABLES))
        order = [list(engine.knob_names).index(k) for k in knobs]
    finally:
        engine.close()
    on_momentum, _ = get_backend("madng").RingTunes(accelerator, state, knobs)(values)
    tunes, slopes = get_backend("madng").RingTunes(accelerator, state, knobs, pt=pt)(values)

    assert np.abs(tunes - on_momentum).min() > 1e-4
    np.testing.assert_allclose(tunes, solution.values[:, -1] % 1, rtol=0, atol=1e-9)
    expected = solution.jacobian[:, -1][:, order]
    for suffix in (".dk1l", ".dk0l", ".dy"):
        group = np.array([k.endswith(suffix) for k in knobs])
        scale = np.abs(expected[:, group]).max()
        assert scale > 0, suffix
        np.testing.assert_allclose(
            slopes[:, group], expected[:, group], rtol=0, atol=1e-6 * scale, err_msg=suffix
        )
