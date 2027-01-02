"""The orbit-only path: ``cofind`` plus one parametric ``track`` instead of ``twiss``.

``twiss`` also normalises the parametric one-turn map and fills every optical-function
column, none of which an x/y observable reads. When only orbit coordinates are observed
the worker calls ``compute_closed_orbit`` (``mad_scripts/closed_orbit``), which finds the
closed orbit with ``cofind`` and tracks once a first-order map already seeded with the
closed orbit's knob dependence ``dX0/dk = (I-R)^-1 dM/dk``.

What has to hold, test by test:

``test_orbit_only_path_matches_twiss``
    The whole point of the substitution: the orbit and its knob Jacobian equal what
    ``twiss`` returns, for every steering family and every orbit coordinate, at a non-zero
    momentum where the orbit is dispersive. (The finite-difference test in
    ``test_closed_twiss_derivatives`` separately pins the Jacobian to an independent twiss.)

``test_orbit_only_map_is_first_order``
    ``d(orbit)/d(knob)`` is a pure-parameter monomial, order 1, so ``mo=1`` suffices; the
    optics path still needs ``mo=2``.

``test_worker_picks_the_solver_from_its_observables``
    Any optical function -- including phase advance -- keeps ``twiss``.

``test_lost_closed_orbit_is_reported_and_recovered_from``
    A knob setting with no closed orbit returns ``false`` (which the optimiser turns into a
    backtrack) and leaves no state behind: the next call at sane knobs succeeds.

``test_orbit_only_fit_reproduces_the_measured_orbit``
    End to end through the real fitter.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np
import pytest

from accelmo.backend import get_backend
from accelmo.backend.madng import MadInterface
from accelmo.backend.madng.scripts import CLOSED_ORBIT_SCRIPT, OPTICS_SCRIPT, PYTHON_IN_MAD
from accelmo.fitting.worker import WorkerConfig
from accelmo.machine.accelerators import PSB
from tests.support.closed_twiss import (
    DELTAS,
    _fake_measurement,
    _fitted,
    _knob_names,
    assert_map_of_noise_free_data,
)
from tests.support.cofind import COORDS, _send_init, _solve

if TYPE_CHECKING:
    from pathlib import Path

    from pymadng import MAD

pytestmark = pytest.mark.serial


@pytest.mark.slow
@pytest.mark.parametrize(
    ("family", "delta"),
    [("dx", 3e-3), ("dy", 3e-3), ("tilt", 3e-3), ("dx", 0.0)],
    ids=["dx", "dy", "tilt", "dx-on-momentum"],
)
def test_orbit_only_path_matches_twiss(seq_psb: Path, family: str, delta: float) -> None:
    """Orbit values and knob Jacobians from cofind+track equal those from twiss."""
    kwargs = {"misalignments": {"quad": {family}}}
    iface = MadInterface(
        PSB(ring=3, sequence_file=seq_psb, **kwargs), py_name=PYTHON_IN_MAD, create_knobs=True
    )
    knobs = [k for k in iface.knob_names if k != "pt"][:6]
    # Ask twiss for one optical function so the map is order 2 and both solvers can run
    # on the very same damap definition; the orbit path ignores the optics column.
    _send_init(iface, knobs, ["beta11_"], delta)

    names_orbit, orbit_orbit, jac_orbit = _solve(iface.mad, "compute_closed_orbit", len(knobs))
    names_twiss, orbit_twiss, jac_twiss = _solve(iface.mad, "compute_closed_twiss", len(knobs))

    assert names_orbit == names_twiss, "the two paths must observe the same BPMs in order"
    for coord in COORDS:
        orbit_scale = max(1e-12, float(np.max(np.abs(orbit_twiss[coord]))))
        jac_scale = max(1e-12, float(np.max(np.abs(jac_twiss[coord]))))
        assert np.max(np.abs(orbit_orbit[coord] - orbit_twiss[coord])) < 1e-8 * max(
            orbit_scale, 1e-3
        ), f"closed orbit {coord} differs between cofind+track and twiss"
        assert np.max(np.abs(jac_orbit[coord] - jac_twiss[coord])) < 1e-8 * max(jac_scale, 1e-3), (
            f"d({coord})/d(knob) differs between cofind+track and twiss"
        )

    # Not vacuous: the family must actually steer the plane it drives.
    driven = "x" if family == "dx" else "y"
    assert np.max(np.abs(jac_twiss[driven])) > 1e-2


def _map_order(mad: MAD) -> int:
    mad.send(f"{PYTHON_IN_MAD}:send(x0map:maxord())")
    return int(mad.recv())


def test_orbit_only_map_is_first_order(seq_psb: Path) -> None:
    """The closed-orbit engine needs mo=1; the optics engine mo=2."""
    config = WorkerConfig(
        accelerator=PSB(ring=3, sequence_file=seq_psb, errors={"quad": {"k1"}}),
        magnet_range="$start/$end",
    )
    names = _knob_names(seq_psb, {"errors": {"quad": {"k1"}}})
    knobs = dict.fromkeys(names, 0.0)
    backend = get_backend("madng")
    for engine, expected in (
        (backend.ClosedOrbitEngine(config, knobs, orbit_coords=["x"], worker_id=0), 1),
        (backend.OpticsEngine(config, knobs, optics_names=["betx"]), 2),
    ):
        assert _map_order(engine.session.mad) == expected, type(engine).__name__
        engine.close()


def test_every_solver_pins_the_integrator_method() -> None:
    """cofind, track and twiss each take their own ``method``; none may fall back to a default."""
    script = CLOSED_ORBIT_SCRIPT + OPTICS_SCRIPT
    assert re.search(r"^orbit_method = 6\b", script, flags=re.MULTILINE)
    for command in ("twiss", "cofind", "track"):
        blocks = re.findall(rf"\b{command}\s*\{{(.*?)\}}", script, flags=re.DOTALL)
        assert blocks, f"no {command}{{}} call found in the init script"
        for block in blocks:
            assert re.search(r"method\s*=\s*orbit_method\b", block), f"{command} call lacks method"


@pytest.mark.slow
def test_lost_closed_orbit_is_reported_and_recovered_from(seq_psb: Path) -> None:
    """No closed orbit -> ``false`` from both solvers; the next sane call still works.

    The optimiser turns the ``false`` into a NaN loss and backtracks, so it must be
    reported, and it must not poison the call that follows.

    A linear lattice always has a closed orbit, even an optically unstable one, so knob
    values cannot force a loss short of crashing MAD-NG. A momentum deviation of
    ``pt = 10`` does. ``x0map.pt`` is the one lever both solvers read (``compute_closed_orbit``
    seeds its plain ``cofind`` from it alone), so it hits them identically.
    """
    kwargs = {"misalignments": {"quad": {"dx"}}}
    iface = MadInterface(
        PSB(ring=3, sequence_file=seq_psb, **kwargs), py_name=PYTHON_IN_MAD, create_knobs=True
    )
    mad = iface.mad
    _send_init(iface, [next(k for k in iface.knob_names if k != "pt")], ["beta11_"], 0.0)

    for solver in ("compute_closed_orbit", "compute_closed_twiss"):
        mad.send("x0map.pt:set0(10)")
        mad.send(f"{solver}()")
        assert not mad.recv(), f"{solver} should report a lost closed orbit from x0 = 10 m"

        mad.send("x0map.pt:set0(0)")
        mad.send(f"{solver}()")
        assert mad.recv(), f"{solver} did not recover after a lost closed orbit"
    del iface


@pytest.mark.slow
def test_orbit_only_fit_reproduces_the_measured_orbit(seq_psb: Path) -> None:
    """A real closed-twiss fit on x alone, run through cofind+track.

    48 horizontal misalignments against 3 x 16 orbit points is under-determined, so the prior
    (the width the truth is drawn from) sets the unseen directions: the fit must be the
    Gaussian posterior mean and reproduce the orbit within the MAP chi² bound.
    """
    kwargs = {"misalignments": {"quad": {"dx"}}}
    knobs = _knob_names(seq_psb, kwargs)
    rng = np.random.default_rng(3)
    truth = {k: float(v) for k, v in zip(knobs, rng.uniform(-5e-5, 5e-5, len(knobs)))}

    measurements = {d: _fake_measurement(seq_psb, truth, d, kwargs) for d in DELTAS}
    measured_rms = float(np.sqrt(np.mean(measurements[0.0]["X"] ** 2)))
    assert measured_rms > 1e-4, f"injected misalignments only gave {measured_rms:.1e} m rms orbit"

    fitted, fitter = _fitted(seq_psb, measurements, ("x",), kwargs, {"dx": 5e-5 / np.sqrt(3)})
    x_chi2 = sum(
        float(
            np.sum(((_fake_measurement(seq_psb, fitted, d, kwargs)["X"] - m["X"]) / m["ERRX"]) ** 2)
        )
        for d, m in measurements.items()
    )
    assert_map_of_noise_free_data(fitter, fitted, truth, x_chi2)
