"""Closed-twiss worker observables and derivatives against independent twisses."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from accelmo.backend.madng import MadInterface
from accelmo.backend.madng.engines import read_orbit_only
from accelmo.backend.madng.scripts import (
    CLOSED_ORBIT_SCRIPT,
    KNOBS,
    OPTICS_SCRIPT,
    PYTHON_IN_MAD,
)
from accelmo.machine.accelerators import PSB
from tests.support.closed_twiss import (
    _fake_measurement,
    _knob_names,
)

if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.serial


@pytest.mark.slow
def test_observables_are_consistent_with_an_independent_twiss(seq_psb: Path) -> None:
    """Worker observables match a plain twiss, and their derivatives match finite differences.

    ``trkopt`` names carry the knob monomial in the name string, so a mis-built
    monomial would silently return a different derivative (or the value itself).
    Checking against central differences of an ordinary twiss pins the encoding
    down independently of the fit.
    """
    kwargs = {"errors": {"quad": {"k1"}}}
    knobs = _knob_names(seq_psb, kwargs)[:3]

    # The init script talks to the MAD-side object under the name the workers
    # give it, so the interface has to be built the same way here.
    iface = MadInterface(
        PSB(ring=3, sequence_file=seq_psb, **kwargs), py_name=PYTHON_IN_MAD, create_knobs=True
    )
    mad = iface.mad
    mad["knob_names"] = knobs
    names = ["beta11_", "dx_", "mu1_"]
    columns = names + [
        f"{name}{'0' * i}1{'0' * (len(knobs) - i - 1)}" for name in names for i in range(len(knobs))
    ]
    mad["optics_columns"] = columns
    mad["orbit_coords"] = []
    mad["map_order"] = 2
    mad["fit_pt"] = False
    mad.send(
        "\n".join(
            line
            for line in OPTICS_SCRIPT.splitlines()
            if line.strip() and not line.strip().startswith(("--", "!"))
        )
    )
    mad.send("compute_closed_twiss()")
    assert mad.recv(), "parametric closed twiss failed on the nominal machine"
    frame = mad.closed_tbl.to_df(columns=["name", *columns])

    # Values must equal an ordinary twiss of the same machine.
    reference = _fake_measurement(seq_psb, dict.fromkeys(knobs, 0.0), 0.0, kwargs)
    assert np.allclose(frame["beta11_"], reference["BETX"], rtol=1e-10)
    assert np.allclose(frame["dx_"], reference["DX"], rtol=1e-10)

    # Derivatives must equal central differences of that twiss.
    step = 1e-6
    for i, knob in enumerate(knobs):
        forward = _fake_measurement(seq_psb, {knob: step}, 0.0, kwargs)
        backward = _fake_measurement(seq_psb, {knob: -step}, 0.0, kwargs)
        column = f"beta11_{'0' * i}1{'0' * (len(knobs) - i - 1)}"
        analytic = frame[column].to_numpy(dtype=float)
        numeric = (forward["BETX"].to_numpy() - backward["BETX"].to_numpy()) / (2 * step)
        scale = float(np.max(np.abs(numeric)))
        assert np.max(np.abs(analytic - numeric)) < 1e-5 * scale, (
            f"d(beta11)/d({knob}) disagrees with finite differences"
        )
    del iface


def _analytic_orbit_jacobian(
    seq_psb: Path, kwargs: dict, delta: float, n_knobs: int = 3
) -> tuple[list[str], dict[str, np.ndarray]]:
    """Return the first ``n_knobs`` knobs and d(orbit)/d(knob) from ``compute_closed_orbit``.

    No optics columns are requested, so this is the orbit-only path: ``cofind`` and one
    parametric ``track`` on a first-order map, not ``twiss``.
    """
    iface = MadInterface(
        PSB(ring=3, sequence_file=seq_psb, **kwargs), py_name=PYTHON_IN_MAD, create_knobs=True
    )
    mad = iface.mad
    knobs = [k for k in iface.knob_names if k != "pt"][:n_knobs]
    mad["knob_names"] = knobs
    mad["optics_columns"] = []
    mad["orbit_coords"] = ["x", "y"]
    mad["map_order"] = 1
    mad["fit_pt"] = False
    mad["nbpms"] = len(iface.all_bpms)
    mad.send(KNOBS.read_text())
    mad.send(
        "\n".join(
            line
            for line in CLOSED_ORBIT_SCRIPT.splitlines()
            if line.strip() and not line.strip().startswith(("--", "!"))
        )
    )
    # Momentum is a pinned input on the parametric map, as in the worker; never a knob.
    mad.send(f"x0map.pt:set0({delta:.15e})")
    mad.send("compute_closed_orbit()")
    assert mad.recv(), "parametric closed orbit failed on the nominal machine"
    _, _, jac = read_orbit_only(mad, 2, len(knobs))
    jacobian = {"X": jac[0], "Y": jac[1]}
    del iface
    return knobs, jacobian


@pytest.mark.slow
@pytest.mark.parametrize(
    ("family", "driven", "delta", "step", "rtol", "null_is_exact"),
    [
        ("dx", "X", 0.0, 1e-7, 1e-6, True),
        ("dy", "Y", 0.0, 1e-7, 1e-6, True),
        ("tilt", "Y", 3e-3, 1e-6, 1e-5, False),
    ],
    ids=["dx", "dy", "tilt"],
)
def test_orbit_jacobian_matches_finite_differences(
    seq_psb: Path,
    family: str,
    driven: str,
    delta: float,
    step: float,
    rtol: float,
    null_is_exact: bool,
) -> None:
    """d(closed orbit)/d(knob) from the saved map equals central differences of a twiss.

    Covers every steering family: they reach the map by different routes
    (translation vs rotation) and a wrong Jacobian raises nothing. The off-plane
    column is checked too - exactly zero for a misalignment, second order in the
    angle for a tilt, which is why it needs ``pt != 0`` to steer at all.
    """
    kwargs = {"misalignments": {"quad": {family}}}
    null = "Y" if driven == "X" else "X"
    knobs, analytic = _analytic_orbit_jacobian(seq_psb, kwargs, delta)

    for i, knob in enumerate(knobs):
        forward = _fake_measurement(seq_psb, {knob: step}, delta, kwargs)
        backward = _fake_measurement(seq_psb, {knob: -step}, delta, kwargs)
        numeric = {
            plane: (forward[plane].to_numpy() - backward[plane].to_numpy()) / (2 * step)
            for plane in ("X", "Y")
        }

        scale = float(np.max(np.abs(numeric[driven])))
        assert scale > 1e-4, f"{knob} barely moves the {driven} orbit; test is vacuous"
        # Tolerance is the finite-difference floor: cancellation noise on a
        # derivative of order `scale`.
        assert np.max(np.abs(analytic[driven][:, i] - numeric[driven])) < rtol * scale, (
            f"d({driven})/d({knob}) disagrees with finite differences"
        )

        if null_is_exact:
            # A misalignment in one plane steers nothing in the other.
            assert np.allclose(numeric[null], 0.0, atol=1e-9)
            assert np.allclose(analytic[null][:, i], 0.0, atol=1e-12), (
                f"d({null})/d({knob}) should be identically zero for a misalignment"
            )
        else:
            # The off-plane response is second order in the angle, so at the 1e-9 rad
            # seed both derivatives are ~1e-10, below cofind's convergence noise.
            assert np.max(np.abs(numeric[null])) < 1e-6 * scale
            assert np.max(np.abs(analytic[null][:, i])) < 1e-6 * scale, (
                f"d({null})/d({knob}) is not second order in the tilt angle"
            )


def test_closed_twiss_engine_pins_the_method():
    """The engine bypasses ``run_twiss`` and must pin the integrator itself."""
    script = OPTICS_SCRIPT
    assert "method   = orbit_method" in script
