"""What xtrack lacks of MAD-NG 1.2.0 (``docs/backends.rst``, "xtrack against MAD-NG 1.2.0").

Every test here is a strict xfail at the bound the codes met before MAD-NG 1.2.0, so it fails
the suite when xtrack gains the physics; then tighten the matching tolerances in
``test_xtrack_backend.py`` and ``test_mixed_plain_tracking.py``, and delete the test. The
single-quadrupole control (fringe off) shows the xtrack TPSA derivative is otherwise exact.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import madng_tpsa
import numpy as np
import pytest
import xtrack as xt
import xtrack.tpsa as xtpsa
from xtrack.tpsa._knobs import KnobParameters

from tests.backend.test_mixed_plain_tracking import (
    EXACT_TOL,
    _assert_within,
    _closure_diffs,
    _forward_diffs,
)
from tests.backend.test_xtrack_backend import (
    _assert_observables,
    _both_tracks,
    _knob_names,
    _orbit,
    _tpsa_equals_differences,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.serial


@pytest.mark.xfail(
    strict=True,
    reason="xtrack has no MAD-NG 1.2.0 dipole fringe orbit shift (fshift); XPASS = xtrack has it",
)
def test_madng_fshift_not_in_xtrack(seq_psb: Path) -> None:
    """With fshift on, MAD-NG's closed orbit differs from xtrack's by ~1e-7 m (measured 2e-7)."""
    knobs = dict.fromkeys(_knob_names(seq_psb, "madng")[0], 0.0)
    madng = _orbit(seq_psb, "madng", {"kbr3dhz2l4": 1e-4}, knobs, dipole_fshift=True)
    xtrack = _orbit(seq_psb, "xtrack", {"kbr3dhz2l4": 1e-4}, knobs)
    np.testing.assert_allclose(xtrack.values[0], madng.values[0], rtol=0, atol=1e-10)


@pytest.mark.xfail(
    strict=True,
    reason="xtrack has no MAD-NG 1.2.0 dipole soft-edge y^3 term; XPASS = xtrack has it",
)
def test_madng_soft_edge_y3_not_in_xtrack(seq_psb: Path) -> None:
    """Vertical tracking at the bound of MAD-NG 1.1."""
    _assert_observables(seq_psb, ("y", "py"), 2e-9)


@pytest.mark.xfail(
    strict=True,
    reason="xtrack TPSA drops the k1 derivative of the quadrupole edge fringe; XPASS = fixed",
)
def test_xtrack_jacobian_matches_madng(seq_psb: Path) -> None:
    """d(coordinate)/d(knob) of both codes at the bound of the fringe-free lattice."""
    (madng, m_order), (xtrack, x_order) = _both_tracks(seq_psb)
    for o in ("x", "px", "y", "py"):
        np.testing.assert_allclose(
            xtrack.d_dk[o][:, x_order], madng.d_dk[o][:, m_order], rtol=0, atol=2e-8
        )


@pytest.mark.xfail(
    strict=True,
    reason="xtrack TPSA drops the k1 derivative of the quadrupole edge fringe; XPASS = fixed",
)
def test_xtrack_derivatives_equal_its_differences(seq_psb: Path) -> None:
    """The same check on xtrack; measured 3.3e-8 against the 1e-8 bound with the fringe on."""
    _tpsa_equals_differences(seq_psb, "xtrack")


QUAD_K1, QUAD_LENGTH, QUAD_START = 0.8, 0.6, [2e-3, 1e-4, -2e-3, 5e-5]
QUAD_REFERENCE = {"p0c": 1.0e9, "mass0": 938.272e6, "q0": 1}


def _single_quadrupole(fringe: bool) -> xt.Line:
    """One thick quadrupole, k1 a line variable, with the model settings of ``XtrackModel``."""
    env = xt.Environment()
    env.vars["kq"] = QUAD_K1
    env.new("q", "Quadrupole", length=QUAD_LENGTH, k1="kq")
    line = env.new_line(components=["q"])
    line.particle_ref = xt.Particles(**QUAD_REFERENCE)
    line.configure_quadrupole_model(
        model="mat-kick-mat-exact", integrator="yoshida-6", num_multipole_kicks=28
    )
    line["q"].edge_entry_active = line["q"].edge_exit_active = fringe
    line.build_tracker()
    return line


def _quadrupole_derivative_error(fringe: bool) -> float:
    """Largest |TPSA - central difference| of d(x, px, y, py)/d(k1) through one quadrupole."""
    line = _single_quadrupole(fringe)
    x, px, y, py = QUAD_START

    def plain(kq: float) -> np.ndarray:
        line.vars["kq"] = kq
        p = line.build_particles(x=x, px=px, y=y, py=py)
        line.track(p)
        return np.array([p.x[0], p.px[0], p.y[0], p.py[0]])

    step = 1e-6
    fd = (plain(QUAD_K1 + step) - plain(QUAD_K1 - step)) / (2 * step)
    line.vars["kq"] = QUAD_K1
    descriptor = madng_tpsa.Descriptor(6, 1, num_params=1, param_order=1)
    knobs = KnobParameters(line, ["kq"], descriptor)
    knobs.apply([QUAD_K1])
    p = xtpsa.ParticlesTpsa(
        order=1, descriptor=descriptor, x=x, px=px, y=y, py=py, zeta=0.0, ptau=0.0, **QUAD_REFERENCE
    )
    line.track(p)
    tpsa = np.array([p.param_jacobian()[i][0] for i in range(4)])
    knobs.apply_doubles([QUAD_K1])
    assert np.abs(fd).max() > 1e-4
    return float(np.abs(tpsa - fd).max())


def test_quadrupole_tpsa_derivative_without_fringe() -> None:
    """Control: without the edge fringe the xtrack TPSA derivative is exact (measured 1.5e-12)."""
    assert _quadrupole_derivative_error(fringe=False) < 1e-11


@pytest.mark.xfail(
    strict=True,
    reason="xtrack TPSA drops the k1 derivative of the quadrupole edge fringe; XPASS = fixed",
)
def test_quadrupole_tpsa_derivative_with_fringe() -> None:
    """Measured 5.3e-9: each edge keeps about half of its fringe derivative."""
    assert _quadrupole_derivative_error(fringe=True) < 1e-11


@pytest.mark.xfail(
    strict=True,
    reason="xtrack has no MAD-NG 1.2.0 dipole soft-edge y^3 term; XPASS = xtrack has it",
)
@pytest.mark.parametrize("closure", [False, True])
def test_madng_soft_edge_not_in_xtrack_plain(seq_psb: Path, closure: bool) -> None:
    """The plain-tracking comparisons at the original 3e-11 bound."""
    if closure:
        _assert_within(_closure_diffs(seq_psb, 1, 0, 0), EXACT_TOL)
    else:
        _assert_within(_forward_diffs(seq_psb, 0, 0), EXACT_TOL)
