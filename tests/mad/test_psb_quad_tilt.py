"""MAD-NG integration tests for PSB quadrupole tilt knobs.

A tilted quadrupole is a skew source: it couples the horizontal orbit and
dispersion into the vertical plane. The rotation is driven through the element's
own ``tilt``, the only route MAD-NG differentiates. The failure mode these tests guard is silence: a tilt
that never reaches the map raises nothing.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

import numpy as np
import pytest

from accelmo.backend import get_backend
from accelmo.backend.madng.session import MadInterface
from accelmo.fitting.worker import WorkerConfig
from accelmo.machine.accelerators import PSB

if TYPE_CHECKING:
    from pathlib import Path

    import pandas as pd

pytestmark = pytest.mark.serial

#: Tilt angle used throughout: clear of numerical noise, still in the linear regime.
TILT = 3e-3

TWISS_COLUMNS = ("name", "x", "y", "dx", "dy")

CORRECTOR_STATE = {"kbr3dvt3l4": 1e-4, "kbr3dhz2l4": 1e-4}
FD_STEP = 1e-6
#: Relative Jacobian-vs-finite-difference tolerance (measured 4e-6 for the first knob).
FD_TOLERANCE = 1e-4


def _twiss(iface: MadInterface) -> pd.DataFrame:
    """Twiss the currently loaded machine and return the coupled solution."""
    iface.mad.send("tilttws = twiss{sequence=loaded_sequence, observe=1, coupling=true}")
    return iface.mad.tilttws.to_df(columns=list(TWISS_COLUMNS)).set_index("name")


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(values, dtype=float) ** 2)))


def _tilt_knobs(iface: MadInterface) -> list[str]:
    return [k for k in iface.knob_names if k.endswith(".tilt")]


def _matching_quadrupoles(iface: MadInterface) -> dict[str, float]:
    """Return ``k1`` for every quadrupole matching the PSB quadrupole pattern."""
    iface.mad.send(f"""
    local k1_by_name = {{}}
    for i, e in loaded_sequence:siter(magnet_range) do
        if e.kind == "quadrupole" and e.name:match("{PSB.PATTERN_QUADRUPOLE}") then
            k1_by_name[e.name] = e.k1
        end
    end
    {iface.py_name}:send(k1_by_name, true)
    """)
    return {name: float(k1) for name, k1 in iface.mad.recv().items()}


@pytest.fixture(scope="function")
def tilt_iface(seq_psb: Path) -> MadInterface:
    """Interface for PSB ring 3 with quadrupole tilt knobs enabled."""
    accelerator = PSB(ring=3, sequence_file=seq_psb, misalignments={"quad": {"tilt"}})
    iface = MadInterface(accelerator=accelerator, discard_mad_output=True, create_knobs=True)
    yield iface
    with contextlib.suppress(Exception):
        del iface


def test_tilt_knob_is_equivalent_to_a_dpsi_misalignment(
    seq_psb: Path, tilt_iface: MadInterface
) -> None:
    """Driving a tilt knob reproduces the same rotation entered as ``misalign.dpsi``.

    ``misalign.dpsi`` is MAD-NG's independent implementation of the same
    rotation, so agreeing with it checks the knob does the right thing and not
    merely *something*.
    """
    knobs = _tilt_knobs(tilt_iface)
    assert len(knobs) > 2, f"expected a tilt knob per powered quadrupole, got {knobs}"

    rng = np.random.default_rng(0)
    tilts = {knob: float(v) for knob, v in zip(knobs, rng.normal(0.0, TILT, len(knobs)))}
    tilt_iface.update_knob_values(tilts)
    tilted = _twiss(tilt_iface)

    # The knob moved the machine, into the regime the measurement lives in.
    assert _rms(tilted["dy"]) > 0.05, (
        f"tilting {len(knobs)} quadrupoles by {TILT} rad rms produced only "
        f"{_rms(tilted['dy']):.3e} m of vertical dispersion; the knob looks inert"
    )

    # And it moved it the way the same rotation as a misalignment does.
    reference_iface = MadInterface(
        accelerator=PSB(ring=3, sequence_file=seq_psb), discard_mad_output=True
    )
    try:
        for knob, value in tilts.items():
            element = knob.removesuffix(".tilt")
            reference_iface.mad.send(
                f"loaded_sequence['{element}'].misalign = {{dpsi = {value:.15e}}}"
            )
        misaligned = _twiss(reference_iface)
    finally:
        with contextlib.suppress(Exception):
            del reference_iface

    for column in ("x", "y", "dx", "dy"):
        assert np.allclose(tilted[column], misaligned[column], rtol=0, atol=1e-12), (
            f"'{column}' from the tilt knob differs from a dpsi misalignment by up to "
            f"{np.max(np.abs(tilted[column] - misaligned[column])):.3e}"
        )


def test_tilt_jacobian_at_zero_matches_finite_difference(seq_psb: Path) -> None:
    """Every tilt knob at exactly zero still has a Jacobian column, equal to a finite difference.

    A rotation of zero angle that MAD-NG dropped would give an identically zero column.
    """
    accelerator = PSB(ring=3, sequence_file=seq_psb, misalignments={"quad": {"tilt"}})
    config = WorkerConfig(
        accelerator=accelerator, magnet_range="$start/$end", machine_state=CORRECTOR_STATE
    )
    backend = get_backend("madng")
    model = backend.open_model(accelerator, magnet_range="$start/$end")
    knobs = dict.fromkeys(model.knob_names, 0.0)
    model.close()
    engine = backend.ClosedOrbitEngine(
        config, knobs, optics_names=[], orbit_coords=["x", "y"], worker_id=0
    )
    engine.set_pt(0.0)
    try:
        engine.set_warm_start("base")
        base = engine.solve(["y", "x"], jacobian=True)
        jac = np.asarray(base.jacobian)
        assert jac.shape[-1] == len(engine.knob_names) > 2
        assert not (np.abs(jac).max(axis=(0, 1)) == 0).any(), "a tilt knob has a zero column"
        for k in (0, len(engine.knob_names) // 2, len(engine.knob_names) - 1):
            engine.set_knobs({**knobs, engine.knob_names[k]: FD_STEP})
            engine.set_warm_start(f"shift{k}")
            shifted = engine.solve(["y", "x"], jacobian=False)
            fd = (np.asarray(shifted.values) - np.asarray(base.values)) / FD_STEP
            column = jac[..., k]
            assert np.abs(fd).max() > 1e-6, f"{engine.knob_names[k]} moves nothing"
            assert np.abs(column - fd.reshape(column.shape)).max() < FD_TOLERANCE * np.abs(fd).max()
    finally:
        engine.close()


def test_tilt_knobs_leave_vertical_offsets_working(seq_psb: Path) -> None:
    """Enabling tilts does not cost the quadrupoles their ``dy`` knobs.

    The two reach the element by different routes, and the ``misalign`` table
    ``dy`` uses is replaced wholesale whenever it is built.
    """
    accelerator = PSB(ring=3, sequence_file=seq_psb, misalignments={"quad": {"dy", "tilt"}})
    iface = MadInterface(accelerator=accelerator, discard_mad_output=True, create_knobs=True)
    try:
        dy_knobs = [k for k in iface.knob_names if k.endswith(".dy")]
        assert dy_knobs and _tilt_knobs(iface)

        nominal = _twiss(iface)
        assert _rms(nominal["y"]) < 1e-9, "the seeded machine should have no vertical orbit"

        iface.update_knob_values({dy_knobs[0]: 1e-4})
        offset = _twiss(iface)
        assert _rms(offset["y"]) > 1e-6, (
            f"100 um of dy produced only {_rms(offset['y']):.3e} m of vertical orbit "
            "alongside the tilt knobs"
        )
    finally:
        with contextlib.suppress(Exception):
            del iface


def test_tilt_knobs_are_off_by_default(seq_psb: Path) -> None:
    """Quadrupole ``tilt`` misalignments default off, and enabling it adds nothing but tilts.

    Compared on the full ordered knob list, so existing fits are unaffected.
    """

    def knob_names(**kwargs) -> list[str]:
        iface = MadInterface(
            accelerator=PSB(ring=3, sequence_file=seq_psb, **kwargs),
            discard_mad_output=True,
            create_knobs=True,
        )
        try:
            return list(iface.knob_names)
        finally:
            with contextlib.suppress(Exception):
                del iface

    baseline = knob_names(errors={"quad": {"k1"}}, misalignments={"quad": {"dy"}})
    assert baseline, "the baseline configuration should produce knobs"
    assert not [k for k in baseline if k.endswith(".tilt")]

    with_tilts = knob_names(errors={"quad": {"k1"}}, misalignments={"quad": {"dy", "tilt"}})
    assert [k for k in with_tilts if not k.endswith(".tilt")] == baseline
    assert [k for k in with_tilts if k.endswith(".tilt")]


def test_unpowered_quadrupoles_get_no_tilt_knob(
    tilt_iface: MadInterface,
) -> None:
    """Tilting a quadrupole with no gradient does nothing, so it gets no knob."""
    k1_by_name = _matching_quadrupoles(tilt_iface)
    assert k1_by_name, "no quadrupoles matched the PSB pattern; test is vacuous"

    powered = {name for name, k1 in k1_by_name.items() if k1 != 0.0}
    knobbed = {knob.removesuffix(".tilt") for knob in _tilt_knobs(tilt_iface)}
    assert knobbed == powered, (
        f"tilt knobs disagree with the powered quadrupoles: {sorted(knobbed ^ powered)}"
    )
