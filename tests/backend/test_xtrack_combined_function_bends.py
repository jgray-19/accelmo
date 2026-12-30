"""The xtrack backend against MAD-NG on a ring of sliced combined-function dipoles."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from pymadng_utils.physics import particle_mass

from accelmo.backend import get_backend
from accelmo.backend.protocol import TrackGeometry, TrackRequest
from accelmo.fitting.worker import WorkerConfig
from accelmo.machine.accelerators.base import Accelerator, MagnetFamily

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.serial

CELLS = 8
CELL_LENGTH = 4.0
# Entry, middle and exit slice: only the outer faces of the dipole keep their fringe
SLICES = (
    "fint=0.5, fintx=0.0, kill_exi_fringe=true",
    "fint=0.0, fintx=0.0, kill_ent_fringe=true, kill_exi_fringe=true",
    "fint=0.0, fintx=0.5, kill_ent_fringe=true",
)


class Ring(Accelerator):
    FAMILIES = {
        "quad": MagnetFamily(
            {"quadrupole": "^Q[FD]%d+$"}, errors=frozenset({"k1"}), nonzero_attr="k1"
        )
    }
    seq_name = "ring"
    tune_variables = ("kqf", "kqd")
    tune_integers = (1, 1)

    def __init__(self, sequence_file: Path, backend: str, multipoles: str, fringe: bool = False):
        super().__init__(
            sequence_file,
            energy=0.1 + particle_mass("proton"),
            particle="proton",
            bpm_pattern="^BPM%d+$",
        )
        self.multipoles = multipoles
        self.fringe = fringe
        self.configure_fit(
            errors={"quad": {"k1"}},
            misalignments=None,
            optimise_energy=False,
            custom_knobs_to_optimise=None,
            backend=backend,
            dipole_fshift=False,
            quadrupole_fringe=fringe,
            dipole_mult_fringe=fringe,
        )

    def copy_with(self, **overrides):
        return Ring(self.sequence_file, self.backend, self.multipoles, self.fringe)

    @staticmethod
    def infer_monitor_plane(bpm_name):
        return "HV"


def _sequence(path: Path, multipoles: str) -> Path:
    angle = 2 * np.pi / (CELLS * len(SLICES))
    lines, placed = ["kqf = 1.2;", "kqd = -1.1;", "k_h = 0.0;", "k_v = 0.0;"], []
    for c in range(CELLS):
        start = c * CELL_LENGTH
        lines += [
            f"qf{c}: quadrupole, l=0.3, k1 := kqf;",
            f"qd{c}: quadrupole, l=0.3, k1 := kqd;",
            f"bpm{c}: monitor;",
        ]
        placed += [f"qf{c}, at={start + 0.2};", f"bpm{c}, at={start + 0.5};"]
        if c == 0:
            lines.append("kick: kicker, hkick := k_h, vkick := k_v;")
            placed.append(f"kick, at={start + 0.7};")
        for i, faces in enumerate(SLICES):
            lines.append(
                f"b{c}_{i}: sbend, l=0.4, angle={angle}, hgap=0.04, {multipoles}, {faces};"
            )
            placed.append(f"b{c}_{i}, at={start + 1.0 + 0.4 * i};")
        placed.append(f"qd{c}, at={start + 3.0};")
    path.write_text(
        "\n".join(
            [*lines, f"ring: sequence, l={CELLS * CELL_LENGTH};", *placed, "endsequence;", ""]
        )
    )
    return path


def _track(sequence: Path, backend: str, multipoles: str, fringe: bool = False):
    accelerator = Ring(sequence, backend, multipoles, fringe)
    model = get_backend(backend).open_model(accelerator, magnet_range="$start/$end")
    bpms, knobs = list(model.all_bpms), dict.fromkeys(model.knob_names, 0.0)
    model.close()
    plan = TrackRequest(
        geometry=TrackGeometry(start_bpm=bpms[0], end_bpm=bpms[-1]),
        observables=("x", "px", "y", "py"),
        batch_size=2,
        num_batches=1,
        validation=False,
        file_index=0,
        turn_offset=0,
    )
    config = WorkerConfig(accelerator=accelerator, magnet_range="$start/$end")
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


@pytest.mark.parametrize("multipoles", ["k1=-0.3", "k1=0.0, knl={0, -0.12}"])
def test_tracking_and_derivatives_match_madng(tmp_path: Path, multipoles: str) -> None:
    sequence = _sequence(tmp_path / "ring.seq", multipoles)
    (madng, i), (xtrack, j) = (_track(sequence, b, multipoles) for b in ("madng", "xtrack"))
    for plane in ("x", "px", "y", "py"):
        np.testing.assert_allclose(xtrack.obs[plane], madng.obs[plane], rtol=0, atol=1e-8)
        np.testing.assert_allclose(
            xtrack.d_dk[plane][:, j], madng.d_dk[plane][:, i], rtol=0, atol=1e-5
        )
    assert np.abs(madng.obs["x"]).max() > 1e-3


def test_multipole_fringes_match_madng(tmp_path: Path) -> None:
    sequence = _sequence(tmp_path / "ring.seq", "k1=-0.3")
    madng, xtrack = (_track(sequence, b, "k1=-0.3", fringe=True)[0] for b in ("madng", "xtrack"))
    plain = _track(sequence, "madng", "k1=-0.3")[0]
    for plane in ("x", "y"):
        np.testing.assert_allclose(xtrack.obs[plane], madng.obs[plane], rtol=0, atol=1e-8)
        assert np.abs(madng.obs[plane] - plain.obs[plane]).max() > 1e-7


def test_corrector_gain_jacobian_matches_madng(tmp_path: Path) -> None:
    sequence = _sequence(tmp_path / "ring.seq", "k1=-0.3")
    solutions = {}
    for backend in ("madng", "xtrack"):
        accelerator = Ring(sequence, backend, "k1=-0.3")
        model = get_backend(backend).open_model(accelerator, magnet_range="$start/$end")
        knobs = dict.fromkeys(model.knob_names, 0.0)
        model.close()
        config = WorkerConfig(accelerator=accelerator, magnet_range="$start/$end")
        engine = get_backend(backend).ClosedOrbitEngine(
            config,
            knobs,
            optics_names=[],
            orbit_coords=["x", "y"],
            worker_id=0,
            extra_knobs=["gain_h", "gain_v"],
            live_variables=["k_h", "k_v"],
        )
        engine.set_pt(0.0)
        engine.set_vars({"k_h": 1e-4, "k_v": -5e-5})
        engine.scale_globals([("k_h", 1e-4, 1.02, "gain_h"), ("k_v", -5e-5, 0.97, "gain_v")])
        assert engine.knob_names[-2:] == ["gain_h", "gain_v"]
        solutions[backend] = engine.solve(["x", "y"])
        engine.close()
    madng, xtrack = solutions["madng"], solutions["xtrack"]
    np.testing.assert_allclose(xtrack.values, madng.values, rtol=0, atol=1e-9)
    np.testing.assert_allclose(xtrack.jacobian, madng.jacobian, rtol=0, atol=1e-7)
    assert np.abs(madng.jacobian[..., -2:]).max(axis=(1, 2)).min() > 1e-5


def test_machine_state_set_after_the_knobs_moves_the_optics(tmp_path: Path) -> None:
    sequence = _sequence(tmp_path / "ring.seq", "k1=-0.3")
    orbits = {}
    for backend in ("madng", "xtrack"):
        accelerator = Ring(sequence, backend, "k1=-0.3")
        model = get_backend(backend).open_model(accelerator, magnet_range="$start/$end")
        knobs = dict.fromkeys(model.knob_names, 0.0)
        model.close()
        config = WorkerConfig(accelerator=accelerator, magnet_range="$start/$end")
        engine = get_backend(backend).ClosedOrbitEngine(
            config,
            knobs,
            optics_names=[],
            orbit_coords=["x", "y"],
            worker_id=0,
            live_variables=["k_h", "kqf"],
        )
        engine.set_pt(0.0)
        engine.set_vars({"k_h": 1e-4, "kqf": 1.1})
        orbits[backend] = engine.solve(["x", "y"]).values
        engine.close()
    np.testing.assert_allclose(orbits["xtrack"], orbits["madng"], rtol=0, atol=1e-9)


@pytest.mark.parametrize("multipoles", ["ksl={0, 0.05}", "k2=0.5", "knl={0, 0, 0.2}"])
def test_other_multipoles_in_a_bend_are_refused(tmp_path: Path, multipoles: str) -> None:
    sequence = _sequence(tmp_path / "ring.seq", multipoles)
    with pytest.raises(ValueError, match="sextupole or higher"):
        get_backend("xtrack").open_model(
            Ring(sequence, "xtrack", multipoles), magnet_range="$start/$end"
        )
