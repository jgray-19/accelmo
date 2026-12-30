"""omc3 results folders as closed-twiss measurements, up to a fit of tunes and coupling."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
import tfs

from accelmo.backend.madng import MadInterface
from accelmo.machine.accelerators import PSB
from accelmo.poco import load_omc3_optics, share_dispersion
from accelmo.poco.fitter import build_observable
from accelmo.poco.workers.closed_twiss import (
    Observable,
    align_observables,
    weighted_least_squares,
)
from tests.support.closed_twiss import _fitted, _knob_names

if TYPE_CHECKING:
    from pathlib import Path

KNOBS = {"errors": {"quad": {"k1"}}, "misalignments": {"quad": {"tilt"}}}
PHASE_ERROR = 1e-4
BETA_ERROR = 1e-2
RDT_ERROR = 1e-4


def _machine(sequence: Path, knobs: dict[str, float]) -> pd.DataFrame:
    machine = MadInterface(PSB(ring=3, sequence_file=sequence, **KNOBS), create_knobs=True)
    machine.update_knob_values(knobs)
    twiss = machine.run_twiss(coupling=True, method=6)
    del machine
    twiss.index = twiss.index.astype(str)
    return twiss


def _write_omc3(folder: Path, twiss: pd.DataFrame, lost: dict[str, str]) -> None:
    """The tables omc3 writes, without the BPM ``lost[plane]`` in that plane."""
    folder.mkdir()
    headers = {"Q1": twiss.headers["q1"] % 1, "Q2": twiss.headers["q2"] % 1, "Compensation": "none"}
    for number, plane in enumerate("XY", start=1):
        read = twiss.drop(index=lost.get(plane, []))
        names = list(read.index)
        mu = read[f"mu{number}"].to_numpy()
        steps = np.append(np.diff(mu), mu[0] - mu[-1] + twiss.headers[f"q{number}"]) % 1
        tables = {
            "phase": {
                "NAME2": [*names[1:], names[0]],
                f"PHASE{plane}": steps,
                f"ERRPHASE{plane}": PHASE_ERROR,
            },
            "beta_phase": {
                f"BET{plane}": read[f"beta{number}{number}"],
                f"ERRBET{plane}": BETA_ERROR,
                f"ALF{plane}": read[f"alfa{number}{number}"],
                f"ERRALF{plane}": BETA_ERROR,
            },
        }
        for table, columns in tables.items():
            frame = tfs.TfsDataFrame(columns, index=pd.Index(names, name="NAME"), headers=headers)
            tfs.write(folder / f"{table}_{plane.lower()}.tfs", frame, save_index="NAME")
    for rdt in ("f1001", "f1010"):
        value = twiss[rdt].to_numpy(complex)
        frame = tfs.TfsDataFrame(
            {"REAL": value.real, "IMAG": value.imag, "ERRREAL": 0.0, "ERRIMAG": 0.0},
            index=pd.Index(twiss.index, name="NAME"),
            headers=headers,
        )
        tfs.write(folder / f"{rdt}.tfs", frame, save_index="NAME")


@pytest.mark.serial
def test_lost_bpm_and_reversed_ring(seq_psb: Path, tmp_path: Path) -> None:
    """A BPM read in one plane is NaN in the other; the phase of the others is the model's."""
    twiss = _machine(seq_psb, {})
    lost = twiss.index[4]
    _write_omc3(tmp_path / "omc3", twiss, {"X": lost})
    frame = load_omc3_optics(tmp_path / "omc3", error_floor={"F1001R": RDT_ERROR})
    assert np.isnan(frame.loc[lost, ["MUX", "BETX", "mu1_var"]].astype(float)).all()
    assert np.isfinite(frame.loc[lost, ["MUY", "BETY", "mu2_var"]].astype(float)).all()
    assert (frame["ERRF1001R"] == RDT_ERROR).all()
    assert (frame["ERRF1001I"] == 0).all()

    observable = build_observable("mu1", frame, list(twiss.index), use_errors=True, pt=0.0)
    kept = twiss.index[observable.ends]
    assert lost not in kept
    assert len(kept) == len(twiss) - 1
    np.testing.assert_allclose(
        (observable.targets - np.diff(twiss.loc[kept, "mu1"]) + 0.5) % 1, 0.5, atol=1e-12
    )
    np.testing.assert_allclose(observable.variances, PHASE_ERROR**2, rtol=1e-9)

    backwards = load_omc3_optics(tmp_path / "omc3", reverse=True)
    names = [n for n in reversed(twiss.index) if n != lost]
    forward = load_omc3_optics(tmp_path / "omc3")
    np.testing.assert_allclose(
        np.diff(backwards.loc[names, "MUX"]) % 1,
        -np.diff(forward.loc[names, "MUX"]) % 1,
        atol=1e-12,
    )
    for name, sign in {"ALFX": -1, "BETX": 1, "F1001R": 1, "F1001I": -1}.items():
        np.testing.assert_array_equal(backwards.loc[names, name], sign * forward.loc[names, name])


def test_advance_of_a_close_pair_may_be_measured_below_zero() -> None:
    """Model +2e-4 turns, measured -1e-4 (written as 0.9999): the residual is 3e-4, not 1."""
    mu, jacobian = np.array([0.3, 0.3002]), np.array([[1.0], [2.0]])
    measured = Observable("mu1", np.array([0.9999]), np.array([1e-8]), np.array([0, 1]))
    observables, targets, weights = align_observables(
        [measured], {"A": 0, "B": 1}, ["A", "B"], worker_id=0
    )
    grad, chi2, _ = weighted_least_squares(mu[None], jacobian[None], observables, targets, weights)
    assert chi2 == pytest.approx((3e-4 / 1e-4) ** 2, rel=1e-6)
    assert grad[0] == pytest.approx(2 * 3e-4 / 1e-8, rel=1e-6)


def test_shared_dispersion_weighs_as_one_measurement() -> None:
    names = pd.Index(["A", "B", "C"])
    dispersion = pd.DataFrame(
        {"DX": [1.0, 2.0, 3.0], "DY": 0.0, "ERRDX": 0.1, "ERRDY": 0.2}, index=names
    )
    frames = {pt: pd.DataFrame({"X": [pt] * 3}, index=["A", "B", "D"]) for pt in (-1, 0, 1, 2)}
    shared = share_dispersion(frames, dispersion)
    assert all(list(frame.index) == ["A", "B"] for frame in shared.values())
    total = sum((frame["ERRDX"] ** -2 for frame in shared.values()), start=0.0)
    np.testing.assert_allclose(total, 0.1**-2)


@pytest.mark.serial
@pytest.mark.slow
def test_tunes_and_coupling_of_an_omc3_folder_are_fitted(seq_psb: Path, tmp_path: Path) -> None:
    """Gradients and tilts fitted to a folder reproduce the tunes, f1001 and beta of the machine."""
    names = _knob_names(seq_psb, KNOBS)
    rng = np.random.default_rng(2)
    truth = {n: rng.normal(0, 2e-4 if n.endswith("tilt") else 1e-3) for n in names}
    true, design = _machine(seq_psb, truth), _machine(seq_psb, {})
    _write_omc3(tmp_path / "omc3", true, {"Y": true.index[7]})
    floor = dict.fromkeys(("F1001R", "F1001I"), RDT_ERROR)
    frame = load_omc3_optics(tmp_path / "omc3", error_floor=floor)
    observables = ("mu1", "mu2", "betx", "bety", "q1", "q2", "f1001r", "f1001i")
    sigmas = {n: 2e-4 if n.endswith("tilt") else 1e-3 for n in names}
    fitted, _ = _fitted(seq_psb, {0.0: frame}, observables, KNOBS, sigmas)
    model = _machine(seq_psb, fitted)
    for tune in ("q1", "q2"):
        start = abs(design.headers[tune] - true.headers[tune])
        assert abs(model.headers[tune] - true.headers[tune]) < 0.01 * start
    for column in ("f1001", "beta11", "beta22"):
        t, m, d = (x[column].to_numpy(complex) for x in (true, model, design))
        assert np.linalg.norm(m - t) < 0.05 * np.linalg.norm(d - t), column
