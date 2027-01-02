"""omc3 results folders and twiss tables as optics measurements, up to a fit of tunes and coupling."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
import tfs

from accelmo.backend.madng import MadInterface
from accelmo.machine.accelerators import PSB
from accelmo.optics import from_twiss, load_omc3_optics, share_dispersion
from accelmo.optics.fitter import _block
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
    assert np.isnan(frame.loc[lost, ["PHASEX", "BETX", "ERRPHASEX"]].astype(float)).all()
    assert np.isfinite(frame.loc[lost, ["PHASEY", "BETY", "ERRPHASEY"]].astype(float)).all()
    assert (frame["ERRF1001R"] == RDT_ERROR).all()
    assert (frame["ERRF1001I"] == 0).all()

    position = {name: i for i, name in enumerate([*twiss.index, "$end"])}
    block = _block("mu1", frame, position, 0.0)
    start, stop = twiss.index[block.start], twiss.index[block.at]
    assert lost not in start and lost not in stop
    assert len(start) == len(twiss) - 2  # omc3's closing step is dropped
    mu = twiss["mu1"]
    np.testing.assert_allclose(
        (block.target - (mu[stop].to_numpy() - mu[start].to_numpy()) + 0.5) % 1, 0.5, atol=1e-12
    )
    np.testing.assert_allclose(block.weight, 1 / PHASE_ERROR, rtol=1e-9)

    backwards = load_omc3_optics(tmp_path / "omc3", reverse=True)
    forward = load_omc3_optics(tmp_path / "omc3")
    pairs = forward.dropna(subset="PHASEX")
    flipped = backwards.loc[pairs["NAME2X"]]
    assert list(flipped["NAME2X"]) == list(pairs.index)
    np.testing.assert_array_equal(flipped["PHASEX"], pairs["PHASEX"])
    names = [n for n in twiss.index if n != lost]
    for name, sign in {"ALFX": -1, "BETX": 1, "F1001R": 1, "F1001I": -1}.items():
        np.testing.assert_array_equal(backwards.loc[names, name], sign * forward.loc[names, name])


def test_advance_of_a_close_pair_may_be_measured_below_zero() -> None:
    """Model +2e-4 turns, measured -1e-4 (written as 0.9999): the residual is 3e-4, not 1."""
    frame = pd.DataFrame(
        {"PHASEX": [0.9999], "ERRPHASEX": [1e-4], "NAME2X": ["B"]}, index=pd.Index(["A"])
    )
    block = _block("mu1", frame, {"A": 0, "B": 1, "$end": 2}, 0.0)
    residual, jacobian = block.residual(
        np.array([0.3, 0.3002, 4.2]), np.array([[1.0], [2.0], [5.0]]), 2
    )
    assert residual[0] == pytest.approx(3.0, rel=1e-6)
    assert jacobian[0, 0] == pytest.approx(1.0 / 1e-4, rel=1e-12)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("code", ["madx", "xsuite"])
def test_twiss_table_is_in_mad_conventions(code: str, reverse: bool) -> None:
    """Phase advances along the model's order, the tunes, relative beta errors and d/dpt."""
    beta0 = 0.5
    mu = np.array([0.1, 0.7, 1.9])
    sign = -1.0 if reverse else 1.0
    order = slice(None, None, -1) if reverse else slice(None)
    table = pd.DataFrame(
        {
            "name": ["a", "b", "c"][order],
            "betx": np.array([2.0, 4.0, 8.0])[order],
            "mux": (mu if not reverse else 2.0 - mu[::-1]),
            "dx": sign * np.array([1.0, 2.0, 3.0])[order] * (beta0 if code == "xsuite" else 1.0),
        }
    )
    table.attrs = {"q1" if code == "madx" else "qx": 4.17}
    sigmas = {"mu1": 1e-3, "q1": 1e-4, "betx": 0.01, "dx": 5e-3}
    frame = from_twiss(table, code, sigmas, beta0=beta0, reverse=reverse)

    assert frame.attrs["observables"] == tuple(sigmas)
    assert list(frame.loc[["A", "B"], "NAME2X"]) == ["B", "C"]
    np.testing.assert_allclose(frame.loc[["A", "B"], "PHASEX"], [0.6, 0.2], atol=1e-12)
    np.testing.assert_allclose(frame.loc[["A", "B", "C"], "BETX"], [2.0, 4.0, 8.0])
    np.testing.assert_allclose(frame.loc[["A", "B", "C"], "ERRBETX"], [0.02, 0.04, 0.08])
    np.testing.assert_allclose(frame.loc[["A", "B", "C"], "DX"], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(frame["Q1"], 0.17, atol=1e-12)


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
