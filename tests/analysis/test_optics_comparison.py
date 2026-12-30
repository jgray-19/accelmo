"""Model optics, their propagated knob uncertainty and the omc3 readers, against direct solves."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
import tfs

from accelmo.analysis.optics_comparison import (
    BETA_OBSERVABLES,
    DISPERSION_OBSERVABLES,
    PHASE_OBSERVABLES,
    Comparison,
    FittedModel,
    Prediction,
    compare,
    model_beta,
    model_dispersion,
    model_phase_advance,
    model_tune,
    read_measured_beta,
    read_measured_phase,
    read_measured_tune,
    rms_percent,
)
from accelmo.backend import get_backend
from accelmo.backend.protocol import END_MARKER
from accelmo.fitting.worker import WorkerConfig
from accelmo.machine.accelerators import PSB

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.serial

MAGNET_RANGE = "$start/$end"
CORRECTOR_STATE = {"kbr3dvt3l4": 1e-4, "kbr3dhz2l4": 1e-4}
KNOB_SIGMA = 1e-4
SAMPLES = 400
SEED = 3
#: Relative standard error of a sample standard deviation is 1/sqrt(2 (N - 1)); allow four of them.
MONTE_CARLO_TOLERANCE = 4 / np.sqrt(2 * (SAMPLES - 1))
SHIFT = 1e-5
OBSERVABLES = {
    "phase": PHASE_OBSERVABLES,
    "beta": BETA_OBSERVABLES,
    "tune": PHASE_OBSERVABLES,
    "dispersion": DISPERSION_OBSERVABLES,
}
PREDICTORS = {
    "phase": model_phase_advance,
    "beta": model_beta,
    "tune": model_tune,
    "dispersion": model_dispersion,
}
#: Phase advance is the difference of neighbouring BPMs; beta is read at each BPM.
DIFFERENCED = {"phase": True, "beta": False, "tune": False, "dispersion": False}
#: Measured central-difference error at SHIFT (it scales as SHIFT^2) is 6e-9 (phase), 5e-7 (beta), 7.5e-7 (dispersion).
CENTRAL_TOLERANCE = {"phase": 2e-8, "beta": 2e-6, "tune": 2e-8, "dispersion": 1e-6}


def _accelerator(seq_psb: Path) -> PSB:
    return PSB(
        ring=3,
        sequence_file=seq_psb,
        errors={"quad": {"k1"}},
        misalignments={"quad": {"tilt"}},
        group_quadrupoles_by_cell=True,
        differential_cell_tilt=True,
    )


def _engine(accelerator: PSB, kind: str):
    backend = get_backend("madng")
    probe = backend.open_model(accelerator, magnet_range=MAGNET_RANGE)
    names = list(probe.knob_names)
    probe.close()
    config = WorkerConfig(
        accelerator=accelerator, magnet_range=MAGNET_RANGE, machine_state=CORRECTOR_STATE
    )
    engine = backend.ClosedOrbitEngine(
        config,
        dict.fromkeys(names, 0.0),
        optics_names=list(OBSERVABLES[kind]),
        orbit_coords=[],
        worker_id=0,
        observe=(END_MARKER,) if kind == "tune" else (),
    )
    engine.set_pt(0.0)
    return engine, names


def _observed(engine, kind: str, knobs: dict[str, float]) -> np.ndarray:
    engine.set_knobs(knobs)
    values = engine.solve(OBSERVABLES[kind]).values
    if kind == "tune":
        return values[:, -1:]
    if not DIFFERENCED[kind]:
        return values
    advance = np.diff(values, axis=1)
    return advance - np.round(advance)


@pytest.mark.parametrize("kind", ["phase", "beta", "tune", "dispersion"])
def test_propagated_sigma_matches_monte_carlo(seq_psb: Path, kind: str) -> None:
    accelerator = _accelerator(seq_psb)
    engine, names = _engine(accelerator, kind)
    model = FittedModel(
        "m",
        seq_psb,
        CORRECTOR_STATE,
        pd.Series(0.0, index=names),
        pd.Series(KNOB_SIGMA, index=names),
    )
    predicted = PREDICTORS[kind](accelerator, model).sigma
    rng = np.random.default_rng(SEED)
    samples = np.array(
        [
            _observed(
                engine, kind, dict(zip(names, rng.normal(0.0, KNOB_SIGMA, len(names)), strict=True))
            )
            for _ in range(SAMPLES)
        ]
    )
    engine.close()
    np.testing.assert_allclose(
        samples.std(axis=0, ddof=1), predicted, rtol=MONTE_CARLO_TOLERANCE, atol=0
    )


@pytest.mark.parametrize("kind", ["phase", "beta", "tune", "dispersion"])
def test_jacobian_matches_the_central_difference(seq_psb: Path, kind: str) -> None:
    accelerator = _accelerator(seq_psb)
    engine, names = _engine(accelerator, kind)
    zero = dict.fromkeys(names, 0.0)
    _observed(engine, kind, zero)
    solution = engine.solve(OBSERVABLES[kind])
    jacobian = {
        "phase": lambda j: np.diff(j, axis=1),
        "beta": lambda j: j,
        "tune": lambda j: j[:, -1:],
        "dispersion": lambda j: j,
    }[kind](solution.jacobian)
    for name in ("BR.QFOCELL1.dk1l", "BR.QDE1.dk1l"):
        index = names.index(name)
        up = _observed(engine, kind, {**zero, name: SHIFT})
        down = _observed(engine, kind, {**zero, name: -SHIFT})
        assert np.abs(jacobian[:, :, index]).max() > 1e-2
        np.testing.assert_allclose(
            (up - down) / (2 * SHIFT), jacobian[:, :, index], rtol=0, atol=CENTRAL_TOLERANCE[kind]
        )
    engine.close()


def _write_phase(directory: Path) -> None:
    for plane, phase in (("x", [0.25, 0.26]), ("y", [0.27, 0.28])):
        key = plane.upper()
        table = tfs.TfsDataFrame(
            {
                "NAME": ["BR3.BPM1L3", "BR3.BPM2L3"],
                "NAME2": ["BR3.BPM2L3", "BR3.BPM3L3"],
                f"PHASE{key}": phase,
                f"ERRPHASE{key}": [0.001, 0.002],
            }
        ).set_index("NAME", drop=False)
        tfs.write(directory / f"phase_{plane}.tfs", table)


def test_measured_phase_keeps_pairs_and_errors(tmp_path: Path) -> None:
    _write_phase(tmp_path)
    measured = read_measured_phase(tmp_path)
    assert measured["x"].loc[("BR3.BPM2L3", "BR3.BPM3L3")].tolist() == [0.26, 0.002]
    assert measured["y"].loc[("BR3.BPM1L3", "BR3.BPM2L3")].tolist() == [0.27, 0.001]


@pytest.mark.parametrize("source", ["amplitude", "phase"])
def test_measured_beta_reads_the_chosen_method(tmp_path: Path, source: str) -> None:
    offset = 0.0 if source == "amplitude" else 1.0
    for plane in "xy":
        key = plane.upper()
        table = tfs.TfsDataFrame(
            {
                "NAME": ["BR3.BPM1L3", "BR3.BPM2L3"],
                f"BET{key}": [5.0 + offset, 6.0 + offset],
                f"ERRBET{key}": [0.1, 0.2],
            }
        ).set_index("NAME", drop=False)
        tfs.write(tmp_path / f"beta_{source}_{plane}.tfs", table)
    measured = read_measured_beta(tmp_path, source)
    assert measured["y"].loc[("BR3.BPM2L3",)].tolist() == [6.0 + offset, 0.2]


def test_compare_gives_relative_difference_and_quadrature_sigma() -> None:
    points = [("A",), ("B",)]
    prediction = Prediction(
        points, np.array([[5.5, 6.0], [4.0, 8.0]]), np.array([[0.3, 0.3], [0.0, 0.0]])
    )
    measured = {
        plane: pd.DataFrame(
            {"value": [5.0, 5.0], "error": [0.4, 0.4]}, index=pd.MultiIndex.from_tuples(points)
        )
        for plane in "xy"
    }
    result = compare(prediction, measured)
    np.testing.assert_allclose(result["x"].difference, [0.5, 1.0], rtol=0, atol=1e-15)
    np.testing.assert_allclose(result["x"].relative, [0.5 / 5.5, 1.0 / 6.0], rtol=0, atol=1e-15)
    np.testing.assert_allclose(result["x"].sigma, [0.5, 0.5], rtol=0, atol=1e-15)
    np.testing.assert_allclose(result["y"].sigma, [0.4, 0.4], rtol=0, atol=1e-15)
    assert rms_percent(result["x"]) == pytest.approx(
        100 * np.sqrt(((0.5 / 5.5) ** 2 + (1.0 / 6.0) ** 2) / 2), abs=1e-12
    )
    np.testing.assert_allclose(
        result["x"].relative_sigma,
        np.hypot([0.3 * 5.0 / 5.5**2, 0.3 * 5.0 / 6.0**2], [0.4 / 5.5, 0.4 / 6.0]),
        rtol=0,
        atol=1e-15,
    )
    assert isinstance(result["x"], Comparison)


def test_compare_wraps_a_phase_advance_above_half_a_turn() -> None:
    pairs = [("A", "B"), ("B", "C")]
    # The model advance is folded into (-0.5, 0.5]; omc3 writes it in [0, 1).
    prediction = Prediction(pairs, np.array([[-0.29, 0.26], [-0.01, 0.49]]), None)
    measured = {
        plane: pd.DataFrame({"value": value, "error": 1e-3}, index=pd.MultiIndex.from_tuples(pairs))
        for plane, value in (("x", [0.70, 0.25]), ("y", [0.98, -0.49]))
    }
    result = compare(prediction, measured)
    np.testing.assert_allclose(result["x"].difference, [0.01, 0.01], rtol=0, atol=1e-12)
    np.testing.assert_allclose(result["y"].difference, [0.01, -0.02], rtol=0, atol=1e-12)


def test_compare_matches_pairs_listed_against_the_tracked_order() -> None:
    model = [("A", "B"), ("B", "C")]
    prediction = Prediction(model, np.array([[0.21, 0.32], [0.41, 0.52]]), None)
    index = pd.MultiIndex.from_tuples([("C", "B"), ("B", "A")])
    measured = {
        plane: pd.DataFrame({"value": value, "error": [0.01, 0.01]}, index=index)
        for plane, value in (("x", [0.3, 0.2]), ("y", [0.5, 0.4]))
    }
    result = compare(prediction, measured)
    for plane, difference in (("x", [0.01, 0.02]), ("y", [0.01, 0.02])):
        assert result[plane].points == model
        np.testing.assert_allclose(result[plane].difference, difference, rtol=0, atol=1e-15)


def test_model_tune_is_the_twiss_tune(seq_psb: Path) -> None:
    accelerator = _accelerator(seq_psb)
    engine, names = _engine(accelerator, "tune")
    engine.set_knobs(dict.fromkeys(names, 0.0))
    tune = engine.solve(PHASE_OBSERVABLES).values[:, -1]
    mad = engine.session.mad
    mad.send("python:send(closed_tbl.q1)")
    q1 = mad.recv()
    mad.send("python:send(closed_tbl.q2)")
    q2 = mad.recv()
    engine.close()
    np.testing.assert_allclose(tune, [q1 % 1, q2 % 1], rtol=0, atol=1e-9)


def test_measured_tune_is_the_phase_header(tmp_path: Path) -> None:
    table = tfs.TfsDataFrame(
        {"NAME": ["BR3.BPM1L3"], "NAME2": ["BR3.BPM2L3"], "PHASEX": [0.25], "ERRPHASEX": [0.001]},
        headers={"Q1": 0.1731, "Q2": 0.229},
    ).set_index("NAME", drop=False)
    tfs.write(tmp_path / "phase_x.tfs", table)
    measured = read_measured_tune(tmp_path)
    assert measured["x"].loc[("Q",), "value"] == 0.1731
    assert measured["y"].loc[("Q",), "value"] == 0.229


def test_covariance_uses_correlations_and_drops_non_knobs(seq_psb: Path) -> None:
    accelerator = _accelerator(seq_psb)
    engine, names = _engine(accelerator, "phase")
    engine.set_knobs(dict.fromkeys(names, 0.0))
    jacobian = np.diff(engine.solve(PHASE_OBSERVABLES).jacobian, axis=1)
    engine.close()
    first, second = "BR.QFOCELL1.dk1l", "BR.QFOCELL2.dk1l"
    i, j = names.index(first), names.index(second)
    covariance = (
        pd.DataFrame(
            [[1.0, 0.9, 0.3], [0.9, 1.0, 0.1], [0.3, 0.1, 5.0]],
            index=[first, second, "bpmgain.x.BR3.BPM1L3"],
            columns=[first, second, "bpmgain.x.BR3.BPM1L3"],
        )
        * KNOB_SIGMA**2
    )
    model = FittedModel(
        "m", seq_psb, CORRECTOR_STATE, pd.Series(0.0, index=names), None, covariance
    )
    sigma = model_phase_advance(accelerator, model).sigma
    columns = jacobian[:, :, [i, j]]
    expected = np.sqrt(
        KNOB_SIGMA**2
        * np.einsum("pik,kl,pil->pi", columns, np.array([[1.0, 0.9], [0.9, 1.0]]), columns)
    )
    np.testing.assert_allclose(sigma, expected, rtol=1e-12, atol=0)
    diagonal = KNOB_SIGMA * np.sqrt((columns**2).sum(axis=2))
    assert np.abs(sigma - diagonal).max() > 0.1 * diagonal.max()
