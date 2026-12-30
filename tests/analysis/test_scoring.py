"""A finished fit scores itself against measured optics, with a propagated uncertainty."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
import tfs

from accelmo.analysis.optics_comparison import (
    FittedModel,
    Prediction,
    amplitude_beta_derivatives,
    compare,
    dispersion_derivatives,
    model_beta,
    model_coupling,
    model_dispersion,
    rms_percent,
    rms_percent_sigma,
    rms_sigma,
    score_fit,
)
from accelmo.fitting.config import OutputConfig, SequenceConfig
from accelmo.machine.accelerators import PSB
from accelmo.optimisers.levenberg_marquardt import LevenbergMarquardtConfig
from accelmo.poco import ClosedOrbitFitter, closed_twiss_series
from tests.support.closed_twiss import DELTAS, _fake_measurement, _knob_names
from tests.support.measured_optics import write_optics

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.serial

SAMPLES = 20000


def test_rms_sigma_matches_sampling() -> None:
    rng = np.random.default_rng(1)
    points = [(f"B{i}",) for i in range(8)]
    # A model far from the measurement, so that its place in the denominator matters.
    value = np.tile(np.linspace(1.35, 1.45, 8), (2, 1))
    factor = rng.normal(0.0, 2e-3, (8, 3))
    knobs = factor @ factor.T
    error = 1e-3
    measured = {
        plane: pd.DataFrame({"value": 1.0, "error": error}, index=pd.MultiIndex.from_tuples(points))
        for plane in "xy"
    }
    prediction = Prediction(points, value, np.zeros((2, 8)), np.tile(knobs, (2, 1, 1)))
    result = compare(prediction, measured)["x"]

    model = rng.multivariate_normal(value[0], knobs, SAMPLES)
    data = rng.normal(1.0, error, (SAMPLES, 8))
    relative = 1 - data / model
    percent = 100 * np.sqrt(np.mean(relative**2, axis=1))
    absolute = np.sqrt(np.mean((model - data) ** 2, axis=1))

    np.testing.assert_allclose(result.relative_sigma, relative.std(axis=0), rtol=0.02)
    assert rms_percent(result) == pytest.approx(percent.mean(), rel=1e-3)
    assert rms_sigma(result) == pytest.approx(absolute.std(), rel=0.02)
    assert rms_percent_sigma(result) == pytest.approx(percent.std(), rel=0.02)


def test_readout_uncertainty_matches_sampling() -> None:
    rng = np.random.default_rng(2)
    bpms = [f"B{i}" for i in range(6)]
    index = pd.MultiIndex.from_arrays([bpms])
    raw = rng.uniform(1.0, 2.0, (2, 6))
    gains = rng.uniform(-0.1, 0.1, (2, 6))
    rolls = rng.uniform(-0.05, 0.05, 6)
    names = [f"bpmgain.{p}.{b}" for p in "xy" for b in bpms] + [f"bpmroll.{b}" for b in bpms]
    knob_names = ["k0", "k1", "k2"]
    parameters = np.concatenate([np.zeros(3), gains.ravel(), rolls])
    factor = rng.normal(0.0, 1e-3, (len(parameters), 5))
    covariance = pd.DataFrame(factor @ factor.T, knob_names + names, knob_names + names)
    jacobian = rng.normal(0.0, 1.0, (2, 6, 3))

    def corrected(g: np.ndarray, roll: np.ndarray) -> np.ndarray:
        x, y = raw / (1 + g)
        return np.array([x * np.cos(roll) - y * np.sin(roll), x * np.sin(roll) + y * np.cos(roll)])

    measured = {
        plane: pd.DataFrame({"value": corrected(gains, rolls)[row], "error": 0.0}, index=index)
        for row, plane in enumerate("xy")
    }
    value = 1.3 * corrected(gains, rolls)
    prediction = Prediction(
        [(b,) for b in bpms], value, None, None, jacobian=jacobian, knob_names=knob_names
    )
    readout = dict(zip(names, parameters[3:]))
    result = compare(prediction, measured, dispersion_derivatives(measured, readout), covariance)

    draws = parameters + rng.multivariate_normal(
        np.zeros(len(parameters)), covariance.to_numpy(), SAMPLES, method="eigh"
    )
    differences = np.empty((SAMPLES, 2, 6))
    relative = np.empty_like(differences)
    for i, draw in enumerate(draws):
        model = value + jacobian @ draw[:3]
        data = corrected(draw[3:15].reshape(2, 6), draw[15:])
        differences[i], relative[i] = model - data, 1 - data / model

    for row, plane in enumerate("xy"):
        np.testing.assert_allclose(result[plane].sigma, differences[:, row].std(0), rtol=0.03)
        np.testing.assert_allclose(result[plane].relative_sigma, relative[:, row].std(0), rtol=0.03)


def test_amplitude_beta_derivative_matches_sampling(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    bpms = [f"B{i}" for i in range(5)]
    squared = rng.uniform(1.0, 2.0, 5)
    model = rng.uniform(4.0, 6.0, 5)
    gains = rng.uniform(-0.1, 0.1, 5)

    def beta(g: np.ndarray) -> np.ndarray:
        corrected = squared / (1 + g) ** 2
        return corrected / np.mean(corrected / model)

    for plane in "xy":
        key = plane.upper()
        columns = {"NAME": bpms, f"BET{key}": beta(gains), f"BET{key}MDL": model}
        tfs.write(tmp_path / f"beta_amplitude_{plane}.tfs", tfs.TfsDataFrame(columns))
    readout = {f"bpmgain.{p}.{b}": g for p in "xy" for b, g in zip(bpms, gains)}
    matrix = amplitude_beta_derivatives(tmp_path, readout)["x"].to_numpy()

    steps = rng.normal(0.0, 1e-4, (SAMPLES, 5))
    sampled = np.array([beta(gains + step) for step in steps])

    np.testing.assert_allclose(
        np.cov(sampled.T),
        1e-8 * matrix @ matrix.T,
        rtol=0,
        atol=0.03 * 1e-8 * np.abs(matrix).max() ** 2,
    )


def test_a_finished_fit_scores_itself(seq_psb: Path, tmp_path: Path) -> None:
    kwargs = {"errors": {"quad": {"k1"}}}
    quads = _knob_names(seq_psb, kwargs)
    rng = np.random.default_rng(0)
    truth = dict(zip(quads, rng.uniform(-2e-3, 2e-3, len(quads)).tolist()))
    accelerator = PSB(ring=3, sequence_file=seq_psb, **kwargs)
    optics = tmp_path / "optics"
    optics.mkdir()
    write_optics(optics, accelerator, FittedModel("truth", optics, {}, pd.Series(truth)))
    measurements = {d: _fake_measurement(seq_psb, truth, d, kwargs) for d in DELTAS}

    fitter = ClosedOrbitFitter(
        accelerator=accelerator,
        sequence_config=SequenceConfig(magnet_range="$start/$end"),
        series=closed_twiss_series(measurements, ("betx", "bety", "mu1", "mu2")),
        lm_config=LevenbergMarquardtConfig(max_iterations=40),
        output_config=OutputConfig(
            write_run_log=False, measured_optics=optics, score_dir=tmp_path / "scores"
        ),
    )
    try:
        fitter.run()
    finally:
        fitter.close()

    (folder,) = (tmp_path / "scores").iterdir()
    scores = pd.read_csv(folder / "scores.csv").set_index(["quantity", "model", "plane"])
    for quantity in ("phase", "beta"):
        for plane in "xy":
            fit = scores.loc[(quantity, "Fit", plane)]
            base = scores.loc[(quantity, "Base model", plane)]
            assert fit.rms_percent < 0.1 * base.rms_percent, (quantity, plane)
            assert np.isfinite(fit.rms_percent_sigma) and fit.rms_percent_sigma > 0


def test_score_fit_reads_amplitude_beta_and_coupling(seq_psb: Path, tmp_path: Path) -> None:
    kwargs = {"errors": {"quad": {"k1"}}}
    name = _knob_names(seq_psb, kwargs)[0]
    knobs = pd.Series({name: 5e-4})
    accelerator = PSB(ring=3, sequence_file=seq_psb, **kwargs)
    optics = tmp_path / "optics"
    optics.mkdir()
    truth = FittedModel("truth", optics, {}, knobs)
    write_optics(optics, accelerator, truth)
    beta = model_beta(accelerator, truth)
    for row, plane in enumerate("xy"):
        table = tfs.TfsDataFrame(
            {
                "NAME": [bpm for (bpm,) in beta.points],
                f"BET{plane.upper()}": 1.25 * beta.value[row],
                f"ERRBET{plane.upper()}": 1e-3,
            }
        )
        tfs.write(optics / f"beta_amplitude_{plane}.tfs", table)
    coupling = model_coupling(accelerator, truth)
    f1001 = tfs.TfsDataFrame(
        {
            "NAME": [bpm for (bpm,) in coupling.points],
            "AMP": coupling.value[0] + 0.01,
            "ERRAMP": 1e-4,
        }
    )
    tfs.write(optics / "f1001.tfs", f1001)
    model = model_dispersion(accelerator, truth)
    index = pd.MultiIndex.from_arrays([[bpm for (bpm,) in model.points]])
    dispersion = {
        plane: pd.DataFrame({"value": model.value[row] - 0.02, "error": 3e-3}, index=index)
        for row, plane in enumerate("xy")
    }

    scores = score_fit(
        accelerator,
        knobs,
        None,
        optics,
        tmp_path / "scores",
        machine_state={},
        beta_source="amplitude",
        dispersion=dispersion,
    ).set_index(["quantity", "model", "plane"])

    for plane in "xy":
        assert scores.loc[("beta", "Fit", plane)].rms_percent == pytest.approx(25.0, abs=1e-6)
        row = scores.loc[("dispersion", "Fit", plane)]
        assert row.rms == pytest.approx(0.02, abs=1e-9)
        # Equal errors on equal residuals, no knob covariance: sigma / sqrt(N).
        assert row.rms_sigma == pytest.approx(3e-3 / np.sqrt(len(index)), rel=1e-9)
    fit = scores.loc[("coupling", "Fit", "f1001")]
    assert fit.rms == pytest.approx(0.01, abs=1e-9)
    assert np.isnan(fit.rms_percent)


def test_scoring_refuses_a_fit_without_uncertainties(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="include_uncertainty"):
        OutputConfig(measured_optics=tmp_path, include_uncertainty=False)
