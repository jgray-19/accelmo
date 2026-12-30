"""``CalibratedClosedOrbitFitter`` end to end: BPM gains and corrector kick gains next to the magnet knobs.

The calibrated fitter names a corrector's gain after its ``k_<corrector>`` kick global, so the PSB
sequence is copied with two corrector variables renamed to that form. A series' own ``machine_state``
sets one such kick; its change from the fitter's ``machine_state`` (the reference) is the trim.

``test_unit_gains_are_recovered_as_zero``
    Orbit changes measured with perfect gains are reproduced, and every fitted gain stays small.

``test_off_momentum_series_without_a_kick_joins_a_gain_fit``
    A series that sets no kick (an off-momentum orbit) is fitted alongside trimmed ones; a series may also set several kicks.

``test_bpm_gains_alone_are_recovered_from_absolute_orbits``
    With ``fit_corrector_gains=False`` there is no corrector gain, a series may set several kicks, and every BPM's gain error is recovered.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from accelmo.fitting.config import OutputConfig, SequenceConfig
from accelmo.machine.accelerators import PSB
from accelmo.poco import (
    ClosedOrbitMeasurement,
    ClosedOrbitSeries,
    LevenbergMarquardtConfig,
)
from accelmo.poco.calibrated import CalibratedClosedOrbitFitter
from tests.support.calibrated_orbit import _fitter, _series
from tests.support.closed_orbit import KWARGS, STATES, TRIM, _orbit, _quad_globals, _truth

pytestmark = [pytest.mark.serial, pytest.mark.slow]


def test_unit_gains_are_recovered_as_zero(seq_k: Path) -> None:
    truth = _truth(seq_k, seed=7)
    series = [
        _series(seq_k, truth, label, corrector)
        for label, corrector in (
            ("nominal", "k_dhz2l4"),
            ("both", "k_dhz8l1"),
            ("opposite", "k_dhz2l4"),
        )
    ]

    fitter = _fitter(seq_k, series)
    try:
        fitted = fitter.run().knobs
    finally:
        fitter.close()

    assert fitter.calibration_spec.correctors == ("DHZ2L4", "DHZ8L1")
    gains = fitter.calibration_result
    assert gains["corrgain.DHZ2L4"] == pytest.approx(0.0, abs=0.05)
    assert gains["corrgain.DHZ8L1"] == pytest.approx(0.0, abs=0.05)
    assert all(abs(value) < 0.05 for name, value in gains.items() if name.startswith("bpmgain."))
    for item in series:
        corrector = next(name for name in item.machine_state if name.startswith("k_"))
        refit = _series(seq_k, fitted, item.label, corrector).measurements[0]
        measured = item.measurements[0]
        refit_change = refit.orbit[["X", "Y"]] - refit.reference[["X", "Y"]]
        measured_change = measured.orbit[["X", "Y"]] - measured.reference[["X", "Y"]]
        residual = np.abs(refit_change - measured_change).to_numpy().max()
        assert residual < 0.1 * np.abs(measured_change).to_numpy().max()


def test_corrector_kick_gain_is_recovered(seq_k: Path) -> None:
    """A corrector that delivers 10% more kick than asked is fitted as a gain of ~0.1, not absorbed into the knobs."""
    truth = _truth(seq_k, seed=8)
    labels = ("nominal", "both", "opposite", "focusing-up", "defocusing-down")
    series = [_series(seq_k, truth, label, "k_dhz2l4", gain=0.1) for label in labels]
    series += [_series(seq_k, truth, label, "k_dhz8l1") for label in labels]

    fitter = _fitter(
        seq_k, series, sigma_corrector=0.5
    )  # the default 1e-2 prior would pull a true 0.1 to ~0
    try:
        result = fitter.run()
    finally:
        fitter.close()

    gains = fitter.calibration_result
    assert gains["corrgain.DHZ2L4"] - gains["corrgain.DHZ8L1"] == pytest.approx(0.1, abs=0.03)

    covariance = result.covariance
    assert list(covariance.index) == list(covariance.columns)
    assert set(result.fit_knobs) | set(result.extra) == set(covariance.index)
    np.testing.assert_allclose(covariance.to_numpy(), covariance.to_numpy().T, rtol=1e-12, atol=0)
    assert np.linalg.eigvalsh(covariance.to_numpy()).min() > 0.0
    gain_names = list(result.extra)
    np.testing.assert_allclose(
        np.sqrt(np.diag(covariance.loc[gain_names, gain_names])),
        [result.extra_uncertainties[name] for name in gain_names],
        rtol=1e-12,
        atol=0,
    )


def test_no_covariance_without_uncertainty(seq_k: Path) -> None:
    """``include_uncertainty=False`` fits the same gains and builds no covariance."""
    truth = _truth(seq_k, seed=8)
    labels = ("nominal", "both", "opposite", "focusing-up", "defocusing-down")
    series = [_series(seq_k, truth, label, "k_dhz2l4", gain=0.1) for label in labels]
    series += [_series(seq_k, truth, label, "k_dhz8l1") for label in labels]

    output = OutputConfig(include_uncertainty=False, write_run_log=False)
    fitter = _fitter(seq_k, series, sigma_corrector=0.5, output_config=output)
    try:
        result = fitter.run()
    finally:
        fitter.close()

    assert result.covariance is None
    assert result.extra_uncertainties == {}
    gains = result.extra
    assert gains["corrgain.DHZ2L4"] - gains["corrgain.DHZ8L1"] == pytest.approx(0.1, abs=0.03)


def test_corrector_gain_pattern_fits_only_matching_correctors(seq_k: Path) -> None:
    """Only DHZ2L4 gets a gain; DHZ8L1's exact kicks fix the BPM scale, so its 10% gain comes back absolutely."""
    truth = _truth(seq_k, seed=8)
    labels = ("nominal", "both", "opposite", "focusing-up", "defocusing-down")
    series = [_series(seq_k, truth, label, "k_dhz2l4", gain=0.1) for label in labels]
    series += [_series(seq_k, truth, label, "k_dhz8l1") for label in labels]

    fitter = _fitter(seq_k, series, sigma_corrector=0.5, corrector_gain_pattern="DHZ2L4")
    try:
        fitter.run()
    finally:
        fitter.close()

    assert fitter.calibration_spec.correctors == ("DHZ2L4",)
    gains = fitter.calibration_result
    assert "corrgain.DHZ8L1" not in gains
    assert gains["corrgain.DHZ2L4"] == pytest.approx(0.1, abs=0.01)


def test_zero_mean_gain_pattern_moves_the_common_scale_to_the_bpms(seq_k: Path) -> None:
    """Both correctors kick 10% high: with their mean gain held at 0, the x BPM gains take the common +10%."""
    truth = _truth(seq_k, seed=8)
    labels = ("nominal", "both", "opposite", "focusing-up", "defocusing-down")
    series = [
        _series(seq_k, truth, label, corrector, gain=0.1)
        for label in labels
        for corrector in ("k_dhz2l4", "k_dhz8l1")
    ]

    fitter = _fitter(
        seq_k, series, sigma_corrector=0.5, sigma_bpm=0.5, zero_mean_gain_pattern="DHZ.*"
    )
    try:
        fitter.run()
    finally:
        fitter.close()

    gains = fitter.calibration_result
    assert gains["corrgain.DHZ2L4"] + gains["corrgain.DHZ8L1"] == pytest.approx(0.0, abs=1e-4)
    assert gains["corrgain.DHZ2L4"] == pytest.approx(0.0, abs=0.01)
    bpm_x = [value for name, value in gains.items() if name.startswith("bpmgain.x.")]
    assert np.mean(bpm_x) == pytest.approx(0.1, abs=0.01)


def test_zero_mean_y_gain_moves_the_common_scale_to_the_vertical_correctors(
    seq_kv: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Both vertical correctors kick 10% high and the BPM y gains are exact: the mean y gain is held at 0, so they are recovered as +0.1.

    Without the constraint the priors leave the mean y gain nonzero (0.012 in this set-up).
    """
    truth = _truth(seq_kv, seed=8)
    labels = ("nominal", "both", "opposite", "focusing-up", "defocusing-down")
    series = [
        _series(seq_kv, truth, label, corrector, gain=0.1)
        for label in labels
        for corrector in ("k_dvt2l4", "k_dvt8l1")
    ]

    fitter = _fitter(
        seq_kv, series, sigma_corrector=0.5, sigma_bpm=0.5, zero_mean_gain_planes=("y",)
    )
    try:
        with caplog.at_level("WARNING"):
            fitter.run()
    finally:
        fitter.close()

    gains = fitter.calibration_result
    assert gains["corrgain.DVT2L4"] == pytest.approx(0.1, abs=0.02)
    assert gains["corrgain.DVT8L1"] == pytest.approx(0.1, abs=0.02)
    bpm_y = [value for name, value in gains.items() if name.startswith("bpmgain.y.")]
    assert np.mean(bpm_y) == pytest.approx(0.0, abs=1e-8)
    assert "zero_mean_gain_planes" in caplog.text


def test_off_momentum_series_without_a_kick_joins_a_gain_fit(seq_k: Path) -> None:
    """The dispersion orbit has no corrector in its state; it constrains the magnets and leaves the gain fit working.

    One series sets two kicks (both correctors trimmed together), one sets none and is measured off momentum.
    """
    delta = 2e-4
    truth = _truth(seq_k, seed=8)
    labels = ("nominal", "both", "opposite", "focusing-up", "defocusing-down")
    series = [_series(seq_k, truth, label, "k_dhz2l4", gain=0.1) for label in labels]
    series += [_series(seq_k, truth, label, "k_dhz8l1") for label in labels]
    both = {"k_dhz2l4": TRIM, "k_dhz8l1": -TRIM}
    signal = _orbit(
        seq_k, truth, {k: (1.0 + (0.1 if k == "k_dhz2l4" else 0.0)) * v for k, v in both.items()}
    )
    reference = _orbit(seq_k, truth, {})
    series.append(
        ClosedOrbitSeries(
            (ClosedOrbitMeasurement(signal, reference=reference),),
            machine_state=both,
            label="two kicks",
        )
    )
    dispersion = _orbit(seq_k, truth, {}, pt=delta)
    series.append(
        ClosedOrbitSeries(
            (ClosedOrbitMeasurement(dispersion, pt=delta, reference=reference),),
            machine_state={},
            label="off momentum",
        )
    )

    fitter = _fitter(seq_k, series, sigma_corrector=0.5)
    try:
        fitter.run()
    finally:
        fitter.close()

    assert fitter.calibration_spec.correctors == ("DHZ2L4", "DHZ8L1")
    gains = fitter.calibration_result
    assert gains["corrgain.DHZ2L4"] - gains["corrgain.DHZ8L1"] == pytest.approx(0.1, abs=0.03)
    assert fitter.history, "accepted iterations are recorded"


def test_kick_prefix_names_the_corrector_globals(seq_psb: Path) -> None:
    """With ``kick_prefix="kbr3"`` the sequence's own corrector variables carry the gains; no renaming needed."""
    truth = _truth(seq_psb, seed=8)
    labels = ("nominal", "both", "opposite", "focusing-up", "defocusing-down")
    series = [_series(seq_psb, truth, label, "kbr3dhz2l4", gain=0.1) for label in labels]
    series += [_series(seq_psb, truth, label, "kbr3dhz8l1") for label in labels]

    fitter = _fitter(
        seq_psb,
        series,
        sigma_corrector=0.5,
        kick_prefix="kbr3",
        knob_sigmas={"dx": 1e-3, "dy": 1e-3},
    )
    try:
        fitter.run()
    finally:
        fitter.close()

    assert fitter.calibration_spec.correctors == ("DHZ2L4", "DHZ8L1")
    gains = fitter.calibration_result
    assert gains["corrgain.DHZ2L4"] - gains["corrgain.DHZ8L1"] == pytest.approx(0.1, abs=0.03)


def test_bpm_gains_alone_are_recovered_from_absolute_orbits(seq_psb: Path) -> None:
    """Each BPM's reading error, both planes, is fitted from absolute orbits with several standing kicks and no corrector gain.

    Absolute orbits keep every corrector's standing kick, so a series sets three kicks (``fit_corrector_gains=False`` takes any
    number) and the quadrupole state differs from series to series. The machine is perfect, so the BPM gains are the only unknowns.
    """
    corrector_knobs = (
        "kbr3dhz2l4",
        "kbr3dhz8l1",
        "kbr3dvt2l4",
    )  # the vertical kick makes the vertical gains observable
    standing_kicks = ((1e-3, -8e-4, 6e-4), (-6e-4, 1e-3, -9e-4))
    truth = dict.fromkeys(_truth(seq_psb), 0.0)
    rng = np.random.default_rng(3)
    errors = {plane: rng.uniform(-0.03, 0.03, 16) for plane in ("x", "y")}

    series = []
    for label in STATES:
        for kick in standing_kicks:
            state = {
                **_quad_globals(seq_psb, STATES[label]),
                **dict(zip(corrector_knobs, kick, strict=True)),
            }
            orbit = _orbit(seq_psb, truth, state)
            orbit["X"] *= 1.0 + errors["x"]
            orbit["Y"] *= 1.0 + errors["y"]
            orbit[["ERRX", "ERRY"]] = 1e-6
            series.append(
                ClosedOrbitSeries(
                    (ClosedOrbitMeasurement(orbit),),
                    machine_state=state,
                    absolute_planes=("x", "y"),
                    label=f"{label}{kick[0]:+g}",
                )
            )
    bpms = list(series[0].measurements[0].orbit.index)

    fitter = _fitter(
        seq_psb,
        series,
        fit_corrector_gains=False,
        sigma_bpm=0.1,
        knob_sigmas={"dx": 1e-9, "dy": 1e-9},
        kick_prefix="kbr3",
    )
    try:
        fitter.run()
    finally:
        fitter.close()

    gains = fitter.calibration_result
    assert fitter.calibration_spec.correctors == ()
    assert not any(name.startswith("corrgain.") for name in gains)
    for plane in ("x", "y"):
        fitted = np.array([gains[f"bpmgain.{plane}.{bpm}"] for bpm in bpms])
        assert fitted == pytest.approx(errors[plane], abs=2e-3)


def test_bpm_gain_uncertainties_match_the_scatter_over_noise_seeds(seq_psb: Path) -> None:
    """Fitted BPM gains minus the truth, in units of the reported sigma, have unit spread over many noisy orbits."""
    corrector_knobs = ("kbr3dhz2l4", "kbr3dhz8l1", "kbr3dvt2l4")
    standing_kicks = ((1e-3, -8e-4, 6e-4), (-6e-4, 1e-3, -9e-4))
    noise = 3e-5
    truth = dict.fromkeys(_truth(seq_psb), 0.0)
    errors = {plane: np.random.default_rng(3).uniform(-0.03, 0.03, 16) for plane in ("x", "y")}

    clean = []
    for label in STATES:
        for kick in standing_kicks:
            state = {
                **_quad_globals(seq_psb, STATES[label]),
                **dict(zip(corrector_knobs, kick, strict=True)),
            }
            orbit = _orbit(seq_psb, truth, state)
            orbit["X"] *= 1.0 + errors["x"]
            orbit["Y"] *= 1.0 + errors["y"]
            clean.append((state, orbit, f"{label}{kick[0]:+g}"))

    z = []
    for seed in range(8):
        rng = np.random.default_rng(100 + seed)
        series = []
        for state, orbit, label in clean:
            noisy = orbit.copy()
            noisy[["X", "Y"]] += rng.normal(0.0, noise, (len(noisy), 2))
            noisy[["ERRX", "ERRY"]] = noise
            series.append(
                ClosedOrbitSeries(
                    (ClosedOrbitMeasurement(noisy),),
                    machine_state=state,
                    absolute_planes=("x", "y"),
                    label=label,
                )
            )
        fitter = _fitter(
            seq_psb,
            series,
            fit_corrector_gains=False,
            sigma_bpm=0.1,
            knob_sigmas={"dx": 1e-9, "dy": 1e-9},
            kick_prefix="kbr3",
        )
        try:
            result = fitter.run()
        finally:
            fitter.close()
        for plane in ("x", "y"):
            for index, bpm in enumerate(fitter.calibration_spec.readout.bpms):
                name = f"bpmgain.{plane}.{bpm}"
                assert result.extra_uncertainties[name] > 0.0
                z.append(
                    (result.extra[name] - errors[plane][index]) / result.extra_uncertainties[name]
                )

    assert 0.7 < float(np.std(z)) < 1.3, f"std of z = {np.std(z):.3f} over {len(z)} gains"
    assert abs(float(np.mean(z))) < 0.3, f"mean of z = {np.mean(z):.3f}"


def test_corrector_gain_uncertainties_match_the_scatter_over_noise_seeds(seq_k: Path) -> None:
    """Fitted corrector gains minus the truth, in units of the reported sigma, have unit spread over many noisy orbit changes."""
    noise = 2e-5
    truth = dict.fromkeys(_truth(seq_k), 0.0)  # a perfect machine: the gains are the only unknowns
    labels = ("nominal", "both", "opposite", "focusing-up", "defocusing-down")
    clean = [_series(seq_k, truth, label, "k_dhz2l4", gain=0.1) for label in labels]
    clean += [_series(seq_k, truth, label, "k_dhz8l1") for label in labels]

    z = []
    for seed in range(16):
        rng = np.random.default_rng(200 + seed)
        series = []
        for item in clean:
            measurement = item.measurements[0]
            noisy = measurement.orbit.copy()
            noisy[["X", "Y"]] += rng.normal(0.0, noise, (len(noisy), 2))
            noisy[["ERRX", "ERRY"]] = noise
            exact = measurement.reference.assign(
                ERRX=0.0, ERRY=0.0
            )  # only the signal carries noise
            series.append(
                ClosedOrbitSeries(
                    (ClosedOrbitMeasurement(noisy, reference=exact),),
                    machine_state=item.machine_state,
                    label=item.label,
                )
            )
        # The BPM gains are pinned so no corrector-gain direction is set by a prior (the scatter would then fall below sigma).
        fitter = _fitter(
            seq_k, series, sigma_corrector=0.5, sigma_bpm=1e-6, knob_sigmas={"dx": 1e-9, "dy": 1e-9}
        )
        try:
            result = fitter.run()
        finally:
            fitter.close()
        for name, expected in (("corrgain.DHZ2L4", 0.1), ("corrgain.DHZ8L1", 0.0)):
            assert result.extra_uncertainties[name] > 0.0
            z.append((result.extra[name] - expected) / result.extra_uncertainties[name])

    assert 0.6 < float(np.std(z)) < 1.5, f"std of z = {np.std(z):.3f}"
    assert abs(float(np.mean(z))) < 0.6, f"mean of z = {np.mean(z):.3f}"


def test_common_pt_shift_is_recovered_from_absolute_orbits(seq_psb: Path) -> None:
    """Orbits measured at pt_i + shift are fitted with the pt_i given, one shift shared by every orbit.

    The machine is perfect, so the dispersion orbit is the only signal; the spread of the three pt_i
    fixes the BPM gain and the common shift is the intercept.
    """
    shift = 3e-4
    pts = (-1e-3, 0.0, 1e-3)
    truth = dict.fromkeys(_truth(seq_psb), 0.0)
    series = []
    for pt in pts:
        orbit = _orbit(seq_psb, truth, {}, pt=pt + shift)
        orbit[["ERRX", "ERRY"]] = 1e-6
        series.append(
            ClosedOrbitSeries(
                (ClosedOrbitMeasurement(orbit, pt=pt),),
                machine_state={},
                absolute_planes=("x", "y"),
                label=f"pt{pt:+g}",
            )
        )
    fitter = CalibratedClosedOrbitFitter(
        accelerator=PSB(ring=3, sequence_file=seq_psb, optimise_energy=True, **KWARGS),
        sequence_config=SequenceConfig(magnet_range="$start/$end"),
        series=series,
        lm_config=LevenbergMarquardtConfig(max_iterations=40),
        fit_corrector_gains=False,
        sigma_bpm=0.1,
        knob_sigmas={"dx": 1e-9, "dy": 1e-9, "pt": 1e-2},
        kick_prefix="kbr3",
    )
    try:
        result = fitter.run()
    finally:
        fitter.close()

    assert result.fit_knobs["pt"] == pytest.approx(shift, abs=2e-6)


def test_pt_shift_is_recovered_with_free_bends_held_at_zero_mean(seq_psb: Path) -> None:
    """A common pt shift is degenerate with the mean bend kick; with that mean held at 0 the shift is recovered and the bends stay at 0."""
    shift = 3e-4
    pts = (-1e-3, 0.0, 1e-3)
    truth = dict.fromkeys(_truth(seq_psb), 0.0)
    series = []
    for pt in pts:
        orbit = _orbit(seq_psb, truth, {}, pt=pt + shift)
        orbit[["ERRX", "ERRY"]] = 1e-6
        series.append(
            ClosedOrbitSeries(
                (ClosedOrbitMeasurement(orbit, pt=pt),),
                machine_state={},
                absolute_planes=("x", "y"),
                label=f"pt{pt:+g}",
            )
        )
    fitter = CalibratedClosedOrbitFitter(
        accelerator=PSB(
            ring=3, sequence_file=seq_psb, optimise_energy=True, errors={"bend": {"k0"}}, **KWARGS
        ),
        sequence_config=SequenceConfig(magnet_range="$start/$end"),
        series=series,
        lm_config=LevenbergMarquardtConfig(max_iterations=40),
        fit_corrector_gains=False,
        sigma_bpm=0.1,
        knob_sigmas={"dx": 1e-9, "dy": 1e-9, "pt": 1e-2, "dk0l": 1e-3},
        zero_mean_knob_pattern=r".*\.dk0l",
        kick_prefix="kbr3",
    )
    try:
        result = fitter.run()
    finally:
        fitter.close()

    bends = [value for name, value in result.fit_knobs.items() if name.endswith(".dk0l")]
    assert len(bends) > 1
    assert result.fit_knobs["pt"] == pytest.approx(shift, abs=2e-6)
    assert np.mean(bends) == pytest.approx(0.0, abs=1e-8)


def _mapped_shared_blocks() -> list[str]:
    """Shared-memory blocks mapped by this process."""
    maps = Path("/proc/self/maps").read_text().splitlines()
    return [line for line in maps if "/dev/shm/psm_" in line]


@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc/self/maps")
def test_a_finished_fit_keeps_no_worker_block_mapped(seq_k: Path) -> None:
    """Neither a standalone fit nor its part of a joint fit holds the workers' deleted blocks."""
    series = [_series(seq_k, _truth(seq_k, seed=7), "nominal", "k_dhz2l4")]
    fitter = _fitter(seq_k, series, output_config=OutputConfig(write_run_log=False))
    try:
        fitter.run()
        assert fitter.calibration_result
        assert _mapped_shared_blocks() == []
        with fitter.joint_objective() as objective:
            assert objective.problem.evaluate(objective.initial, 0) is not None
            assert _mapped_shared_blocks()
        assert _mapped_shared_blocks() == []
    finally:
        fitter.close()
