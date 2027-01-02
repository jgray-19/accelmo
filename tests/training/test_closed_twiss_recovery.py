"""Orbit and optics fits, alone and joint, recover injected PSB errors."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from accelmo.machine.accelerators import PSB
from accelmo.optics import DEFAULT_OBSERVABLES, OpticsFitter
from tests.support.closed_twiss import (
    DELTAS,
    _fake_measurement,
    _fitted,
    _knob_names,
    assert_map_of_noise_free_data,
    fitters,
)

if TYPE_CHECKING:
    from pathlib import Path

    import pandas as pd

pytestmark = pytest.mark.serial


#: Rms quadrupole tilt (rad) of the tilt-recovery test, within the linear regime.
TILT_SIGMA = 2.5e-4
#: The orbit planes and every default optics family, plus the alphas.
ALL_OBSERVABLES = ("x", "y", *DEFAULT_OBSERVABLES, "alfx", "alfy")


def _fit(*args, **kwargs) -> dict[str, float]:
    """Run the real closed-twiss fit and return the recovered knobs."""
    return _fitted(*args, **kwargs)[0]


@pytest.mark.slow
def test_quadrupole_gradients_recovered_from_beta_and_phase(seq_psb: Path) -> None:
    """Beta and phase identify quadrupole gradients that the closed orbit cannot see.

    A gradient error on a centred orbit produces no deflection, so the closed
    orbit is blind to it while the optics are not. Recovering the perturbation
    from ``betx/bety/mu1/mu2`` therefore proves the optical-function
    observables carry real, independent information - and the orbit-only control
    fit proves it was information the previous fitter did not have.
    """
    kwargs = {"errors": {"quad": {"k1"}}}
    quads = _knob_names(seq_psb, kwargs)
    assert len(quads) > 2

    rng = np.random.default_rng(0)
    truth = {k: float(v) for k, v in zip(quads, rng.uniform(-2e-3, 2e-3, len(quads)))}
    truth_vec = np.array([truth[k] for k in quads])
    truth_norm = float(np.linalg.norm(truth_vec))

    measurements = {d: _fake_measurement(seq_psb, truth, d, kwargs) for d in DELTAS}

    # The perturbation must actually move the optics, or the test is vacuous.
    nominal = _fake_measurement(seq_psb, dict.fromkeys(quads, 0.0), 0.0, kwargs)
    beta_beating = float(np.max(np.abs(measurements[0.0]["BETX"] / nominal["BETX"] - 1.0)))
    assert beta_beating > 0.01, f"perturbation only produced {beta_beating:.1%} beta beating"

    optics = _fit(seq_psb, measurements, ("betx", "bety", "mu1", "mu2"), kwargs)
    optics_err = float(np.linalg.norm(np.array([optics[k] for k in quads]) - truth_vec))
    assert optics_err < 0.05 * truth_norm, (
        f"beta+phase recovery error {optics_err:.3e} is not small against |k_true|={truth_norm:.3e}"
    )

    # Control: the closed orbit alone carries no gradient information, so an
    # orbit-only fit stays at the (zero) starting point instead of recovering.
    orbit_only = _fit(seq_psb, measurements, ("x", "y"), kwargs)
    orbit_err = float(np.linalg.norm(np.array([orbit_only[k] for k in quads]) - truth_vec))
    assert orbit_err > 0.5 * truth_norm, (
        "closed orbit alone should not identify quadrupole gradients, but recovered "
        f"to within {orbit_err:.3e} of |k_true|={truth_norm:.3e}"
    )


@pytest.mark.slow
def test_vertical_dispersion_requires_a_vertical_source(seq_psb: Path) -> None:
    """Measured ``Dy`` is fitted by quad ``dy`` feed-down, and not by gradients.

    An ideal flat lattice has ``Dy`` identically zero; the only way the model can
    reproduce a measured vertical dispersion is a knob that deflects vertically.
    Quadrupole vertical misalignment is such a knob (feed-down ``theta_y =
    -k1*L*dy``, whose deflection scales as ``1/(1+delta)`` and so is dispersive).
    Quadrupole *gradients* are not, no matter how they are set.

    The perturbation scale is chosen to reproduce the machine: 50 um of quad
    misalignment gives ~0.09 m peak ``Dy``, which is what PSB ring 3 actually
    measures. The assertion is on the *reproduced dispersion*, not on the knob
    vector, because 48 misalignments against 17 BPMs is genuinely
    under-determined - the null space is large, and which member of it the solver
    lands on is a property of the regularisation rather than of the physics.
    """
    dy_kwargs = {"misalignments": {"quad": {"dy"}}}
    dy_knobs = _knob_names(seq_psb, dy_kwargs)
    assert len(dy_knobs) > 2

    rng = np.random.default_rng(1)
    truth = {k: float(v) for k, v in zip(dy_knobs, rng.uniform(-5e-5, 5e-5, len(dy_knobs)))}
    truth_norm = float(np.linalg.norm(list(truth.values())))

    measurements = {d: _fake_measurement(seq_psb, truth, d, dy_kwargs) for d in DELTAS}

    # The premise: the perturbed machine has vertical dispersion, the ideal one
    # has exactly none. Without this the test would assert nothing.
    nominal = _fake_measurement(seq_psb, dict.fromkeys(dy_knobs, 0.0), 0.0, dy_kwargs)
    assert np.allclose(nominal["DY"], 0.0, atol=1e-12), "ideal PSB should have Dy == 0"
    measured_dy_rms = float(np.sqrt(np.mean(measurements[0.0]["DY"] ** 2)))
    measured_y_rms = float(np.sqrt(np.mean(measurements[0.0]["Y"] ** 2)))
    assert 0.03 < measured_dy_rms < 0.15, (
        f"Dy rms {measured_dy_rms:.3f} m is outside the measured PSB range"
    )

    # Fitting y and dy together recovers the misalignments themselves, not merely
    # some combination that reproduces the data: the vertical orbit and the
    # vertical dispersion at each BPM are two independent functionals of the same
    # knobs, which between them pin the individual magnets down.
    fitted = _fit(seq_psb, measurements, ("y", "dy"), dy_kwargs)
    fitted_vec = np.array([fitted[k] for k in dy_knobs])
    truth_vec = np.array([truth[k] for k in dy_knobs])
    knob_error = float(np.linalg.norm(fitted_vec - truth_vec))
    assert knob_error < 0.05 * truth_norm, (
        f"misalignment recovery error {knob_error:.3e} is not small against "
        f"|k_true|={truth_norm:.3e}"
    )

    # And the refitted machine reproduces both measured quantities.
    refit = _fake_measurement(seq_psb, fitted, 0.0, dy_kwargs)
    residual_dy = float(np.max(np.abs(refit["DY"] - measurements[0.0]["DY"])))
    residual_y = float(np.max(np.abs(refit["Y"] - measurements[0.0]["Y"])))
    assert residual_dy < 1e-3 * measured_dy_rms, (
        f"fitted Dy residual {residual_dy:.3e} m against a measured rms of {measured_dy_rms:.3e} m"
    )
    assert residual_y < 1e-3 * measured_y_rms, (
        f"fitted y residual {residual_y:.3e} m against a measured rms of {measured_y_rms:.3e} m"
    )

    # Quadrupole gradients cannot produce vertical dispersion at all: whatever the
    # fit does with them, the model's Dy stays at exactly zero.
    k1_kwargs = {"errors": {"quad": {"k1"}}}
    k1_fit = _fit(seq_psb, measurements, ("dy",), k1_kwargs, {"dk1l": 1e-3})
    k1_refit = _fake_measurement(seq_psb, k1_fit, 0.0, k1_kwargs)
    assert np.allclose(k1_refit["DY"], 0.0, atol=1e-12), (
        "quadrupole gradients must not generate vertical dispersion; the fit "
        "appears to have found a spurious vertical source"
    )


def _normal_matrix(
    seq_psb: Path,
    measurements: dict[float, pd.DataFrame],
    observables: tuple[str, ...],
    accelerator_kwargs: dict,
) -> tuple[np.ndarray, list[str]]:
    """Physical normal matrix ``JᵀWJ`` at the nominal knobs, summed over the fits."""
    normal, names = 0, []
    for fitter in fitters(seq_psb, measurements, observables, accelerator_kwargs).values():
        with fitter.joint_objective() as objective:
            normal = normal + objective.problem.evaluate(objective.initial, 0).hessian / 2
            assert not names or names == objective.names
            names = objective.names
        fitter.close()
    return normal, names


@pytest.mark.slow
def test_second_momentum_removes_the_null_space(seq_psb: Path) -> None:
    """One momentum leaves an exact null space; a second one closes it.

    At a single momentum the 48 vertical misalignments are measured through two
    functionals per BPM (the orbit and its momentum derivative), which is 34
    numbers against 48 unknowns - so some combinations of magnets are invisible
    and the normal matrix is exactly singular. Measuring at a second momentum
    changes the lattice response itself (the feed-down deflection scales as
    ``1/(1+delta)``), which is what makes those combinations observable.

    The assertion is on the *singularity*, not on a rank count: with a condition
    number in the 1e12 range the number of eigenvalues above any fixed relative
    threshold wobbles, so counting them is not a stable thing to test.
    """
    kwargs = {"misalignments": {"quad": {"dy"}}}
    knobs = _knob_names(seq_psb, kwargs)

    rng = np.random.default_rng(1)
    truth = {k: float(v) for k, v in zip(knobs, rng.uniform(-5e-5, 5e-5, len(knobs)))}
    available = {d: _fake_measurement(seq_psb, truth, d, kwargs) for d in (-3e-3, 3e-3)}

    def smallest_relative_eigenvalue(deltas: tuple[float, ...]) -> float:
        matrix, names = _normal_matrix(
            seq_psb, {d: available[d] for d in deltas}, ("y", "dy"), kwargs
        )
        assert len(names) == len(knobs)
        eigenvalues = np.clip(np.linalg.eigvalsh((matrix + matrix.T) / 2), 0.0, None)
        return float(eigenvalues.min() / eigenvalues.max())

    single = smallest_relative_eigenvalue((-3e-3,))
    both = smallest_relative_eigenvalue((-3e-3, 3e-3))

    assert single < 1e-20, (
        f"a single momentum should leave an exactly singular normal matrix; "
        f"smallest relative eigenvalue is {single:.3e}"
    )
    assert both > 1e-16, (
        f"a second momentum should lift the null space; smallest relative "
        f"eigenvalue is still {both:.3e}"
    )


@pytest.mark.slow
def test_all_observables_fitted_simultaneously(seq_psb: Path) -> None:
    """Orbit, beta, alpha, phase and dispersion are all driven to agreement in one solve.

    The machine is perturbed in two physically distinct ways at once - quadrupole
    *gradients* (which move beta, alpha and phase but not the orbit) and
    quadrupole *vertical alignment* (which moves the vertical orbit and creates
    vertical dispersion) - so no single observable family can account for the
    measurement on its own. Every family must come down together, which is what
    fitting the closed twiss rather than the closed orbit buys.

    The residuals are judged against each family's own measured spread, since the
    families are in different units; that ratio is also exactly what the
    inverse-variance weighting is balancing internally.
    """
    kwargs = {"errors": {"quad": {"k1"}}, "misalignments": {"quad": {"dy"}}}
    knobs = _knob_names(seq_psb, kwargs)

    rng = np.random.default_rng(3)
    truth = {
        name: float(rng.uniform(-5e-5, 5e-5) if name.endswith(".dy") else rng.uniform(-2e-3, 2e-3))
        for name in knobs
    }
    measurements = {d: _fake_measurement(seq_psb, truth, d, kwargs) for d in DELTAS}

    # Prior widths: the std of the uniform truth draws.
    sigmas = {"dy": 5e-5 / np.sqrt(3), "dk1l": 2e-3 / np.sqrt(3)}
    fitted = _fit(seq_psb, measurements, ALL_OBSERVABLES, kwargs, sigmas)
    refit = {d: _fake_measurement(seq_psb, fitted, d, kwargs) for d in DELTAS}

    # Below these the quantity is numerically zero and there is nothing to fit -
    # the horizontal plane is untouched by this perturbation, so its "mismatch" is
    # rounding noise and demanding a further reduction would assert nothing. The
    # requirement there is the opposite one: the fit must not spoil it.
    negligible = {"X": 1e-6, "Y": 1e-6, "DX": 1e-4, "DY": 1e-4}

    nominal = _fake_measurement(seq_psb, dict.fromkeys(knobs, 0.0), 0.0, kwargs)
    improved = []
    for column in ("X", "Y", "BETX", "BETY", "ALFX", "ALFY", "DX", "DY"):
        target = measurements[0.0][column].to_numpy(dtype=float)
        before = float(np.max(np.abs(nominal[column].to_numpy(dtype=float) - target)))
        after = float(np.max(np.abs(refit[0.0][column].to_numpy(dtype=float) - target)))
        floor = negligible.get(column, 1e-4 * float(np.max(np.abs(target))))
        if before <= floor:
            assert after <= floor, (
                f"{column}: started already matched ({before:.3e}) but the fit moved it "
                f"to {after:.3e}"
            )
            continue
        improved.append(column)
        assert after < 0.1 * before, (
            f"{column}: fit left {after:.3e} of an initial {before:.3e} mismatch"
        )

    # Guard the guard: the perturbation must genuinely disturb both the alignment
    # families and the gradient families, or this is not a simultaneous fit.
    assert {"Y", "DY"} <= set(improved), f"vertical families not exercised: {improved}"
    assert {"BETX", "BETY"} <= set(improved), f"gradient families not exercised: {improved}"

    # The phase advances (the observable actually fitted, not the cumulative
    # phase) must agree too, and at every momentum rather than just the middle one.
    for delta in DELTAS:
        for column in ("MUX", "MUY"):
            target = np.diff(measurements[delta][column].to_numpy(dtype=float))
            after = np.max(np.abs(np.diff(refit[delta][column].to_numpy(dtype=float)) - target))
            assert after < 1e-3, f"{column} advances at delta={delta} disagree by {after:.3e} turns"


@pytest.mark.slow
def test_quadrupole_tilts_recovered_from_vertical_dispersion(seq_psb: Path) -> None:
    """An injected tilt pattern is recovered from the vertical orbit and dispersion.

    48 knobs against 16 BPMs is under-determined, so the tilt prior (the width the truth is
    drawn from) sets the unseen directions: the fit must be the Gaussian posterior mean and
    reproduce Dy within the MAP chi² bound (:func:`assert_map_of_noise_free_data`). The optics
    respond to tilts at second order, so the tilts are small enough for the linear posterior:
    its deviation is 2.0e-2, 9.1e-3, 9.2e-4 at 1, 0.5, 0.25 mrad rms.
    """
    kwargs = {"misalignments": {"quad": {"tilt"}}}
    knobs = _knob_names(seq_psb, kwargs)
    assert len(knobs) > 2

    rng = np.random.default_rng(2)
    truth = {k: float(v) for k, v in zip(knobs, rng.normal(0.0, TILT_SIGMA, len(knobs)))}

    measurements = {d: _fake_measurement(seq_psb, truth, d, kwargs) for d in DELTAS}

    # The premise: tilts make Dy without a matching vertical orbit.
    nominal = _fake_measurement(seq_psb, dict.fromkeys(knobs, 0.0), 0.0, kwargs)
    assert np.allclose(nominal["DY"], 0.0, atol=1e-12), "ideal PSB should have Dy == 0"
    measured_dy_rms = float(np.sqrt(np.mean(measurements[0.0]["DY"] ** 2)))
    assert measured_dy_rms > 50 * TILT_SIGMA, (
        f"injected tilts only produced {measured_dy_rms:.3e} m of Dy; test is vacuous"
    )

    fitted, fitter = _fitted(seq_psb, measurements, ALL_OBSERVABLES, kwargs, {"tilt": TILT_SIGMA})

    # The Dy part of the residual is bounded by the whole data chi².
    dy_chi2 = sum(
        float(
            np.sum(
                ((_fake_measurement(seq_psb, fitted, d, kwargs)["DY"] - m["DY"]) / m["ERRDY"]) ** 2
            )
        )
        for d, m in measurements.items()
    )
    assert_map_of_noise_free_data(fitter, fitted, truth, dy_chi2)


@pytest.mark.slow
def test_held_orbit_stays_at_the_initial_models(seq_psb: Path) -> None:
    """Quad offsets fitted to ``dy`` alone: free, the fit moves the orbit; held, it may not."""
    kwargs = {"misalignments": {"quad": {"dy"}}}
    knobs = _knob_names(seq_psb, kwargs)
    rng = np.random.default_rng(1)
    truth = {k: float(v) for k, v in zip(knobs, rng.uniform(-5e-5, 5e-5, len(knobs)))}
    measurements = {0.0: _fake_measurement(seq_psb, truth, 0.0, kwargs)}

    moved = {}
    for label, sigma in (("held", (1e-6, 1e-6)), ("free", None)):
        fitter = OpticsFitter(
            PSB(ring=3, sequence_file=seq_psb, **kwargs),
            measurements,
            observables=("dy",),
            orbit_sigma=sigma,
            knob_sigmas={"dy": 5e-5 / np.sqrt(3)},
        )
        fitted = fitter.run().fit_knobs
        fitter.close()
        orbit = _fake_measurement(seq_psb, fitted, 0.0, kwargs)["Y"].to_numpy()
        moved[label] = float(np.sqrt(np.mean(orbit**2)))
    print(f"rms y orbit: {moved}")
    assert moved["free"] > 1e-4, "the data must move a free orbit, or the hold is untested"
    # 2.9 um rms: the dy data pull against 1 um per BPM.
    assert moved["held"] < 4e-6, f"held orbit moved by {moved['held']:.3e} m rms"
