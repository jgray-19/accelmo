"""The reported noise matrix and the sigmas it gives."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from accelmo.fitting.uncertainty import (
    sandwich_uncertainties,
)
from accelmo.tracking.plans import ArcByArcTrackingPlan
from tests.support.uncertainty import (
    _assert_matrices_close,
    _collect_epoch_gradient,
    _finite_difference_hessian,
    _make_psb_fitter,
)

#: Single-direction runs, measured: A vs finite differences 5.3e-9, B vs A 6.9e-16,
#: sigma vs sqrt(diag(inv(A))) 6.1e-8.
DIRECTION_HESSIAN_REL_TOL = 5e-8


DIRECTION_NOISE_REL_TOL = 1e-12


DIRECTION_SIGMA_REL_TOL = 1e-6


def _restrict_to_directions(monkeypatch, sdirs: tuple[int, ...]) -> None:
    """Plan only the workers tracking in the given directions (``+1`` forward, ``-1`` backward)."""

    all_specs = ArcByArcTrackingPlan.build_range_specs
    monkeypatch.setattr(
        ArcByArcTrackingPlan,
        "build_range_specs",
        lambda self, ctx: [spec for spec in all_specs(self, ctx) if spec.sdir in sdirs],
    )


@pytest.mark.slow
@pytest.mark.serial
@pytest.mark.parametrize("sdir", [1, -1], ids=["forward", "backward"])
def test_single_direction_sigma_is_the_inverse_finite_difference_normal_matrix(
    tmp_path, seq_psb, loaded_psb_interface, monkeypatch, sdir
) -> None:
    """One direction with an exact start reads every point once: noise ``B`` equals the Gauss-Newton ``A``.

    The reported sigma is then ``sqrt(diag(inv(A)))`` with ``A = JᵀWJ`` from finite differences.
    Forward and backward workers sharing readings are pinned by the merge unit tests above.
    """
    _restrict_to_directions(monkeypatch, (sdir,))
    start_bpm, end_bpm = "BR3.BPM1L3", "BR3.BPM16L3"
    ctrl, _ = _make_psb_fitter(
        tmp_path,
        seq_psb,
        loaded_psb_interface,
        bpm_start_points=[start_bpm],
        bpm_end_points=[end_bpm],
        num_workers=1,
        num_batches=2,
        exact_start_bpms=(start_bpm if sdir > 0 else end_bpm,),
        hessian="gauss_newton",
    )
    n_knobs = len(ctrl.machine.knob_names)
    terminated = False
    try:
        ctrl.start_session(ctrl.machine.initial_knobs)
        assert [config.geometry.sdir for config in ctrl.session.training.metadata] == [sdir]
        base_knobs = ctrl.machine.true_strengths.copy()
        fd_normal = 0.5 * _finite_difference_hessian(ctrl, base_knobs, np.arange(n_knobs))
        ctrl.session.set_training_knobs(base_knobs)
        normal, noise = ctrl.session.stop_and_collect_uncertainty(n_knobs).primary
        terminated = True
    finally:
        if not terminated:
            ctrl.session.terminate()

    observed = np.flatnonzero(np.linalg.norm(normal, axis=1) > 0.0)
    fd_normal = fd_normal[np.ix_(observed, observed)]
    normal = normal[np.ix_(observed, observed)]
    noise = noise[np.ix_(observed, observed)]
    assert observed.size == n_knobs - 3
    _assert_matrices_close(normal, fd_normal, DIRECTION_HESSIAN_REL_TOL)
    _assert_matrices_close(noise, normal, DIRECTION_NOISE_REL_TOL)
    expected = np.sqrt(np.diag(np.linalg.inv(0.5 * (fd_normal + fd_normal.T))))
    np.testing.assert_allclose(
        sandwich_uncertainties(normal, noise), expected, rtol=DIRECTION_SIGMA_REL_TOL
    )


PROBE_TURNS = 4


#: Probe shift as a fraction of the reading's sigma. The one-sided probe truncates as the
#: shift and float noise takes over below about 1e-6, so 1e-5 sits at the minimum.
PROBE_SHIFT_SIGMA = 1e-5


#: Measured at that shift: exact starts 5e-10, noisy starts 4e-6 to 8e-6 (probe truncation).
PROBE_EXACT_REL_TOL = 1e-8


PROBE_NOISY_REL_TOL = 1e-4


def _truth_gradient(ctrl, track_file, knobs: dict[str, float]) -> np.ndarray:
    """The raw training gradient at ``knobs`` for the data in ``track_file``."""
    from accelmo.tracking.config.models import MeasurementConfig

    ctrl.measurement_config = MeasurementConfig({track_file: ctrl.measurement_config.details[0]})
    ctrl.data_manager = None
    ctrl.start_session(ctrl.machine.initial_knobs)
    try:
        return _collect_epoch_gradient(ctrl, knobs)
    finally:
        ctrl.session.terminate()


@pytest.mark.slow
@pytest.mark.serial
@pytest.mark.parametrize(
    ("sdirs", "exact_start"),
    [
        pytest.param((1,), True, id="forward-exact_start"),
        pytest.param((1,), False, id="forward-noisy_start"),
        pytest.param((-1,), False, id="backward-noisy_start"),
        pytest.param((1, -1), True, id="both-exact_start"),
        pytest.param((1, -1), False, id="both-noisy_start"),
    ],
)
def test_reported_noise_matrix_matches_single_reading_probes(
    tmp_path, seq_psb, loaded_psb_interface, monkeypatch, sdirs, exact_start
) -> None:
    """``B = Σ σ² G Gᵀ`` rebuilt by shifting one reading at a time.

    At truth the gradient responds linearly, ``G_r = Δg / δ``, through the real data path.
    With both directions the workers share readings, and with noisy starts the start
    coordinates (x, px, y, py) move every downstream residual; ``B`` differs from the normal
    matrix ``A`` in both cases, and the probes must reproduce it.
    """
    _restrict_to_directions(monkeypatch, sdirs)
    ctrl, measurement_file = _make_psb_fitter(
        tmp_path,
        seq_psb,
        loaded_psb_interface,
        bpm_start_points=["BR3.BPM1L3"],
        bpm_end_points=["BR3.BPM16L3"],
        exact_start_bpms=("BR3.BPM1L3", "BR3.BPM16L3") if exact_start else (),
        num_workers=len(sdirs),
        num_batches=1,
        flattop_turns=PROBE_TURNS,
    )
    n_knobs = len(ctrl.machine.knob_names)
    base_knobs = ctrl.machine.true_strengths.copy()
    terminated = False
    try:
        ctrl.start_session(ctrl.machine.initial_knobs)
        base_gradient = _collect_epoch_gradient(ctrl, base_knobs)
        ctrl.session.set_training_knobs(base_knobs)
        _, noise = ctrl.session.stop_and_collect_uncertainty(n_knobs).primary
        terminated = True
    finally:
        if not terminated:
            ctrl.session.terminate()

    track = pd.read_parquet(measurement_file)
    probe_file = tmp_path / "probe.parquet"
    expected = np.zeros((n_knobs, n_knobs))
    for column in ("x", "px", "y", "py"):
        variances = track[f"var_{column}"].to_numpy()
        for row in np.flatnonzero(np.isfinite(variances) & (variances > 0.0)):
            shift = PROBE_SHIFT_SIGMA * np.sqrt(variances[row])
            probe = track.copy()
            probe.iloc[row, probe.columns.get_loc(column)] += shift
            probe.to_parquet(probe_file, index=False)
            gradient = _truth_gradient(ctrl, probe_file, base_knobs)
            sensitivity = 0.5 * (gradient - base_gradient) / shift
            expected += variances[row] * np.outer(sensitivity, sensitivity)

    _assert_matrices_close(
        noise, expected, PROBE_EXACT_REL_TOL if exact_start else PROBE_NOISY_REL_TOL
    )
