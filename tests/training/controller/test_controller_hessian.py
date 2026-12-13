"""The workers' Hessians against finite differences of their gradient."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from accelmo.config import TrackingDataConfig, WorkerRuntime
from accelmo.machine.machine_state import merge_machine_states
from accelmo.tracking.plans import ArcByArcTrackingPlan
from tests.support.fitters import make_fitter
from tests.support.settings import _make_optimiser_config_quad
from tests.support.tracks import _generate_nonoise_track
from tests.support.uncertainty import (
    _assert_matrices_close,
    _finite_difference_hessian,
    _make_psb_fitter,
)

#: Norm-relative Hessian error budgets at truth: the measured central-difference error
#: (LHC 4.8e-7, PSB 1.7e-9) with a factor of about 10 of margin.
LHC_HESSIAN_REL_TOL = 5e-6


PSB_HESSIAN_REL_TOL = 2e-8


#: Measured miss of the Gauss-Newton Hessian 5% off the truth: 1.06e-5, above the true Hessian's tolerance.
GAUSS_NEWTON_MISS_REL = 5e-6


#: Relative offset of the subset knobs from the truth in the off-truth Hessian test.
OFF_TRUTH_OFFSET = 0.05


#: Absolute offset of the fitted energy ``pt`` from the truth in the energy Hessian test.
PT_OFFSET = 1e-4


def _lhc_subset_hessians(
    tmp_path,
    seq_b1,
    loaded_interface,
    hessian: str,
    offset: float,
    *,
    optimise_energy: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """``(2 A, finite-difference d(gradient)/d(knob))`` of three knobs, ``offset`` off the truth.

    The three knobs are two central ones, moved by ``offset`` of their value, and with
    ``optimise_energy`` the energy ``pt``, moved by ``PT_OFFSET``; the residuals are not zero there.
    """
    from accelmo.config import TrackingParameters
    from accelmo.machine.accelerators import LHC

    magnet_range = "BPM.13R1.B1/BPM.13L2.B1"
    bpm_start_points = ["BPM.13R1.B1"]
    bpm_end_points = ["BPM.13L2.B1"]
    flattop_turns = 64
    start_marker = "MSIA.EXIT.B1"
    measurement_file = tmp_path / "track_off_magnet.parquet"

    corrector_file, magnet_strengths, tune_knobs = _generate_nonoise_track(
        loaded_interface,
        flattop_turns,
        measurement_file,
        0.0,
        start_marker=start_marker,
        perturb_quads=True,
    )

    ctrl = make_fitter(
        ArcByArcTrackingPlan(bpm_start_points, bpm_end_points),
        LHC(
            beam=1,
            kinetic_energy=6800,
            sequence_file=seq_b1,
            errors={"quad": {"k1"}},
            optimise_energy=optimise_energy,
        ),
        measurement_file,
        log=tmp_path / "controller_hessian.log",
        solver=_make_optimiser_config_quad(),
        machine_state=merge_machine_states(corrector_file, tune_knobs),
        runtime=WorkerRuntime(num_workers=4),
        tracking_data=TrackingDataConfig(num_batches=2),
        magnet_range=magnet_range,
        true_strengths=magnet_strengths.copy(),
        parameters=TrackingParameters(uncertainty_hessian=hessian),
    )

    terminated = False
    try:
        ctrl.start_session(ctrl.machine.initial_knobs)
        base_knobs = ctrl.machine.true_strengths.copy()
        n_knobs = len(ctrl.machine.knob_names)
        centre = n_knobs // 2
        if optimise_energy:
            assert ctrl.machine.knob_names[-1] == "pt"
            subset = np.array([centre - 1, centre, n_knobs - 1], dtype=int)
            base_knobs["pt"] = base_knobs.get("pt", 0.0) + PT_OFFSET
        else:
            subset = np.array([centre - 1, centre, centre + 1], dtype=int)
        for knob_idx in subset:
            name = ctrl.machine.knob_names[knob_idx]
            if name != "pt":
                base_knobs[name] += offset * abs(base_knobs[name])

        fd_matrix = _finite_difference_hessian(ctrl, base_knobs, subset)

        ctrl.session.set_training_knobs(base_knobs)
        total_hessian, _ = ctrl.session.stop_and_collect_uncertainty(n_knobs).primary
        terminated = True
    finally:
        if not terminated:
            ctrl.session.terminate()

    assert total_hessian.shape == (n_knobs, n_knobs)
    assert np.all(np.isfinite(total_hessian))
    sym_hessian = 0.5 * (total_hessian + total_hessian.T)
    return 2.0 * sym_hessian[np.ix_(subset, subset)], fd_matrix


@pytest.mark.slow
@pytest.mark.serial
def test_controller_worker_hessian_matches_finite_difference_on_reduced_knob_subset(
    tmp_path,
    seq_b1,
    loaded_interface,
) -> None:
    predicted, fd_matrix = _lhc_subset_hessians(
        tmp_path, seq_b1, loaded_interface, "true", offset=0.0
    )

    _assert_matrices_close(fd_matrix, predicted, LHC_HESSIAN_REL_TOL)


@pytest.mark.slow
@pytest.mark.serial
def test_true_hessian_matches_finite_difference_away_from_the_truth(
    tmp_path,
    seq_b1,
    loaded_interface,
) -> None:
    predicted, fd_matrix = _lhc_subset_hessians(
        tmp_path, seq_b1, loaded_interface, "true", offset=OFF_TRUTH_OFFSET
    )

    _assert_matrices_close(fd_matrix, predicted, LHC_HESSIAN_REL_TOL)


@pytest.mark.slow
@pytest.mark.serial
def test_true_hessian_with_the_fitted_energy_matches_finite_difference(
    tmp_path,
    seq_b1,
    loaded_interface,
) -> None:
    predicted, fd_matrix = _lhc_subset_hessians(
        tmp_path, seq_b1, loaded_interface, "true", offset=OFF_TRUTH_OFFSET, optimise_energy=True
    )

    _assert_matrices_close(fd_matrix, predicted, LHC_HESSIAN_REL_TOL)


@pytest.mark.slow
@pytest.mark.serial
def test_gauss_newton_hessian_misses_the_residual_term_away_from_the_truth(
    tmp_path,
    seq_b1,
    loaded_interface,
) -> None:
    predicted, fd_matrix = _lhc_subset_hessians(
        tmp_path, seq_b1, loaded_interface, "gauss_newton", offset=OFF_TRUTH_OFFSET
    )

    assert np.linalg.norm(fd_matrix - predicted) > GAUSS_NEWTON_MISS_REL * np.linalg.norm(fd_matrix)


PSB_READING_VARIANCE = (1e-4) ** 2

PSB_PRIOR_SIGMA = 1e-4
PSB_GAIN_SIGMA = 1e-2
MIN_FITTED_GAIN = 1e-5


@pytest.mark.slow
@pytest.mark.serial
def test_controller_worker_hessian_matches_finite_difference_for_psb_100um_variances(
    tmp_path,
    seq_psb,
    loaded_psb_interface,
) -> None:
    ctrl, measurement_file = _make_psb_fitter(
        tmp_path,
        seq_psb,
        loaded_psb_interface,
        bpm_start_points=["BR3.BPM1L3", "BR3.BPM5L3", "BR3.BPM9L3"],
        bpm_end_points=["BR3.BPM13L3", "BR3.BPM15L3", "BR3.BPM16L3"],
        num_workers=4,
        num_batches=4,
    )
    measurement_df = pd.read_parquet(measurement_file)
    assert np.allclose(measurement_df["var_x"].dropna().to_numpy(), PSB_READING_VARIANCE)
    assert np.allclose(measurement_df["var_y"].dropna().to_numpy(), PSB_READING_VARIANCE)

    terminated = False
    try:
        ctrl.start_session(ctrl.machine.initial_knobs)
        base_knobs = ctrl.machine.true_strengths.copy()
        base_vec = np.array(
            [base_knobs[name] for name in ctrl.machine.knob_names],
            dtype=np.float64,
        )
        n_knobs = len(base_vec)
        centre = n_knobs // 2
        subset = np.array([centre - 1, centre, centre + 1], dtype=int)

        fd_matrix = _finite_difference_hessian(ctrl, base_knobs, subset)

        ctrl.session.set_training_knobs(base_knobs)
        total_hessian, _ = ctrl.session.stop_and_collect_uncertainty(n_knobs).primary
        terminated = True
    finally:
        if not terminated:
            ctrl.session.terminate()

    assert total_hessian.shape == (n_knobs, n_knobs)
    assert np.all(np.isfinite(total_hessian))
    sym_hessian = 0.5 * (total_hessian + total_hessian.T)
    eigenvalues = np.linalg.eigvalsh(sym_hessian)
    assert np.min(eigenvalues) >= -1e-9

    # No range crosses s = 0, so the quadrupoles outside BPM1L3..BPM16L3 (QFO11 before
    # the first BPM, QDE16 and QFO162 after the last) are never observed.
    row_norms = np.linalg.norm(sym_hessian, axis=1)
    zero_row_knobs = {ctrl.machine.knob_names[idx] for idx in np.where(row_norms == 0.0)[0]}
    assert zero_row_knobs == {
        "BR.QFO11.dk1l",
        "BR.QDE16.dk1l",
        "BR.QFO162.dk1l",
    }
    positive_modes = eigenvalues[eigenvalues > 1e-9]
    assert positive_modes.size == n_knobs - len(zero_row_knobs)

    predicted = 2.0 * sym_hessian[np.ix_(subset, subset)]

    _assert_matrices_close(fd_matrix, predicted, PSB_HESSIAN_REL_TOL)


@pytest.mark.slow
@pytest.mark.serial
def test_recomputing_both_hessians_in_one_session_leaves_gauss_newton_unchanged(
    tmp_path, seq_psb, loaded_psb_interface
) -> None:
    """Both Hessians come from one session, and the Gauss-Newton one equals its single-mode run."""
    ctrl, _ = _make_psb_fitter(
        tmp_path,
        seq_psb,
        loaded_psb_interface,
        bpm_start_points=["BR3.BPM1L3"],
        bpm_end_points=["BR3.BPM16L3"],
        num_workers=1,
        num_batches=2,
        exact_start_bpms=("BR3.BPM1L3",),
    )
    knobs = ctrl.machine.true_strengths.copy()

    both = ctrl.recompute_uncertainties(knobs)
    single = ctrl.recompute_uncertainties(knobs, ("gauss_newton",))

    assert list(both) == ["gauss_newton", "true"]
    assert list(single) == ["gauss_newton"]
    observed = [name for name, sigma in both["gauss_newton"].items() if np.isfinite(sigma)]
    assert observed
    for name in observed:
        assert both["gauss_newton"][name] == single["gauss_newton"][name]
        # noise-free data at the truth: the residual term is numerical noise only
        np.testing.assert_allclose(both["true"][name], both["gauss_newton"][name], rtol=1e-6)


@pytest.mark.slow
@pytest.mark.serial
def test_recomputed_uncertainties_include_the_priors_without_a_run(
    tmp_path, seq_psb, loaded_psb_interface
) -> None:
    """A quadrupole no range observes is known only from its prior, so its sigma is the width."""
    ctrl, _ = _make_psb_fitter(
        tmp_path,
        seq_psb,
        loaded_psb_interface,
        bpm_start_points=["BR3.BPM1L3"],
        bpm_end_points=["BR3.BPM16L3"],
        num_workers=1,
        num_batches=2,
        knob_sigmas={"dk1l": PSB_PRIOR_SIGMA},
    )

    sigmas = ctrl.recompute_uncertainties(ctrl.machine.true_strengths.copy(), ("gauss_newton",))

    for name in ("BR.QFO11.dk1l", "BR.QDE16.dk1l", "BR.QFO162.dk1l"):
        assert sigmas["gauss_newton"][name] == pytest.approx(PSB_PRIOR_SIGMA, rel=1e-9)


@pytest.mark.slow
@pytest.mark.serial
def test_recomputing_at_the_fitted_parameters_reproduces_the_runs_uncertainties(
    tmp_path, seq_psb, loaded_psb_interface
) -> None:
    ctrl, _ = _make_psb_fitter(
        tmp_path,
        seq_psb,
        loaded_psb_interface,
        bpm_start_points=["BR3.BPM1L3"],
        bpm_end_points=["BR3.BPM16L3"],
        num_workers=1,
        num_batches=2,
        hessian="gauss_newton",
        knob_sigmas={"dk1l": PSB_PRIOR_SIGMA},
        bpm_gain_sigma=PSB_GAIN_SIGMA,
    )
    result = ctrl.run()
    assert max(abs(gain) for gain in result.extra.values()) > MIN_FITTED_GAIN

    sigmas = ctrl.recompute_uncertainties({**result.knobs, **result.extra}, ("gauss_newton",))

    expected = {**result.uncertainties, **result.extra_uncertainties}
    assert sigmas["gauss_newton"] == pytest.approx(expected, rel=1e-9)
