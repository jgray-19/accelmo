"""Correlation analysis of least-squares covariances with known ties."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from accelmo.analysis import analyse_correlations, plot_correlations
from accelmo.analysis.correlations import _kind
from accelmo.poco.calibration import corrector_gain_name

if TYPE_CHECKING:
    from pathlib import Path


def _posterior(jacobian: np.ndarray, noise: float, prior: float, names: list[str]) -> pd.DataFrame:
    """Covariance of the linear least-squares fit ``jacobian @ p`` with a prior on every ``p``."""
    precision = jacobian.T @ jacobian / noise**2 + np.eye(len(names)) / prior**2
    return pd.DataFrame(np.linalg.inv(precision), names, names)


def test_two_knobs_seen_almost_identically_are_reported_as_a_pair() -> None:
    s = np.linspace(0.0, 2 * np.pi, 200, endpoint=False)
    names = ["A.dk1l", "B.dk1l", "C.dk1l"]
    jacobian = np.column_stack([np.sin(s), np.sin(s + 0.05), np.cos(3 * s)])
    cov = _posterior(jacobian, noise=1e-3, prior=1.0, names=names)

    report = analyse_correlations(cov)

    (pair,) = report.pairs
    assert pair[:2] == ("A.dk1l", "B.dk1l")
    rho = pair[2]
    assert rho < -0.99
    expected = 1.0 / np.sqrt(1.0 - rho**2)
    assert report.tie_factor["A.dk1l"] == pytest.approx(expected, rel=1e-9)
    assert report.tie_factor["C.dk1l"] == pytest.approx(1.0, abs=1e-9)
    assert [name for name, _ in report.tight_combination(0)] == ["A.dk1l", "B.dk1l"]


def test_tie_spread_over_many_knobs_is_found_without_any_strong_pair() -> None:
    """Only the sum of 20 knobs is measured: every pair looks uncorrelated, no knob is known."""
    n, noise = 20, 1e-4
    names = [f"Q{i}.dk1l" for i in range(n)]
    # Sherman-Morrison: inverting the precision numerically loses digits (condition 2e9).
    cov = pd.DataFrame(np.eye(n) - 1.0 / (n + noise**2), names, names)

    report = analyse_correlations(cov, {"dk1l": 1.0})

    assert report.pairs == []
    assert np.abs(report.correlation.to_numpy() - np.eye(n)).max() < 0.06
    expected = np.sqrt((1.0 - 1.0 / (n + noise**2)) * (1.0 + noise**-2))
    np.testing.assert_allclose(report.tie_factor, expected, rtol=1e-5)
    assert report.eigenvalues[0] < 1e-6
    np.testing.assert_allclose(report.eigenvectors[:, 0] ** 2, 1.0 / n, rtol=1e-9)
    np.testing.assert_allclose(report.relative_sigma, np.sqrt(1.0 - 1.0 / n), rtol=1e-8)


def test_prior_ratio_is_one_for_a_knob_the_data_do_not_see() -> None:
    names = ["A.dk1l", "B.dk1l"]
    cov = _posterior(np.array([[1.0, 0.0]]), noise=1e-3, prior=2.0, names=names)

    report = analyse_correlations(cov, {"A.dk1l": 2.0, "B.dk1l": 2.0})

    assert report.relative_sigma["B.dk1l"] == pytest.approx(1.0, rel=1e-12)
    assert report.relative_sigma["A.dk1l"] < 1e-3
    assert np.isnan(analyse_correlations(cov).relative_sigma).all()


def test_only_the_sum_measured_leaves_the_difference_loose_and_the_sum_tight() -> None:
    noise, expected = 1e-3, 2.0
    names = ["A.dk1l", "B.dk1l"]
    cov = _posterior(np.array([[1.0, 1.0]]), noise=noise, prior=expected, names=names)

    report = analyse_correlations(cov, {"dk1l": expected})

    assert report.loose_sigma[0] == pytest.approx(1.0, rel=1e-9)
    assert report.loose_sigma[1] == pytest.approx(
        noise / np.sqrt(2 * expected**2 + noise**2), rel=1e-6
    )
    (_, a), (_, b) = report.loose_combination(0)
    assert a * b == pytest.approx(-0.5, rel=1e-9)
    (_, a), (_, b) = report.tight_combination(0)
    assert a * b == pytest.approx(0.5, rel=1e-9)
    assert analyse_correlations(cov).loose_sigma.size == 0


def test_plots_are_written(tmp_path: Path) -> None:
    names = ["A.dk1l", "B.dk1l"]
    cov = _posterior(np.array([[1.0, 1.0]]), noise=0.1, prior=1.0, names=names)

    paths = plot_correlations(analyse_correlations(cov, {"dk1l": 1.0}), tmp_path)

    assert [p.name for p in paths] == [
        "correlation_matrix.png",
        "knob_constraints.png",
        "tight_combinations.png",
        "loose_combinations.png",
    ]
    assert all(p.stat().st_size > 0 for p in paths)


@pytest.mark.parametrize("correctors", [("DEHV21_H", "DWHV42_V"), ("MCBH.14R2.B1", "MCBV.15R2.B1")])
def test_corrector_gains_are_one_knob_type(correctors: tuple[str, str]) -> None:
    assert {_kind(corrector_gain_name(c)) for c in correctors} == {"corrgain"}
