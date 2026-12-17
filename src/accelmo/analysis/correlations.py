"""Find the knobs a fit ties together, from its covariance matrix.

:mod:`~accelmo.analysis.degeneracy_checker` asks before a fit which combinations the data cannot
see. This module asks after a fit which knobs are determined only together, including ties that
are strong but not exact and ties spread over many knobs, and which combinations stay poorly
measured.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from accelmo.fitting.priors import knob_sigma_array
from accelmo.fitting.uncertainty import standard_deviations

if TYPE_CHECKING:
    from collections.abc import Mapping

DEFAULT_PAIR_THRESHOLD = 0.9
DOMINANT_FRACTION = 0.3
# Floor of the correlation eigenvalues, so an exact tie gives a large finite factor.
EIGENVALUE_FLOOR = 1e-15
FONT_SIZE = 16
LABEL_SIZE = 8
# Figure inches per knob, so that every name stays legible.
INCHES_PER_KNOB = 0.14
DPI = 150


def _dominant(names: pd.Index, vector: np.ndarray) -> list[tuple[str, float]]:
    """``(name, coefficient)`` above ``DOMINANT_FRACTION`` of the peak, signed by the peak."""
    order = np.argsort(-np.abs(vector), kind="stable")
    cutoff = DOMINANT_FRACTION * np.abs(vector).max()
    sign = np.sign(vector[order[0]])
    return [(names[i], float(sign * vector[i])) for i in order if abs(vector[i]) >= cutoff]


def _terms(combination: list[tuple[str, float]]) -> str:
    return ", ".join(f"{c:+.2f}*{n}" for n, c in combination[:8])


@dataclass(frozen=True)
class CorrelationReport:
    """Result of :func:`analyse_correlations`.

    Attributes:
        sigma: 1-sigma uncertainty per knob.
        correlation: ``C_ij / (sigma_i sigma_j)``.
        tie_factor: ``sigma_i`` over the sigma knob ``i`` would have with all other knobs
            known, ``sqrt((R^-1)_ii)``. 1 means independent.
        pairs: ``(knob, knob, rho)`` with ``|rho|`` above the threshold, strongest first.
        eigenvalues: Of the correlation matrix, ascending. A value near 0 is a combination
            measured far better than its members, so its members are tied.
        eigenvectors: Columns matching ``eigenvalues``, rows in knob order.
        relative_sigma: ``sigma_i`` over the expected error of knob ``i``; near 1 or above means
            the data say little about it. NaN for a knob without an expected error.
        loose_sigma: Sigma of each combination of the knobs that have an expected error, in
            units of the expected errors, largest (worst measured) first.
        loose_vectors: Unit combinations matching ``loose_sigma``: rows are those knobs,
            coefficients in units of their expected errors.
    """

    sigma: pd.Series
    correlation: pd.DataFrame
    tie_factor: pd.Series
    pairs: list[tuple[str, str, float]]
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    relative_sigma: pd.Series
    loose_sigma: np.ndarray
    loose_vectors: pd.DataFrame

    def tight_combination(self, index: int) -> list[tuple[str, float]]:
        """Dominant ``(knob, coefficient)`` of eigenvector ``index``, largest first."""
        return _dominant(self.sigma.index, self.eigenvectors[:, index])

    def loose_combination(self, index: int) -> list[tuple[str, float]]:
        """Dominant ``(knob, coefficient)`` of ``loose_vectors`` column ``index``, largest first."""
        return _dominant(self.loose_vectors.index, self.loose_vectors.iloc[:, index].to_numpy())

    def summary(self, *, count: int = 5) -> str:
        """The most tied knobs, pairs and combinations, for logging."""
        lines = [f"Correlation analysis of {len(self.sigma)} knobs", "  largest tie factors:"]
        lines += [f"    {n}: {v:.3g}" for n, v in self.tie_factor.nlargest(count).items()]
        if self.pairs:
            lines.append(f"  {len(self.pairs)} strongly correlated pairs, strongest:")
            lines += [f"    {a} / {b}: {rho:+.4f}" for a, b, rho in self.pairs[:count]]
        lines.append("  tightest combinations (correlation eigenvalue: members):")
        for i, value in enumerate(self.eigenvalues[:count]):
            lines.append(f"    {value:.2e}: {_terms(self.tight_combination(i))}")
        if self.loose_sigma.size:
            lines.append("  loosest combinations (sigma / expected error: members):")
            for i, value in enumerate(self.loose_sigma[:count]):
                lines.append(f"    {value:.2e}: {_terms(self.loose_combination(i))}")
        return "\n".join(lines)


def analyse_correlations(
    covariance: pd.DataFrame,
    expected_sigmas: Mapping[str, float] | None = None,
    *,
    pair_threshold: float = DEFAULT_PAIR_THRESHOLD,
) -> CorrelationReport:
    """Analyse a knob covariance such as :attr:`~accelmo.fitting.results.FitResult.covariance`.

    Args:
        covariance: Square covariance with knob names as index and columns.
        expected_sigmas: Expected size of each knob's error (the fit's prior widths or an
            error model), keyed as ``TrackingParameters.knob_sigmas``.
        pair_threshold: Smallest ``|rho|`` listed in ``pairs``.
    """
    names = list(covariance.index)
    if list(covariance.columns) != names:
        raise ValueError("covariance index and columns differ")
    matrix = covariance.to_numpy(float)
    sigma = standard_deviations(matrix)
    if not np.all(np.isfinite(matrix)) or np.any(sigma <= 0):
        raise ValueError("covariance must be finite with a positive diagonal")
    correlation = matrix / np.outer(sigma, sigma)
    correlation = 0.5 * (correlation + correlation.T)
    eigenvalues, eigenvectors = np.linalg.eigh(correlation)
    inverse_diagonal = eigenvectors**2 @ (1.0 / np.maximum(eigenvalues, EIGENVALUE_FLOOR))

    rows, cols = np.triu_indices(len(names), k=1)
    rho = correlation[rows, cols]
    strong = np.flatnonzero(np.abs(rho) >= pair_threshold)
    strong = strong[np.argsort(-np.abs(rho[strong]), kind="stable")]

    expected = knob_sigma_array(names, expected_sigmas or {})
    ratio = np.divide(sigma, expected, out=np.full(len(names), np.nan), where=expected > 0)
    scaled = np.flatnonzero(expected > 0)
    block = matrix[np.ix_(scaled, scaled)] / np.outer(expected[scaled], expected[scaled])
    variances, vectors = np.linalg.eigh(0.5 * (block + block.T))
    loose_sigma = np.sqrt(np.clip(variances[::-1], 0.0, None))

    return CorrelationReport(
        sigma=pd.Series(sigma, names),
        correlation=pd.DataFrame(correlation, names, names),
        tie_factor=pd.Series(np.sqrt(inverse_diagonal), names),
        pairs=[(names[rows[i]], names[cols[i]], float(rho[i])) for i in strong],
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
        relative_sigma=pd.Series(ratio, names),
        loose_sigma=loose_sigma,
        loose_vectors=pd.DataFrame(vectors[:, ::-1], [names[i] for i in scaled]),
    )


def _kind(name: str) -> str:
    """Knob type: ``bpmgain``, ``bpmroll``, ``corrgain``, else the attribute without its index."""
    if name.startswith(("bpm", "corrgain.")):
        return name.partition(".")[0]
    return name.rpartition(".")[2].partition("_")[0]


def _label_knobs(axis, names: list[str], *, both: bool = False) -> None:
    ticks = range(len(names))
    axis.set_xticks(ticks, names, rotation=90, fontsize=LABEL_SIZE)
    if both:
        axis.set_yticks(ticks, names, fontsize=LABEL_SIZE)


def plot_correlations(
    report: CorrelationReport, directory: Path, *, n_combinations: int = 3
) -> list[Path]:
    """Write the correlation matrix, per-knob and combination figures as PNGs.

    Knobs are grouped by type, keeping their order within a type. The loosest combinations
    are drawn only when the report has expected errors.
    """
    import matplotlib.pyplot as plt

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []

    def grouped(names: list[str]) -> tuple[list[int], list[str], list[float]]:
        order = sorted(range(len(names)), key=lambda i: _kind(names[i]))
        ordered = [names[i] for i in order]
        boundaries = [
            i - 0.5 for i in range(1, len(names)) if _kind(ordered[i]) != _kind(ordered[i - 1])
        ]
        return order, ordered, boundaries

    def width(names: list[str]) -> float:
        return max(12.0, INCHES_PER_KNOB * len(names))

    def separate(axis, boundaries: list[float]) -> None:
        for boundary in boundaries:
            axis.axvline(boundary, color="black", linewidth=0.8)

    def save(figure, name: str) -> None:
        paths.append(directory / f"{name}.png")
        figure.savefig(paths[-1], dpi=DPI)
        plt.close(figure)

    def combinations(
        names: list[str], vectors: np.ndarray, labels: list[str], title: str, file: str
    ) -> None:
        order, ordered, boundaries = grouped(names)
        figure, axes = plt.subplots(
            len(labels),
            1,
            figsize=(width(names), 3 * len(labels) + 2),
            sharex=True,
            squeeze=False,
            layout="constrained",
        )
        for i, (axis, label) in enumerate(zip(axes[:, 0], labels, strict=True)):
            axis.bar(range(len(order)), vectors[order, i])
            separate(axis, boundaries)
            axis.set_ylabel(label)
        _label_knobs(axes[-1, 0], ordered)
        figure.suptitle(title)
        save(figure, file)

    def scientific(value: float) -> str:
        mantissa, exponent = f"{value:.1e}".split("e")
        return rf"{mantissa}\times10^{{{int(exponent)}}}"

    names = list(report.sigma.index)
    order, ordered, boundaries = grouped(names)
    with plt.rc_context({"font.size": FONT_SIZE}):
        side = width(names)
        figure, axis = plt.subplots(figsize=(side + 1, side), layout="constrained")
        matrix = report.correlation.to_numpy()[np.ix_(order, order)]
        image = axis.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1)
        figure.colorbar(image, ax=axis, label="correlation", shrink=0.8)
        separate(axis, boundaries)
        for boundary in boundaries:
            axis.axhline(boundary, color="black", linewidth=0.8)
        _label_knobs(axis, ordered, both=True)
        axis.set_title("Knob correlation")
        save(figure, "correlation_matrix")

        has_expected = report.loose_sigma.size > 0
        figure, axes = plt.subplots(
            1 + has_expected,
            1,
            figsize=(side, 9),
            sharex=True,
            squeeze=False,
            layout="constrained",
        )
        axes = axes[:, 0]
        axes[0].bar(range(len(order)), report.tie_factor.iloc[order])
        axes[0].set_yscale("log")
        axes[0].set_ylabel("tie factor")
        if has_expected:
            axes[1].bar(range(len(order)), report.relative_sigma.iloc[order])
            axes[1].set_yscale("log")
            axes[1].set_ylabel(r"$\sigma$ / expected error")
        for axis in axes:
            separate(axis, boundaries)
        _label_knobs(axes[-1], ordered)
        figure.suptitle("Constraint on each knob")
        save(figure, "knob_constraints")

        count = min(n_combinations, len(names))
        combinations(
            names,
            report.eigenvectors,
            [rf"$\lambda={scientific(max(v, 0.0))}$" for v in report.eigenvalues[:count]],
            "Tightest knob combinations (best measured)",
            "tight_combinations",
        )
        if has_expected:
            count = min(n_combinations, report.loose_sigma.size)
            combinations(
                list(report.loose_vectors.index),
                report.loose_vectors.to_numpy(),
                [rf"$\sigma={scientific(v)}$" for v in report.loose_sigma[:count]],
                "Loosest knob combinations (worst measured), in units of expected error",
                "loose_combinations",
            )
    return paths
