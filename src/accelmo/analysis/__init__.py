"""Analysis utilities that inspect a fit without changing the optimisation.

The degeneracy checker examines the Gauss-Newton normal matrix ``A = JᵀWJ`` before a
fit for knob combinations the measurement cannot constrain. The correlation analysis
examines a fit's covariance for knobs that are determined only together.
"""

from __future__ import annotations

from accelmo.analysis.correlations import (
    CorrelationReport,
    analyse_correlations,
    plot_correlations,
)
from accelmo.analysis.degeneracy_checker import (
    DegeneracyReport,
    DegenerateDirection,
    analyse_degeneracy,
)

__all__ = [
    "CorrelationReport",
    "DegeneracyReport",
    "DegenerateDirection",
    "analyse_correlations",
    "analyse_degeneracy",
    "plot_correlations",
]
