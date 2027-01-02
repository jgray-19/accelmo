"""Reusable orchestration helpers for end-to-end AC-dipole pipelines.

The accelerator-specific parts of an integration pipeline are model creation,
the accelerator options passed to omc3, and the fitted accelerator class. The
data plumbing is in :mod:`accelmo.analysis.acd_optics`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from accelmo.analysis.acd_optics import ACDOpticsAnalysisConfig, run_optics

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import pandas as pd


def run_driven_and_compensated_optics(
    acquisitions: Sequence[tuple[Path, pd.DataFrame]],
    *,
    output_dir: Path,
    config: ACDOpticsAnalysisConfig,
) -> tuple[Path, Path]:
    """The ``driven`` and ``compensated`` omc3 folders of the acquisitions."""
    folders = run_optics(
        acquisitions,
        output_dir=output_dir,
        config=config,
        compensations={"driven": "none", "compensated": "equation"},
    )
    return folders["driven"], folders["compensated"]
