"""A model's optics written as an omc3 measurement folder."""

from __future__ import annotations

from typing import TYPE_CHECKING

import tfs

from accelmo.analysis.optics_comparison import model_beta, model_phase_advance, model_tune

if TYPE_CHECKING:
    from pathlib import Path

    from accelmo.analysis.optics_comparison import FittedModel
    from accelmo.machine.accelerators import PSB


def write_optics(directory: Path, accelerator: PSB, truth: FittedModel) -> None:
    """The truth model's optics in omc3's file layout."""
    phase, beta = model_phase_advance(accelerator, truth), model_beta(accelerator, truth)
    tune = model_tune(accelerator, truth).value[:, 0]
    headers = {"Q1": float(tune[0]), "Q2": float(tune[1])}
    for row, plane in enumerate("xy"):
        key = plane.upper()
        pairs = tfs.TfsDataFrame(
            {
                "NAME": [a for a, _ in phase.points],
                "NAME2": [b for _, b in phase.points],
                f"PHASE{key}": phase.value[row] % 1.0,
                f"ERRPHASE{key}": 1e-4,
            },
            headers=headers,
        )
        tfs.write(directory / f"phase_{plane}.tfs", pairs)
        points = tfs.TfsDataFrame(
            {
                "NAME": [name for (name,) in beta.points],
                f"BET{key}": beta.value[row],
                f"ERRBET{key}": 1e-3,
            }
        )
        tfs.write(directory / f"beta_phase_{plane}.tfs", points)
