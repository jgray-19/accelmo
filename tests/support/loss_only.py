"""Loss-only closed-orbit fitter."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from accelmo.backend import get_backend
from accelmo.config import WorkerRuntime
from accelmo.fitting.config import SequenceConfig
from accelmo.machine.accelerators import PSB
from accelmo.optimisers.levenberg_marquardt import LevenbergMarquardtConfig
from accelmo.poco import ClosedOrbitFitter, ClosedOrbitMeasurement, ClosedOrbitSeries

if TYPE_CHECKING:
    from pathlib import Path


CORRECTORS = ("kbr3dhz2l4", "kbr3dvt3l4", "kbr3dhz2l4")


KICKS = (1e-4, -1e-4, -2e-4)


KNOB_SIGMA = 1e-3


BPM_ERROR = 1e-5


ORBIT_SCALE = 1e-4  # [m]; random targets, so every residual is far from zero


SEED = 3


MAX_ITERATIONS = 8


def _accelerator(seq_psb: Path, backend: str) -> PSB:
    return PSB(
        ring=3, sequence_file=seq_psb, errors={"quad": {"k1"}}, backend=backend, dipole_fshift=False
    )  # xtrack has no fshift


def _series(seq_psb: Path, backend: str) -> list[ClosedOrbitSeries]:
    model = get_backend(backend).open_model(
        _accelerator(seq_psb, backend), magnet_range="$start/$end"
    )
    bpms = list(model.all_bpms)
    model.close()
    rng = np.random.default_rng(SEED)

    def orbit() -> pd.DataFrame:
        columns = {}
        for plane in ("X", "Y"):
            columns[plane] = rng.normal(0.0, ORBIT_SCALE, len(bpms))
            columns[f"ERR{plane}"] = np.full(len(bpms), BPM_ERROR)
        return pd.DataFrame(columns, index=bpms)

    reference = orbit()
    return [
        ClosedOrbitSeries(
            measurements=(ClosedOrbitMeasurement(orbit(), reference=reference),),
            machine_state={name: kick},
            label=f"{name}-{index}",
        )
        for index, (name, kick) in enumerate(zip(CORRECTORS, KICKS, strict=True))
    ]


def _fitter(seq_psb: Path, backend: str, *, shared_reference: bool, loss_only_trials: bool):
    series = _series(seq_psb, backend)
    model = get_backend(backend).open_model(
        _accelerator(seq_psb, backend), magnet_range="$start/$end"
    )
    names = list(model.knob_names)
    model.close()
    fitter = ClosedOrbitFitter(
        accelerator=_accelerator(seq_psb, backend),
        sequence_config=SequenceConfig(magnet_range="$start/$end"),
        series=series,
        lm_config=LevenbergMarquardtConfig(max_iterations=MAX_ITERATIONS),
        knob_sigmas=dict.fromkeys(names, KNOB_SIGMA),
        shared_reference=shared_reference,
        runtime=WorkerRuntime(num_workers=len(series)),
    )
    fitter.loss_only_trials = loss_only_trials
    return fitter
