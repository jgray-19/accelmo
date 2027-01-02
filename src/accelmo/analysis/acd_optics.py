"""ACD optics of a fitted model: track it in xtrack, analyse with omc3, Monte Carlo the knobs.

For machines whose optics change too fast for the closed twiss of
:mod:`accelmo.analysis.optics_comparison` to stand for an ACD measurement (LHC). The model data
go through the same Harpy and compensation settings as the measurement. The result is a
:class:`~accelmo.analysis.optics_comparison.Prediction`, so ``compare`` and the plots are shared.
"""

from __future__ import annotations

import multiprocessing
import os
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from omc3.hole_in_one import hole_in_one_entrypoint
from turn_by_turn.structures import TbtData, TransverseData

from accelmo.analysis.optics_comparison import (
    Prediction,
    read_measured_beta,
    read_measured_phase,
)
from accelmo.backend import get_backend

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import pandas as pd

    from accelmo.machine.accelerators.base import Accelerator

N_SAMPLES = 50
SEED = 0
MAX_WORKERS = 8


@dataclass(frozen=True)
class ACDOpticsAnalysisConfig:
    """Configuration shared by the Harpy and optics-analysis stages."""

    model_dir: Path
    harpy_options: Mapping[str, Any]
    optics_options: Mapping[str, Any]
    #: As the measurement was analysed. LHC beam 2 needs ``model``: ``equation`` is wrong there.
    compensation: str = "equation"


@dataclass(frozen=True)
class AcdDrive:
    """The AC-dipole excitation of the measurement."""

    driven_tunes: tuple[float, float]
    horizontal_excitation: float
    vertical_excitation: float
    ramp_turns: int
    flattop_turns: int


def long_frame_to_tbt_data(frame: pd.DataFrame, *, source_file: Path) -> TbtData:
    """Convert long-form ``name/turn/x/y`` data into Harpy's in-memory type."""
    names = list(dict.fromkeys(frame["name"].astype(str)))
    turns = sorted(int(turn) for turn in frame["turn"].unique())

    def matrix(plane: str) -> pd.DataFrame:
        result = (
            frame.pivot(index="name", columns="turn", values=plane)
            .reindex(index=names, columns=turns)
            .astype(float)
        )
        if result.isna().any().any():
            raise ValueError(f"Incomplete {plane}-plane turn-by-turn matrix")
        return result

    return TbtData(
        matrices=[TransverseData(X=matrix("x"), Y=matrix("y"))],
        nturns=len(turns),
        bunch_ids=[0],
        meta={"file": str(source_file)},
    )


def run_optics(
    acquisitions: Sequence[tuple[Path, pd.DataFrame]],
    *,
    output_dir: Path,
    config: ACDOpticsAnalysisConfig,
    compensations: Mapping[str, str],
) -> dict[str, Path]:
    """Harpy over every ``(source_file, frame)`` acquisition, then optics per ``{folder: mode}``.

    omc3 takes its errors from the spread across acquisitions, so one file gives zero errors.
    """
    if not acquisitions:
        raise ValueError("At least one acquisition is required")
    source_files = [source for source, _ in acquisitions]
    counts = Counter(source.name for source in source_files)
    duplicates = sorted(name for name, count in counts.items() if count > 1)
    if duplicates:
        raise ValueError(f"Acquisitions must have distinct file names; repeated: {duplicates}")
    if config.harpy_options.get("clean", False):
        raise ValueError("Harpy cleaning is disabled: clean the turn-by-turn data beforehand")

    lin_dir = output_dir / "lin_files"
    lin_dir.mkdir(parents=True, exist_ok=True)
    hole_in_one_entrypoint(
        harpy=True,
        optics=False,
        files=[long_frame_to_tbt_data(frame, source_file=source) for source, frame in acquisitions],
        outputdir=lin_dir,
        tbt_datatype="tbt_data",
        model_dir=config.model_dir,
        **{**config.harpy_options, "clean": False},
    )
    folders = {}
    for folder, compensation in compensations.items():
        folders[folder] = output_dir / folder
        hole_in_one_entrypoint(
            harpy=False,
            optics=True,
            files=[lin_dir / source.name for source in source_files],
            outputdir=folders[folder],
            model_dir=config.model_dir,
            compensation=compensation,
            **config.optics_options,
        )
    return folders


def _tracked_optics(
    accelerator: Accelerator,
    machine_state: Mapping[str, float],
    knobs: Mapping[str, float],
    drive: AcdDrive,
    config: ACDOpticsAnalysisConfig,
    beta_source: str,
    b2_errors: Path | None,
) -> dict[str, dict[str, pd.DataFrame]]:
    """omc3 phase and beta tables of one knob set tracked with the AC dipole."""
    frame = get_backend("xtrack").track_acd(accelerator, machine_state, knobs, drive, b2_errors)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch:
        folder = run_optics(
            [(Path("model.sdds"), frame)],
            output_dir=Path(scratch),
            config=config,
            compensations={"compensated": config.compensation},
        )["compensated"]
        return {
            "phase": read_measured_phase(folder),
            "beta": read_measured_beta(folder, beta_source),
        }


def sample_knobs(
    knobs: pd.Series, covariance: pd.DataFrame, n_samples: int = N_SAMPLES
) -> list[dict[str, float]]:
    """Gaussian knob sets about ``knobs``; parameters that are not knobs (gains) are dropped."""
    names = list(knobs.index)
    matrix = covariance.reindex(index=names, columns=names, fill_value=0.0).to_numpy(float)
    draws = np.random.default_rng(SEED).multivariate_normal(
        knobs.to_numpy(float), matrix, size=n_samples, method="eigh"
    )
    return [dict(zip(names, map(float, row), strict=True)) for row in draws]


def _prediction(tables: list[dict[str, pd.DataFrame]], *, wrap: bool) -> Prediction:
    """First table is the fitted model, the rest are samples; sigma is their spread."""
    planes = list(tables[0])
    points = [
        point
        for point in tables[0][planes[0]].index
        if all(point in table[plane].index for table in tables for plane in planes)
    ]
    stack = np.array(
        [
            [table[plane].loc[points, "value"].to_numpy(float) for plane in planes]
            for table in tables
        ]
    )
    value, spread = stack[0], stack[1:] - stack[0]
    keys = [point if isinstance(point, tuple) else (point,) for point in points]
    if len(tables) == 1:
        return Prediction(keys, value, None)
    if wrap:
        spread -= np.round(spread)
    spread -= spread.mean(axis=0)
    covariance = np.einsum("spi,spj->pij", spread, spread) / (len(spread) - 1)
    return Prediction(keys, value, np.sqrt(np.einsum("pii->pi", covariance)), covariance)


def model_acd_optics(
    accelerator: Accelerator,
    machine_state: Mapping[str, float],
    knobs: pd.Series,
    covariance: pd.DataFrame | None,
    drive: AcdDrive,
    config: ACDOpticsAnalysisConfig,
    *,
    beta_source: str = "phase",
    n_samples: int = N_SAMPLES,
    b2_errors: Path | None = None,
) -> dict[str, Prediction]:
    """``{"phase", "beta"}`` of the tracked ACD model with its Monte Carlo knob sigma."""
    samples = [] if covariance is None else sample_knobs(knobs, covariance, n_samples)
    knob_sets = [dict(knobs.astype(float)), *samples]
    workers = min(MAX_WORKERS, len(knob_sets), len(os.sched_getaffinity(0)))
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [
            pool.submit(
                _tracked_optics,
                accelerator,
                machine_state,
                values,
                drive,
                config,
                beta_source,
                b2_errors,
            )
            for values in knob_sets
        ]
        results = [future.result() for future in futures]
    return {
        "phase": _prediction([result["phase"] for result in results], wrap=True),
        "beta": _prediction([result["beta"] for result in results], wrap=False),
    }
