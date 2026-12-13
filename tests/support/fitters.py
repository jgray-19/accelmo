"""The one way tests build a tracking fitter."""

from __future__ import annotations

from typing import TYPE_CHECKING

from accelmo.config import TrackingDataConfig, WorkerRuntime
from accelmo.fitting.config import OutputConfig, SequenceConfig
from accelmo.tracking.config.models import MeasurementConfig, MeasurementDetails
from accelmo.tracking.fitter import FitterOptions, TrackingFitter

if TYPE_CHECKING:
    from pathlib import Path

    from accelmo.config import OptimiserConfig
    from accelmo.machine.accelerators import Accelerator
    from accelmo.poco import LevenbergMarquardtConfig
    from accelmo.tracking.plans import TrackingPlan

TWO_WORKERS = WorkerRuntime(num_workers=2)
ONE_BATCH = TrackingDataConfig(num_batches=1)


def make_fitter(
    plan: TrackingPlan,
    accelerator: Accelerator,
    data: Path | list[Path] | MeasurementConfig,
    *,
    log: Path,
    solver: OptimiserConfig | LevenbergMarquardtConfig,
    machine_state: dict[str, float] | Path | None = None,
    runtime: WorkerRuntime = TWO_WORKERS,
    tracking_data: TrackingDataConfig = ONE_BATCH,
    magnet_range: str = "$start/$end",
    include_uncertainty: bool = True,
    run_log_root: Path | None = None,
    **options,
) -> TrackingFitter:
    """A fitter on ``data``; files share ``machine_state`` and ``options`` go to FitterOptions.

    A run log is written only when ``run_log_root`` is given.
    """
    if not isinstance(data, MeasurementConfig):
        details = MeasurementDetails(machine_state=machine_state)
        data = MeasurementConfig(dict.fromkeys(data if isinstance(data, list) else [data], details))
    output = {"run_log_root": run_log_root} if run_log_root else {"write_run_log": False}
    return TrackingFitter(
        plan,
        accelerator=accelerator,
        solver=solver,
        runtime=runtime,
        tracking_data=tracking_data,
        sequence_config=SequenceConfig(magnet_range),
        measurement_config=data,
        options=FitterOptions(
            output_config=OutputConfig(
                engine_logfile=log, include_uncertainty=include_uncertainty, **output
            ),
            **options,
        ),
    )
