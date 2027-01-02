"""The automatic score of a finished fit, when its ``OutputConfig`` names a measured optics folder."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import TYPE_CHECKING

from accelmo.analysis.optics_comparison import score_fit
from accelmo.machine.machine_state import resolve_machine_state

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    import pandas as pd

    from accelmo.config import OutputConfig
    from accelmo.machine.accelerators import Accelerator
    from accelmo.machine.machine_state import MachineState

logger = logging.getLogger(__name__)


def score_result(
    accelerator: Accelerator,
    output_config: OutputConfig,
    knobs: Mapping[str, float],
    covariance: pd.DataFrame | None,
    *,
    name: str,
    machine_state: MachineState | None,
    b2_errors: Path | None,
) -> None:
    """Score ``knobs`` (fit names) if a measured optics folder is configured.

    A failure is logged with its traceback, not raised: the caller still has to return the fit.
    """
    if output_config.measured_optics is None:
        return
    if covariance is None:
        logger.error("%s: NOT SCORED, the fit has no covariance", name)
        return
    try:
        score_fit(
            accelerator,
            knobs,
            covariance,
            output_config.measured_optics,
            output_config.score_dir / f"{datetime.now():%Y%m%d_%H%M%S}_{name}",
            machine_state={} if machine_state is None else resolve_machine_state(machine_state),
            b2_errors=b2_errors,
            acd=output_config.acd_optics,
        )
    except Exception:
        logger.exception("%s: NOT SCORED, scoring failed; the fit result is unaffected", name)
