"""A file whose mean orbit is not the model's: the multi-turn fit with and without its orbit error."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from accelmo.tracking.config import MeasurementConfig
from accelmo.tracking.fitter import TrackingFitter, tracking_lm_config
from tests.support.multiturn import START_OFFSET, _build, _truth_acd_knobs, kick_error

if TYPE_CHECKING:
    from pathlib import Path

    from accelmo.backend.madng.session import MadInterface

pytest.importorskip("xtrack_tools")
pytestmark = pytest.mark.serial

ORBIT_SIGMA = 2e-5  # m: how far the PSB orbit moves from file to file
READING_SIGMA = 1e-7  # m: far below it, so that only the orbit limits the fit


def _with_orbit(
    tmp_path: Path, seq_psb: Path, iface: MadInterface, errors: bool
) -> tuple[TrackingFitter, np.ndarray]:
    """The noiseless driven motion on an orbit that is random from BPM to BPM and constant in time."""
    fitter, starts = _build(
        tmp_path,
        seq_psb,
        iface,
        solver=tracking_lm_config(200),
        start_offset=START_OFFSET,
    )
    ((path, details),) = fitter.measurement_config.measurements.items()
    frame = pd.read_parquet(path)
    bpms = sorted(n for n in set(frame["name"].astype(str)) if "BPM" in n)
    rng = np.random.default_rng(6)
    orbit = pd.DataFrame(rng.normal(0, ORBIT_SIGMA, (len(bpms), 2)), bpms, ["x", "y"])
    rows = frame["name"].isin(bpms).to_numpy()
    names = frame.loc[rows, "name"].astype(str)
    for plane in "xy":
        frame.loc[rows, plane] += orbit[plane].reindex(names).to_numpy()
        frame.loc[rows, f"var_{plane}"] = READING_SIGMA**2
    frame.to_parquet(path, index=False)
    table = pd.DataFrame(ORBIT_SIGMA, [b.upper() for b in bpms], ["x", "y"]) if errors else None
    fitter = TrackingFitter(
        fitter.tracking_plan,
        accelerator=fitter.machine.accelerator,
        solver=tracking_lm_config(200),
        runtime=fitter.runtime,
        tracking_data=fitter.tracking_data,
        sequence_config=fitter.machine.sequence_config,
        measurement_config=MeasurementConfig({path: replace(details, orbit_errors=table)}),
        options=fitter.options,
    )
    return fitter, starts


def test_the_orbit_of_a_file_does_not_move_its_kick(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface
) -> None:
    """The kick comes from the oscillation. A constant orbit pulls it when the fit takes the orbit as
    exact, and no longer when the orbit has its error; the reported sigma then covers the error."""
    kicks = {}
    for errors in (False, True):
        folder = tmp_path / str(errors)
        folder.mkdir()
        fitter, _ = _with_orbit(folder, seq_psb, loaded_psb_interface, errors)
        kicks[errors] = fitter.run()
    exact, own = (kick_error(kicks[errors].knobs) for errors in (False, True))
    truth = _truth_acd_knobs()
    pulls = [(kicks[True].knobs[n] - truth[n]) / kicks[True].uncertainties[n] for n in truth]
    print("kick error", exact, own, "pulls", pulls)
    assert own < 1e-6
    assert own < 1e-2 * exact
    assert np.max(np.abs(pulls)) < 3
