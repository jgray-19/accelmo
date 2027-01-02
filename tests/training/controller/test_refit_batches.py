"""A second run of one fitter covers all of its data."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from tests.support.sextupole import sextupole_fitter

if TYPE_CHECKING:
    from pathlib import Path

    from accelmo.backend.madng.session import MadInterface

pytestmark = pytest.mark.serial


def test_the_loop_runs_the_batches_the_reloaded_data_are_split_into(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface
) -> None:
    """The first run releases the data; the second loads them in the batches asked for since."""
    fitter = sextupole_fitter(tmp_path, seq_psb, loaded_psb_interface, num_batches=1)
    fitter.run()
    asked = 3  # not a divisor of the turns
    fitter.tracking_data = replace(fitter.tracking_data, num_batches=asked)

    fitter.run()

    assert fitter.tracking_data.num_batches == asked
    assert fitter.loop.num_batches == fitter.tracking_data.num_batches
