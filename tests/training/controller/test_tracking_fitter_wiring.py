"""Wiring of a real :class:`TrackingFitter` on PSB ring 3.

- uncertainties are keyed by the same optimisation knob names as the fitted values;
  PSB sextupoles are used, whose ``knl[3]`` errors become ``...dk2l`` knobs;
- the tracking data config has one owner, so clamping ``num_batches`` to the data
  reaches the loop, the data manager and the worker session alike.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from tests.support.sextupole import sextupole_fitter

if TYPE_CHECKING:
    from pathlib import Path

    from accelmo.backend.madng.session import MadInterface

pytestmark = [pytest.mark.slow, pytest.mark.serial]


def test_sextupole_uncertainties_keyed_like_knobs(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface
) -> None:
    fitter = sextupole_fitter(tmp_path, seq_psb, loaded_psb_interface, num_batches=1)
    result = fitter.run()

    assert any(name.endswith(".dk2l") for name in result.knobs), list(result.knobs)
    assert list(result.uncertainties) == list(result.knobs)
    assert all(np.isfinite(sigma) and sigma > 0 for sigma in result.uncertainties.values())
    assert list(result.covariance.index) == list(result.fit_knobs) + list(result.extra)
    np.testing.assert_allclose(
        np.sqrt(np.diag(result.covariance)), list(result.uncertainties.values()), rtol=1e-12
    )


def test_num_batches_clamped_to_the_data_reaches_every_consumer(
    tmp_path: Path, seq_psb: Path, loaded_psb_interface: MadInterface
) -> None:
    fitter = sextupole_fitter(tmp_path, seq_psb, loaded_psb_interface, num_batches=10_000)
    tracking_data = fitter.tracking_data

    assert tracking_data.num_batches < 10_000
    assert fitter.loop.num_batches == tracking_data.num_batches
    assert fitter.data_manager.tracking_data is tracking_data
    session = fitter.start_session()
    try:
        assert session.tracking_data is tracking_data
    finally:
        session.terminate()
