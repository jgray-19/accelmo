"""Solver, data and noise settings shared by the fitter tests."""

from __future__ import annotations

from accelmo.config import OptimiserConfig, TrackingDataConfig, WorkerRuntime
from accelmo.optimisers.levenberg_marquardt import LevenbergMarquardtConfig
from tests.support.tracks import MOMENTUM_STD_DEV

# Measurement noise assigned to the synthetic tracks' variance columns.
#: Iterations of the tests' Levenberg-Marquardt tracking fits.
LM_TEST_ITERATIONS = 30
#: For tests that need an LM fitter but no convergence.
ONE_STEP_LM = LevenbergMarquardtConfig(max_iterations=1)


#: Chi² per weighted point of a loss of 1 in units of the largest weight (1/σ_p², 4 observables).
UNIT_LOSS = 1.0 / (4 * MOMENTUM_STD_DEV**2)


def _make_optimiser_config_quad() -> OptimiserConfig:
    return OptimiserConfig(
        max_epochs=300,
        warmup_epochs=200,
        warmup_lr_start=1e-4,
        max_lr=1e-4,
        min_lr=1e-4,
    )


QUAD_RUNTIME = WorkerRuntime(num_workers=8)


QUAD_TRACKING_DATA = TrackingDataConfig(num_batches=2)
