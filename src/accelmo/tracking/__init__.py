"""Tracking fits: magnet knobs from turn-by-turn BPM data, by gradient descent or LM.

:class:`TrackingFitter` takes a plan (:mod:`accelmo.tracking.plans`) saying what is tracked. It
shares the machine setup, worker pool and results of :mod:`accelmo.fitting` with the closed-orbit
and closed-twiss fitters of :mod:`accelmo.poco`.
"""

from accelmo.tracking.config import (
    CheckpointConfig,
    MeasurementConfig,
    MeasurementDetails,
    single_measurement_config,
)
from accelmo.tracking.data_manager import DataManager, FileTracks
from accelmo.tracking.fitter import FitterOptions, TrackingFitter
from accelmo.tracking.optimisation.loop import EpochState, OptimisationLoop
from accelmo.tracking.optimisation.scheduler import LRScheduler
from accelmo.tracking.plans import (
    ACDArcByArcTrackingPlan,
    ACDMultiTurnTrackingPlan,
    ACDTrackingPlan,
    ArcByArcTrackingPlan,
    KickerTrackingPlan,
    TrackingPlan,
    WorkerRangeSpec,
)
from accelmo.tracking.ranges import extract_bpm_range_names
from accelmo.tracking.session import TrackingSession

__all__ = [
    "ACDArcByArcTrackingPlan",
    "ACDMultiTurnTrackingPlan",
    "ACDTrackingPlan",
    "ArcByArcTrackingPlan",
    "CheckpointConfig",
    "DataManager",
    "EpochState",
    "FileTracks",
    "FitterOptions",
    "KickerTrackingPlan",
    "LRScheduler",
    "MeasurementConfig",
    "MeasurementDetails",
    "OptimisationLoop",
    "TrackingFitter",
    "TrackingPlan",
    "TrackingSession",
    "WorkerRangeSpec",
    "extract_bpm_range_names",
    "single_measurement_config",
]
