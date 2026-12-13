"""The run/interrupt/cleanup shape every fitter shares."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable

    from accelmo.runlog import RunLog

LOGGER = logging.getLogger(__name__)

T = TypeVar("T")


def run_with_workers(
    body: Callable[[], T],
    *,
    fallback: Callable[[KeyboardInterrupt], T],
    stop_workers: Callable[[], None],
    run_log: RunLog | None = None,
) -> T:
    """Run ``body``; on Ctrl-C return ``fallback(interrupt)`` (the best result so far) instead.

    The workers are stopped and the run log closed however the run ends;
    any other exception propagates once they are.
    """
    try:
        return body()
    except KeyboardInterrupt as interrupt:
        LOGGER.warning(
            "KeyboardInterrupt: stopping the optimisation early with the best result so far."
        )
        return fallback(interrupt)
    finally:
        stop_workers()
        if run_log is not None:
            run_log.close()
