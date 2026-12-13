"""The epoch-end hook that refreshes the workers' start coordinates."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from accelmo.fitting.bpm_readout import without_bpm_readout
from accelmo.tracking.lm_problem import StartGainMap

if TYPE_CHECKING:
    from collections.abc import Callable

    from accelmo.tracking.fitter import InitialConditionsCallback


def initial_conditions_hook(
    callback: InitialConditionsCallback,
    fixed_model_values: dict[str, float],
    push: Callable[[np.ndarray], None],
) -> Callable[[dict[str, float], dict[str, float]], str | None]:
    """An epoch-end hook that pushes ``callback``'s new start coordinates with ``push``.

    The optimiser only carries this stage's knobs, but the workers track through the
    full model: ``fixed_model_values`` (fixed strengths and ``pt`` from
    ``initial_knob_strengths``) are merged into the knobs the callback sees, or it
    would rebuild initial conditions from the bare model defaults. An empty
    ``best_knobs`` stays empty so the callback can skip early epochs. The best
    knobs keep the fitted ``bpmgain.*`` entries so the callback can correct the
    readings it reconstructs from; the current knobs carry none.

    The hook returns a fragment for the epoch log line: ``dic`` is the mean absolute
    change per component since the previous update and ``dic0`` the mean absolute
    drift since the first one. They separate an update that is converging (``dic``
    falling, ``dic0`` settling), one that never moved the conditions (both zero), and
    a callback that keeps returning ``None``, which emits no fragment.
    """
    fixed = dict(fixed_model_values)
    # First and previous pushed coordinates, set on the first successful update so
    # a failing first call cannot become the drift baseline.
    pushed: dict[str, np.ndarray] = {}

    def hook(current_knobs: dict[str, float], best_knobs: dict[str, float]) -> str | None:
        current_knobs = without_bpm_readout(current_knobs)
        new_coords = callback(
            {**fixed, **current_knobs}, {**fixed, **best_knobs} if best_knobs else best_knobs
        )
        if new_coords is None:
            return None
        if isinstance(new_coords, StartGainMap):
            raise TypeError("A StartGainMap callback needs the LM fit with starts_follow_gains")
        push(new_coords)

        first = pushed.setdefault("first", new_coords)
        previous = pushed.get("previous", new_coords)
        pushed["previous"] = new_coords
        # Mean over particles and components, so the number stays comparable
        # whatever the tracking mode's particle count is.
        step = float(np.abs(new_coords - previous).mean())
        drift = float(np.abs(new_coords - first).mean())
        return f"dic={step:.2e}, dic0={drift:.2e}"

    return hook
