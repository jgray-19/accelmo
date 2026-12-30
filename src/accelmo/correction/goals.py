"""The optics a correction works on: which functions, where, and how close is close enough."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from accelmo.backend.protocol import END_MARKER
from accelmo.optics import TUNE_PHASE

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

#: Phase functions, corrected as the advance between neighbouring BPMs.
PHASES = ("mu1", "mu2")
#: Functions whose deviation is relative to the design value.
RELATIVE = ("betx", "bety")

#: Tolerances of the common families. Phase and tune in turns, beta relative, dispersion in m.
PHASE: dict[str, float] = {"mu1": 1e-3, "mu2": 1e-3}
TUNE: dict[str, float] = {"q1": 1e-4, "q2": 1e-4}
BETA: dict[str, float] = {"betx": 1e-2, "bety": 1e-2}
DISPERSION: dict[str, float] = {"dx": 2e-2, "dy": 2e-2}
COUPLING: dict[str, float] = {"f1001r": 2e-3, "f1001i": 2e-3}


@dataclass(frozen=True)
class OpticsGoals:
    """Tolerances (1 sigma) of the deviation from the design optics.

    Any MAD-NG optical function may be a goal (``betx``, ``alfx``, ``dpx``, ...); ``q1`` and ``q2`` are
    the tunes, ``f1001r`` and ``f1001i`` the parts of a driving term. Families add up:
    ``OpticsGoals(PHASE | TUNE | COUPLING, elements={"IP1": {"betx": 1e-2}})``.
    """

    #: Function -> tolerance, at every BPM.
    functions: Mapping[str, float]
    #: Element name -> its own functions and tolerances (beta*).
    elements: Mapping[str, Mapping[str, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.functions and not self.elements:
            raise ValueError("A correction needs at least one goal")
        for name, tolerance in self._all():
            if not tolerance > 0:
                raise ValueError(f"The tolerance of {name} must be > 0, got {tolerance}")
        phases = {n for goals in self.elements.values() for n in goals if n in (*PHASES, *TUNE)}
        if phases:
            raise ValueError(f"{sorted(phases)} cannot be a goal at one element")

    def _all(self) -> list[tuple[str, float]]:
        at_elements = [item for goals in self.elements.values() for item in goals.items()]
        return [*self.functions.items(), *at_elements]

    @property
    def twiss_functions(self) -> tuple[str, ...]:
        """The functions the twiss has to give."""
        return tuple(dict.fromkeys(TUNE_PHASE.get(name, name) for name, _ in self._all()))

    @property
    def observed(self) -> tuple[str, ...]:
        """The elements the twiss has to give besides the BPMs."""
        end = (END_MARKER,) if set(self.functions) & set(TUNE_PHASE) else ()
        return (*self.elements, *end)

    def select(
        self, names: Sequence[str], values: np.ndarray, jacobian: np.ndarray
    ) -> tuple[pd.Series, np.ndarray]:
        """The goals' values, indexed by (function, place), and their Jacobian, from a twiss.

        ``values`` ``(functions, places)`` and ``jacobian`` ``(functions, places, knobs)`` follow
        :attr:`twiss_functions` and ``names``.
        """
        rows = {name: i for i, name in enumerate(self.twiss_functions)}
        place = {name: i for i, name in enumerate(names)}
        bpms = [i for i, name in enumerate(names) if name not in self.observed]
        labels, picked, slopes = [], [], []

        def add(function: str, places: list[str], value: np.ndarray, slope: np.ndarray) -> None:
            labels.extend((function, p) for p in places)
            picked.append(value)
            slopes.append(slope)

        for function in self.functions:
            row = rows[TUNE_PHASE.get(function, function)]
            value, slope = values[row], jacobian[row]
            if function in TUNE_PHASE:
                end = place[END_MARKER]
                add(function, ["ring"], value[[end]], slope[[end]])
            elif function in PHASES:
                pairs = [f"{names[a]}>{names[b]}" for a, b in pairwise(bpms)]
                add(function, pairs, np.diff(value[bpms]), np.diff(slope[bpms], axis=0))
            else:
                add(function, [names[i] for i in bpms], value[bpms], slope[bpms])
        for element, functions in self.elements.items():
            at = [place[element]]
            for function in functions:
                add(function, [element], values[rows[function]][at], jacobian[rows[function]][at])
        index = pd.MultiIndex.from_tuples(labels, names=["function", "place"])
        return pd.Series(np.concatenate(picked), index=index), np.concatenate(slopes)

    def tolerances(self, index: pd.MultiIndex) -> np.ndarray:
        """Tolerance of every goal of :meth:`select`."""
        return np.array(
            [
                self.elements[place][function]
                if place in self.elements
                else self.functions[function]
                for function, place in index
            ]
        )


def deviation(value: pd.Series, design: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Deviation from the design (beta: relative; phases: the nearest turn) and its slope in ``value``."""
    if not value.index.equals(design.index):
        raise ValueError("The model and the design have different BPMs")
    function = value.index.get_level_values("function")
    slope = 1.0 / np.where(function.isin(RELATIVE), design.to_numpy(), 1.0)
    difference = value.to_numpy() - design.to_numpy()
    turns = function.isin([*PHASES, *TUNE_PHASE])
    difference = np.where(turns, difference - np.round(difference), difference)
    return difference * slope, slope
