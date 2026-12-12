"""What a fitter hands a joint fit: its data chi² and priors over named parameters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from contextlib import AbstractContextManager
    from typing import Protocol

    import numpy as np

    from accelmo.fitting.lm_loop import LMProblem
    from accelmo.fitting.priors import Prior


@dataclass
class FitObjective:
    """One fit's Levenberg-Marquardt objective, with its priors kept apart from the data.

    ``problem`` is the data chi² alone over ``names``. The priors act on the first
    ``len(widths)`` of them: ``widths`` are the zero-centred Gaussian widths (0 = free) and
    ``priors`` every other constraint. ``private`` names belong to this fit's own data
    (particle starts, per-file kicks) and are never linked to another fit.
    """

    problem: LMProblem
    names: list[str]
    initial: np.ndarray
    widths: np.ndarray
    priors: list[Prior] = field(default_factory=list)
    private: frozenset[str] = frozenset()


if TYPE_CHECKING:

    class JointCapable(Protocol):
        """A fitter that can take part in a joint fit."""

        def joint_objective(self) -> AbstractContextManager[FitObjective]:
            """Its objective, with the workers running for the duration of the context."""
            ...
