"""Optics corrections: the trims that bring an effective model to the design optics.

An effective model (:class:`~accelmo.analysis.optics_comparison.FittedModel`: fitted knobs, their
covariance and the machine state) comes from any accelmo fit. :func:`match_optics` changes the circuits
of :func:`load_correctors` until the model has the design optics, with exact MAD-NG derivatives, and
returns a :class:`Correction`, which writes omc3-style knob files. See ``docs/correction.rst``.
"""

from accelmo.correction.correctors import Corrector, load_correctors
from accelmo.correction.goals import BETA, COUPLING, DISPERSION, PHASE, TUNE, OpticsGoals
from accelmo.correction.match import Correction, match_optics

__all__ = [
    "BETA",
    "COUPLING",
    "DISPERSION",
    "PHASE",
    "TUNE",
    "Correction",
    "Corrector",
    "OpticsGoals",
    "load_correctors",
    "match_optics",
]
