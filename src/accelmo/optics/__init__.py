"""Fits of magnet knobs to measured optics, with MAD-NG's own closed twiss.

:class:`OpticsFitter` fits omc3 results (:func:`load_omc3_optics`) or a MAD-X or xsuite twiss table
(:func:`from_twiss`), alone or in a joint fit. The closed orbit is not measured here; it can be
held where the initial model has it (``orbit_sigma``). Measured orbits are fitted by
:mod:`accelmo.poco`.
"""

from accelmo.optics.data import from_twiss, load_omc3_optics, share_dispersion
from accelmo.optics.fitter import (
    DEFAULT_OBSERVABLES,
    TUNE_PHASE,
    OpticsFitter,
)

__all__ = [
    "DEFAULT_OBSERVABLES",
    "TUNE_PHASE",
    "OpticsFitter",
    "from_twiss",
    "load_omc3_optics",
    "share_dispersion",
]
