"""Thick magnets that are exact drifts: found here, replaced by the model."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import xtrack as xt

#: Thick magnets that are exact drifts when every strength is zero, and their strength attributes.
ZERO_FIELD_STRENGTHS = {
    "Quadrupole": ("k1", "k1s"),
    "Sextupole": ("k2", "k2s"),
    "Octupole": ("k3", "k3s"),
}
ZERO_FIELD_ATTRIBUTES = (
    "knl",
    "ksl",
    "knl_rel",
    "ksl_rel",
    "shift_x",
    "shift_y",
    "shift_s",
    "rot_s_rad",
)


def zero_field_magnets(line: xt.Line, knobbed: set[str]) -> set[str]:
    """Thick magnets with no field, offset or tilt, and no knob (``knobbed``: upper-case names)."""
    off: set[str] = set()
    for name in dict.fromkeys(line.element_names):
        element = line.element_dict[name]
        strengths = ZERO_FIELD_STRENGTHS.get(type(element).__name__)
        if strengths is None or not float(element.length) > 0.0:
            continue
        attributes = (*strengths, *ZERO_FIELD_ATTRIBUTES)
        if any(np.any(np.asarray(getattr(element, a)) != 0.0) for a in attributes):
            continue
        if name.upper() in knobbed:
            continue
        off.add(name)
    return off
