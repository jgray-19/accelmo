"""Names of settable magnet strengths (``MQ.1.dk1l``, ``BR.QFO11.dx``), shared by every backend."""

from __future__ import annotations

from pymadng_utils.mad.accelerator_mad_interface import MAGNET_STRENGTH_SUFFIXES, MULTIPOLE_ATTRS


def is_magnet_strength_name(name: str) -> bool:
    """True if ``name`` is a settable magnet-strength name (e.g. ``MQ.1.dk1l``).

    Callers use it to tell a genuine magnet strength from a stray or mistyped knob name
    before routing values to the model.
    """
    return any(name.endswith(suffix) for suffix in MAGNET_STRENGTH_SUFFIXES)


def absolute_name_from_dk_knob(knob_name: str) -> str | None:
    """Map a ``<element>.dk<n>l`` / ``.dk<n>sl`` knob name to its absolute strength name."""
    for abs_attr, mp in MULTIPOLE_ATTRS.items():
        if not mp.is_delta and knob_name.endswith(f".{mp.dk_suffix}"):
            return knob_name[: -(len(mp.dk_suffix) + 1)] + f".{abs_attr}"
    return None
