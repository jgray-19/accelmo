"""The AC-dipole kickers of an xsuite line: insertion, voltage knobs and the drive."""

from __future__ import annotations

from typing import TYPE_CHECKING

import xtrack as xt
from pymadng_utils.mad.ac_kickers import AC_KICKERS, KICKER_SPECS

if TYPE_CHECKING:
    from collections.abc import Sequence

    from accelmo.machine.accelerators import Accelerator

#: AC-dipole ramp (turns) that keeps the kick constant.
FLAT_RAMP = [0, 0, 2**31, 2**31]
#: MAD-NG counts the first tracked turn as turn 1 in the AC-kicker phase; xtrack counts from 0.
AC_FIRST_TURN = 1
AC_KINDS = ("hackicker", "vackicker")
AC_KIND = {name: AC_KINDS[plane] for name, plane, _ in KICKER_SPECS}


def insert_acd_markers(
    env: xt.Environment, names: list[str], accelerator: Accelerator, *, kickers: bool
) -> None:
    """Before- and after-marker at the thin AC-dipole element, with the AC kickers between."""
    acd = accelerator.ac_dipole_name.lower()
    if acd not in names:
        raise ValueError(f"AC-dipole element {acd!r} is not in the sequence")
    before = accelerator.acd_marker_name("before").lower()
    after = accelerator.acd_marker_name("after").lower()
    for marker in (before, after):
        env.new(marker, "Marker")
    for kicker, plane, _ in KICKER_SPECS if kickers else ():
        env.elements[kicker] = xt.ACDipole(
            plane="h" if plane == 0 else "v", volt=0.0, freq=0.0, lag=0.0, ramp=FLAT_RAMP
        )
    index = names.index(acd)
    length = float(getattr(env.element_dict[acd], "length", 0.0))
    if length == 0.0:
        core = [acd]
        first = last = []
    else:  # MAD-NG thins a thick AC dipole to its centre
        first, last = (f"{acd}_{side}" for side in ("entry", "exit"))
        for half in (first, last):
            env.new(half, "Drift", length=length / 2, model="exact")
        core = [f"{acd}_thin"]
        env.new(core[0], "Marker")
        first, last = [first], [last]
    names[index : index + 1] = [
        *first,
        before,
        *core,
        *(AC_KICKERS if kickers else ()),
        after,
        *last,
    ]


def bind_ac_voltage(
    env: xt.Environment, line: xt.Line, accelerator: Accelerator, kicker: str, file_index: int
) -> None:
    """The kicker follows its file's voltage knob (one knob per kicker with a single file)."""
    files = accelerator.acd_files
    knobs = [f"{kicker}.volt"] if files == 1 else [f"{kicker}.volt_f{i}" for i in range(files)]
    for knob in knobs:
        env.vars[knob] = 0.0
    line.element_refs[kicker].volt = env.vars[knobs[0 if files == 1 else file_index]]


def set_ac_drive(
    line: xt.Line, freqs: Sequence[float], turn_offset: int, *, reverse: bool = False
) -> None:
    """Drive tunes ``(h, v)``; xtrack turn ``t`` acts as MAD-NG turn ``t + AC_FIRST_TURN + turn_offset``.

    The xtrack ``lag`` is in turns, as MAD-NG's. ``reverse`` flips the kick (half a period
    of lag): a forced backtrack applies the ``ACDipole`` kick unchanged.
    """
    for kicker, plane, lag in KICKER_SPECS:
        element = line.element_dict[kicker]
        element.freq = float(freqs[plane])
        element.lag = lag + (AC_FIRST_TURN + turn_offset) * float(freqs[plane]) + 0.5 * reverse
