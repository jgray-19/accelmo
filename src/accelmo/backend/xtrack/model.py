"""The xsuite line of one accelerator: knobs as line variables, observed BPMs, machine state.

Element names are upper case on the accelmo side (as in MAD-NG) and lower case in xsuite.
Knobs keep the MAD-NG names (``<ELEMENT>.dk1l``, ``.dk0l``, ``.kick``) and the integrated
convention: ``dk1l`` adds ``dk1l / L`` to the quadrupole ``k1``.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import xtrack as xt
from pymadng_utils.mad.ac_kickers import AC_KICKERS
from pymadng_utils.physics import particle_mass

from accelmo.backend.xtrack.ac_kickers import (
    AC_KIND,
    AC_KINDS,
    bind_ac_voltage,
    insert_acd_markers,
    set_ac_drive,
)
from accelmo.backend.xtrack.sequence import (
    load_environment,
    madx_element_kinds,
    madx_killed_fringes,
    range_indices,
)
from accelmo.machine.b2_errors import check_b2_elements, read_b2_errors, read_skew_errors
from accelmo.machine.knobs import OFF_STRENGTHS, Element, plan_knobs
from accelmo.machine.machine_state import MachineState, resolve_machine_state
from accelmo.machine.patterns import lua_to_regex

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from accelmo.machine.accelerators import Accelerator


# Worker output (progress bars, xtrack's own deprecated names) would print over the dashboard.
xt.settings.progress_indicator = "suppress"
warnings.filterwarnings(
    "ignore",
    message=r"(SRotation|XRotation|YRotation|XYShift) is deprecated",
    category=FutureWarning,
)

QUAD_MODEL = "mat-kick-mat-exact"
QUAD_INTEGRATOR = "yoshida-6"
QUAD_KICKS = 28  # four yoshida-6 slices: converged to 1e-14 m per PSB quadrupole
BEND_CORE = "bend-kick-bend"
BEND_INTEGRATOR = "yoshida-6"
BEND_KICKS = 1  # yoshida-6 rounds up to a full 7-kick slice
GRADIENT_BEND_KICKS = 28  # converged to 1e-8 m for a 1.5 m bend with k1 = 0.4
THICK_TYPES = ("Sextupole", "Octupole", "Multipole")
THICK_MODEL = "drift-kick-drift-exact"
THICK_KICKS = 32  # equals the MAD-NG nslice
#: (kind, attribute) -> knob suffix; the only knob types this backend builds. xsuite thin
#: ``Multipole`` correctors have no TPSA fields, so corrector kicks are machine state only.
_SUPPORTED = {
    ("quadrupole", "k1"): "dk1l",
    ("quadrupole", "k1s"): "dk1sl",
    ("quadrupole", "tilt"): "tilt",
    ("sbend", "k0"): "dk0l",
    ("sbend", "k1s"): "dk1sl",
    ("rbend", "k0"): "dk0l",
}


def _gradient_bends(env: xt.Environment, names: Sequence[str]) -> list[str]:
    """Bends with a normal gradient; skew, sextupole and higher terms differ from MAD-NG."""
    bends = []
    for name in names:
        element = env.element_dict[name]
        if not isinstance(element, (xt.Bend, xt.RBend)):
            continue
        if element.k2 != 0 or np.any(element.knl[2:]) or np.any(element.ksl):
            raise ValueError(f"Bend {name!r} has skew, sextupole or higher components")
        if element.k1 == 0 and element.knl[1] == 0:
            continue
        if isinstance(element, xt.RBend):
            raise NotImplementedError(f"xtrack backend: rbend {name!r} with a gradient")
        bends.append(name)
    return bends


def _value_of(ref, value):
    """The deferred expression behind ``ref``, so that it keeps following its variables."""
    return float(value) if ref._expr is None else ref._expr


def enable_quadrupole_fringe(line: xt.Line) -> None:
    """Give every quadrupole its hard-edge fringe, as MAD-NG's ``fringe`` flag does."""
    table = line.get_table()
    names = table.rows[table.element_type == "Quadrupole"].name
    for name in names:
        line.element_dict[name].edge_entry_active = True
        line.element_dict[name].edge_exit_active = True


class XtrackModel:
    """One xsuite line with knobs; ``line`` is rebuilt by :meth:`cycle_to_start`."""

    def __init__(
        self,
        accelerator: Accelerator,
        *,
        magnet_range: str = "$start/$end",
        bpm_range: str | None = None,
        bad_bpms: Sequence[str] | None = None,
        machine_state: MachineState | None = None,
        initial_model_values: Mapping[str, float] | None = None,
        file_index: int = 0,
        b2_errors: Path | None = None,
        acd_markers: bool = False,
    ) -> None:
        if accelerator.seq_dir != 1:
            raise NotImplementedError(
                "xtrack backend: backward sequences (LHC beam 2) are not supported"
            )
        if accelerator.optimise_energy:
            raise NotImplementedError("xtrack backend: pt knobs are not supported")
        self.accelerator = accelerator
        self.file_index = file_index
        self.magnet_range = magnet_range
        self.bpm_range = bpm_range or magnet_range
        self.bad_bpms = {name.upper() for name in bad_bpms or ()}
        sequence_file = Path(accelerator.sequence_file)
        self.kinds = madx_element_kinds(sequence_file)
        self.env = load_environment(sequence_file)
        full = self.env[accelerator.seq_name.lower()]
        self.particle_ref = xt.Particles(
            mass0=particle_mass(accelerator.particle) * 1e9, energy0=accelerator.energy * 1e9
        )
        table = full.get_table()
        self.gradient_bends = set(_gradient_bends(self.env, full.element_names))
        self.killed_fringes = madx_killed_fringes(sequence_file)
        # MAD-NG tracks with a 100 m aperture; the TPSA kernels have no aperture elements.
        self.names = [
            name
            for name, kind in zip(full.element_names, table.element_type)
            if not str(kind).startswith("Limit")
        ]
        self._replace_idle_cavities()
        if acd_markers or accelerator.has_ac_kickers:
            insert_acd_markers(
                self.env, self.names, accelerator, kickers=accelerator.has_ac_kickers
            )
        self.line = self._make_line(self.names)
        if b2_errors is not None:
            self._apply_b2_errors(b2_errors, machine_state)
        if machine_state is not None:
            self.set_vars(resolve_machine_state(machine_state))
        self.knob_names: list[str] = []
        self._create_knobs()
        if initial_model_values:
            self.apply_initial_model_values(initial_model_values)
        self.recount_bpms()

    def _replace_idle_cavities(self) -> None:
        """Voltage-free cavities become exact drifts (as MAD-NG; xtrack's cavity drift is not exact)."""
        for i, name in enumerate(self.names):
            element = self.env.element_dict[name]
            if not isinstance(element, xt.Cavity) or float(element.voltage) != 0.0:
                continue
            drift = f"{name}_drift"
            self.env.new(drift, "Drift", length=float(element.length), model="exact")
            self.names[i] = drift

    def _apply_b2_errors(self, b2_errors: Path, machine_state: MachineState | None) -> None:
        """Add each tabulated K1L to ``knl[1]`` and K1SL to ``ksl[1]`` of its element (MAD-NG ``knl[2]``, ``ksl[2]``)."""
        by_upper = {name.upper(): name for name in self.names}
        table = read_b2_errors(b2_errors, machine_state)
        check_b2_elements([name for name in table if name.upper() not in by_upper], b2_errors)
        for name, k1l in table.items():
            if k1l != 0:
                self.line[by_upper[name.upper()]].knl[1] += k1l
        for name, k1sl in read_skew_errors(b2_errors).items():
            self.line[by_upper[name.upper()]].ksl[1] += k1sl

    def _make_line(self, names: list[str]) -> xt.Line:
        line = self.env.new_line(components=names)
        line.particle_ref = self.particle_ref.copy()
        line.configure_drift_model(model="exact")
        # Before the quadrupole and bend models, which reset the kicks of corrector elements
        table = line.get_table()
        for element_type in THICK_TYPES:
            rows = table.rows[table.element_type == element_type]
            if len(rows.name):
                line.set(
                    rows,
                    model=THICK_MODEL,
                    integrator=QUAD_INTEGRATOR,
                    num_multipole_kicks=THICK_KICKS,
                )
        # configure_bend_model sets the kicks of every element, so the quadrupoles come after
        # "full" adds the multipole fringe, set below on the bends that have it
        line.configure_bend_model(
            core=BEND_CORE,
            edge="dipole-only",
            integrator=BEND_INTEGRATOR,
            num_multipole_kicks=BEND_KICKS,
        )
        for name in self.gradient_bends.intersection(names):
            line[name].num_multipole_kicks = GRADIENT_BEND_KICKS
            if self.accelerator.dipole_mult_fringe:
                line[name].edge_entry_model = line[name].edge_exit_model = "full"
        self._kill_fringes(line, names)
        line.configure_quadrupole_model(
            model=QUAD_MODEL, integrator=QUAD_INTEGRATOR, num_multipole_kicks=QUAD_KICKS
        )
        if self.accelerator.quadrupole_fringe:
            enable_quadrupole_fringe(line)
        line.config.XTRACK_MULTIPOLE_NO_SYNRAD = True
        line.build_tracker()
        return line

    def _kill_fringes(self, line: xt.Line, names: list[str]) -> None:
        """Switch off the bend faces that MAD-X marks ``kill_ent_fringe`` / ``kill_exi_fringe``."""
        for name in self.killed_fringes.keys() & set(names):
            element = line[name]
            if not isinstance(element, (xt.Bend, xt.RBend)):
                continue
            for face, side in (("ent", "entry"), ("exi", "exit")):
                if face not in self.killed_fringes[name]:
                    continue
                if getattr(element, f"edge_{side}_angle") != 0:
                    raise NotImplementedError(
                        f"xtrack backend: killed fringe on the angled {side} face of {name!r}"
                    )
                setattr(element, f"edge_{side}_active", False)

    # ------------------------------------------------------------------ knobs

    def _elements(self) -> list[Element]:
        """The elements of ``magnet_range`` that can carry a fit knob, with MAD-NG names and kinds."""
        start, stop = range_indices(self.names, self.magnet_range)
        wanted = {spec.nonzero_attr for spec in self.accelerator.get_knob_specs()} - {None}
        elements = []
        for name in self.names[start : stop + 1]:
            if name in AC_KICKERS:
                elements.append(Element(name, AC_KIND[name], frozenset()))
                continue
            kind = self.kinds.get(name.upper())
            if kind is None:
                continue
            nonzero = frozenset(
                a
                for a in wanted
                if abs(self._strength(self.line[name], a)) > OFF_STRENGTHS.get(a, 0.0)
            )
            elements.append(Element(name.upper(), kind, nonzero))
        return elements

    def _create_knobs(self) -> None:
        plan = plan_knobs(self.accelerator, self._elements())
        for member in plan.members:
            if member.kind in AC_KINDS:
                bind_ac_voltage(
                    self.env, self.line, self.accelerator, member.element, self.file_index
                )
                continue
            name = member.element.lower()
            if (member.kind, member.attribute) not in _SUPPORTED:
                raise NotImplementedError(
                    f"xtrack backend: no {member.kind} {member.attribute} knobs"
                )
            self._install_knob(name, member.kind, member.attribute, member.knob, member.weight)
        self.knob_names = list(plan.knob_names)

    @staticmethod
    def _strength(element, attribute: str) -> float:
        value = getattr(element, attribute, 0.0)
        if value == "from_h":
            return float(element.h)
        return float(value or 0.0)

    def _install_knob(
        self, name: str, kind: str, attribute: str, knob: str, weight: float = 1.0
    ) -> None:
        env, element, refs = self.env, self.line[name], self.line.element_refs[name]
        if knob not in env.vars:
            env.vars[knob] = weight * float(element.rot_s_rad) if attribute == "tilt" else 0.0
        if attribute == "tilt":
            refs.rot_s_rad = weight * env.vars[knob]
        elif attribute == "k1s" and kind == "sbend":
            refs.ksl[1] = _value_of(refs.ksl[1], element.ksl[1]) + weight * env.vars[knob]
        elif attribute == "k1s":
            refs.k1s = _value_of(refs.k1s, element.k1s) + weight * env.vars[knob] / float(
                element.length
            )
        elif kind == "quadrupole":
            refs.k1 = _value_of(refs.k1, element.k1) + weight * env.vars[knob] / float(
                element.length
            )
        elif kind in ("sbend", "rbend"):
            strength = _value_of(refs.k0, self._strength(element, "k0"))
            refs.k0 = strength + weight * env.vars[knob] / float(element.length)

    def set_ac_drive(
        self, freqs: tuple[float, float], turn_offset: int, *, reverse: bool = False
    ) -> None:
        """Drive tunes ``(h, v)``; see :func:`accelmo.backend.xtrack.ac_kickers.set_ac_drive`."""
        set_ac_drive(self.line, freqs, turn_offset, reverse=reverse)

    def set_knob_values(self, values: Mapping[str, float]) -> None:
        """Set knob variables of the environment by name."""
        for name, value in values.items():
            self.env.vars[name] = float(value)

    def knob_values(self) -> np.ndarray:
        """Current values of ``knob_names``, in that order."""
        return np.array([float(self.env.vars[name]._value) for name in self.knob_names])

    def apply_initial_model_values(self, values: Mapping[str, float]) -> None:
        """Knob values and fixed ``<ELEMENT>.dk1l`` / ``.dk0l`` strengths; ``pt`` is not a model value."""
        for name, value in values.items():
            if name == "pt":
                continue
            if name not in self.knob_names:
                self._install_fixed_strength(name)
            self.env.vars[name] = float(value)

    def _install_fixed_strength(self, name: str) -> None:
        """A strength variable on one magnet that is not a fitted knob."""
        element, _, suffix = name.rpartition(".")
        kind = self.kinds.get(element.upper())
        attribute = next(
            (a for (k, a), s in _SUPPORTED.items() if k == kind and s == suffix and a != "tilt"),
            None,
        )
        if attribute is None or element.lower() not in self.names:
            raise NotImplementedError(
                f"xtrack backend: fixed model value {name!r} is not supported"
            )
        self._install_knob(element.lower(), kind, attribute, name)

    # ------------------------------------------------------------------ state

    def _target(self, name: str):
        element, _, attribute = name.rpartition(".")
        if name.lower() in self.env.vars:
            return None, name.lower()
        if element and element.lower() in self.env.element_dict:
            return element.lower(), attribute
        raise ValueError(
            f"machine_state names {name!r}, which is neither a variable nor an element attribute"
        )

    def get_vars(self, names: Sequence[str]) -> dict[str, float]:
        """Current values of variables or ``<element>.<attribute>`` names."""
        values = {}
        for name in names:
            element, attribute = self._target(name)
            if element is None:
                values[name] = float(self.env.vars[attribute]._value)
            else:
                values[name] = (
                    self._kick(element)
                    if attribute == "kick"
                    else float(getattr(self.env[element], attribute))
                )
        return values

    def _kick(self, element: str) -> float:
        kind = self.kinds[element.upper()]
        return (
            -float(self.env[element].knl[0])
            if kind == "hkicker"
            else float(self.env[element].ksl[0])
        )

    def set_vars(self, state: Mapping[str, float]) -> None:
        """Set variables or ``<element>.<attribute>`` names (a machine state)."""
        for name, value in state.items():
            element, attribute = self._target(name)
            if element is None:
                self.env.vars[attribute] = float(value)
            elif attribute == "kick":
                kind = self.kinds[element.upper()]
                field = "knl" if kind == "hkicker" else "ksl"
                getattr(self.env.element_refs[element], field)[0] = (
                    -float(value) if kind == "hkicker" else float(value)
                )
            else:
                setattr(self.env.element_refs[element], attribute, float(value))

    # ------------------------------------------------------------------ BPMs

    def recount_bpms(self) -> None:
        """Observed BPMs (pattern, not bad) in line order: all, and inside ``bpm_range``."""
        regex = lua_to_regex(self.accelerator.bpm_pattern)
        names = self.line.element_names
        observed = [
            name.upper()
            for name in names
            if self.kinds.get(name.upper()) == "monitor"
            and regex.search(name.upper())
            and name.upper() not in self.bad_bpms
        ]
        self.all_bpms = observed
        start, stop = range_indices(names, self.bpm_range)
        in_range = {name.upper() for name in names[start : stop + 1]}
        self.bpms_in_range = [name for name in observed if name in in_range]
        self.nbpms = len(self.bpms_in_range)

    def cycle_to_start(self, marker: str) -> None:
        """Start the line at ``marker``; a thick element becomes drift, marker, drift (as MAD-NG)."""
        names = list(self.line.element_names)
        index = [name.upper() for name in names].index(marker.upper())
        name = names[index]
        length = float(getattr(self.line[name], "length", 0.0) or 0.0)
        if length > 0.0:
            half = f"{name}_half_drift"
            centre = f"{name}_centre_marker"
            if half not in self.env.element_dict:
                self.env.new(half, "Drift", length=length / 2)
                self.env.new(centre, "Marker")
            names[index : index + 1] = [half, centre, half]
            index += 1
        self.line = self._make_line(names[index:] + names[:index])

    def close(self) -> None:
        """Nothing to release: the line lives in this process."""
