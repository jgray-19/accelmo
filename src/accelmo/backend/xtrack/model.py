"""The xsuite line of one accelerator: knobs as line variables, observed BPMs, machine state.

Element names are upper case on the accelmo side (as in MAD-NG) and lower case in xsuite.
Knobs keep the MAD-NG names (``<ELEMENT>.dk1l``, ``.dk0l``, ``.kick``) and the integrated
convention: ``dk1l`` adds ``dk1l / L`` to the quadrupole ``k1``.
"""

from __future__ import annotations

import fcntl
import logging
import re
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import xtrack as xt
from pymadng_utils.mad.ac_kickers import AC_KICKERS, KICKER_SPECS
from pymadng_utils.physics import particle_mass

from accelmo.backend.madng.interface import read_b2_error_table
from accelmo.machine.machine_state import MachineState, resolve_machine_state
from accelmo.machine.patterns import lua_to_regex

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from accelmo.machine.accelerators import Accelerator

LOGGER = logging.getLogger(__name__)

# Worker output (progress bars, xtrack's own deprecated names) would print over the dashboard.
xt.settings.progress_indicator = "suppress"
warnings.filterwarnings(
    "ignore",
    message=r"(SRotation|XRotation|YRotation|XYShift) is deprecated",
    category=FutureWarning,
)

QUAD_MODEL = "mat-kick-mat-exact"
QUAD_INTEGRATOR = "yoshida-6"
QUAD_KICKS = 1  # yoshida-6 rounds up to a full 7-kick slice
BEND_CORE = "bend-kick-bend"
BEND_INTEGRATOR = "yoshida-6"
THICK_TYPES = ("Sextupole", "Octupole", "Multipole")
THICK_MODEL = "drift-kick-drift-exact"
THICK_KICKS = 32  # equals the MAD-NG nslice
#: Thick magnets that are exact drifts when every strength is zero, and their strength attributes.
_ZERO_FIELD_STRENGTHS = {
    "Quadrupole": ("k1", "k1s"),
    "Sextupole": ("k2", "k2s"),
    "Octupole": ("k3", "k3s"),
}
_ZERO_FIELD_ATTRIBUTES = (
    "knl",
    "ksl",
    "knl_rel",
    "ksl_rel",
    "shift_x",
    "shift_y",
    "shift_s",
    "rot_s_rad",
)

#: MAD-X base element kinds the knob families select.
_KINDS = {
    "quadrupole",
    "sbend",
    "rbend",
    "hkicker",
    "vkicker",
    "kicker",
    "multipole",
    "sextupole",
    "monitor",
    "marker",
}
#: PSB cell grouping: the two QFO of a cell share one knob.
_QFO_CELL = re.compile(r"^(BR\.QFO)(\d+)\d$")
_CELL_TILT = re.compile(r"^BR\.(?:QFO(\d+)\d|QDE(\d+))$")
#: AC-dipole ramp (turns) that keeps the kick constant.
_FLAT_RAMP = [0, 0, 2**31, 2**31]
#: MAD-NG counts the first tracked turn as turn 1 in the AC-kicker phase; xtrack counts from 0.
AC_FIRST_TURN = 1
#: Fixed (non-fitted) per-magnet strength suffixes: attribute and the kinds that carry it.
_FIXED_STRENGTHS = {"dk1l": "k1", "dk0l": "k0"}
_FIXED_KINDS = {"k1": ("quadrupole",), "k0": ("sbend", "rbend")}
_AC_KINDS = ("hackicker", "vackicker")
_AC_KIND = {name: _AC_KINDS[plane] for name, plane, _ in KICKER_SPECS}
_DECLARATION = re.compile(r"^\s*([A-Za-z_][\w.$]*)\s*:\s*([A-Za-z_][\w.$]*)", re.MULTILINE)
#: (kind, attribute) -> knob suffix; the only knob types this backend builds. xsuite thin
#: ``Multipole`` correctors have no TPSA fields, so corrector kicks are machine state only.
_SUPPORTED = {
    ("quadrupole", "k1"): "dk1l",
    ("quadrupole", "tilt"): "tilt",
    ("sbend", "k0"): "dk0l",
    ("rbend", "k0"): "dk0l",
}


def madx_element_kinds(sequence_file: Path) -> dict[str, str]:
    """Base MAD-X kind of every element declared in a sequence file (upper-case names)."""
    parents = {
        name.upper(): parent.lower()
        for name, parent in _DECLARATION.findall(sequence_file.read_text())
    }
    kinds = {}
    for name, first in parents.items():
        parent, seen = first, {name}
        while parent not in _KINDS and parent.upper() in parents and parent.upper() not in seen:
            seen.add(parent.upper())
            parent = parents[parent.upper()]
        kinds[name] = parent
    return kinds


def _range_indices(names: Sequence[str], span: str) -> tuple[int, int]:
    """``first/last`` (``$start``/``$end`` allowed) as inclusive indices into ``names``."""
    first, last = span.split("/")
    upper = [name.upper() for name in names]
    start = 0 if first == "$start" else upper.index(first.upper())
    stop = len(names) - 1 if last == "$end" else upper.index(last.upper())
    return start, stop


def _load_environment(sequence_file: Path) -> xt.Environment:
    """The sequence as an xsuite environment, through a JSON cache shared by the workers."""
    cache = sequence_file.with_suffix(".json")
    with sequence_file.with_suffix(".json.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not cache.exists() or sequence_file.stat().st_mtime > cache.stat().st_mtime:
            xt.load(file=sequence_file, format="madx", _rbend_correct_k0=True).to_json(cache)
        return xt.Environment.from_json(cache)


def _check_pure_dipoles(env: xt.Environment, names: Sequence[str]) -> None:
    """``bend-kick-bend`` reproduces MAD-NG only for bends without higher multipoles."""
    for name in names:
        element = env.element_dict[name]
        if isinstance(element, xt.Bend) and (
            not np.isclose(element.k1, 0.0, atol=1e-10)
            or not np.isclose(element.k2, 0.0, atol=1e-10)
            or np.any(element.knl[1:])
            or np.any(element.ksl)
        ):
            raise ValueError(f"Bend {name!r} has non-zero multipole components")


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
        self.env = _load_environment(sequence_file)
        full = self.env[accelerator.seq_name.lower()]
        self.particle_ref = xt.Particles(
            mass0=particle_mass(accelerator.particle) * 1e9, energy0=accelerator.energy * 1e9
        )
        table = full.get_table()
        _check_pure_dipoles(self.env, full.element_names)
        # MAD-NG tracks with a 100 m aperture; the TPSA kernels have no aperture elements.
        self.names = [
            name
            for name, kind in zip(full.element_names, table.element_type)
            if not str(kind).startswith("Limit")
        ]
        self._replace_idle_cavities()
        if accelerator.has_ac_kickers:
            self._insert_ac_kickers()
        self.line = self._make_line(self.names)
        if b2_errors is not None:
            self._apply_b2_errors(b2_errors)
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

    def _apply_b2_errors(self, b2_errors: Path) -> None:
        """Add each tabulated K1L to ``knl[1]`` of its element (MAD-NG ``dknl[2]``)."""
        by_upper = {name.upper(): name for name in self.names}
        table = read_b2_error_table(b2_errors)
        missing = [name for name in table if name.upper() not in by_upper]
        if missing:
            raise ValueError(f"B2 error table contains elements not in the sequence: {missing[:8]}")
        for name, k1l in table.items():
            if k1l != 0:
                self.line[by_upper[name.upper()]].knl[1] += k1l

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
        line.configure_quadrupole_model(
            model=QUAD_MODEL, integrator=QUAD_INTEGRATOR, num_multipole_kicks=QUAD_KICKS
        )
        line.configure_bend_model(
            core=BEND_CORE,
            edge="full",
            integrator=BEND_INTEGRATOR,
            num_multipole_kicks=QUAD_KICKS,
        )
        line.config.XTRACK_MULTIPOLE_NO_SYNRAD = True
        line.build_tracker()
        return line

    # ------------------------------------------------------------------ knobs

    def _create_knobs(self) -> None:
        accelerator = self.accelerator
        if getattr(accelerator, "normalise_bends", False) and accelerator.optimises("bend", "k0"):
            raise NotImplementedError("xtrack backend: normalised bend knobs are not supported")
        start, stop = _range_indices(self.names, self.magnet_range)
        selected = self.names[start : stop + 1]
        installed: set[tuple[str, str]] = set()
        for spec in accelerator.get_knob_specs():
            if spec.kind in _AC_KINDS:
                self._create_ac_knobs(spec)
                continue
            suffix = _SUPPORTED.get((spec.kind, spec.attribute))
            if suffix is None:
                raise NotImplementedError(f"xtrack backend: no {spec.kind} {spec.attribute} knobs")
            regex = lua_to_regex(spec.pattern)
            for name in selected:
                upper = name.upper()
                if self.kinds.get(upper) != spec.kind or not regex.search(upper):
                    continue
                element = self.line[name]
                if (
                    spec.nonzero_attr is not None
                    and self._strength(element, spec.nonzero_attr) == 0
                ):
                    continue
                if (name, suffix) in installed:
                    continue
                installed.add((name, suffix))
                knob = self._knob_name(upper, spec.kind, suffix)
                sign = -1.0 if self._is_differential_cell(upper, suffix) and "QDE" in upper else 1.0
                self._install_knob(name, spec.kind, spec.attribute, knob, sign)
                if knob not in self.knob_names:
                    self.knob_names.append(knob)
        LOGGER.debug("xtrack backend: created %d knobs", len(self.knob_names))

    def _knob_name(self, upper: str, kind: str, suffix: str) -> str:
        """``<ELEMENT>.<suffix>``, the cell name for grouped PSB quadrupoles."""
        if self._is_differential_cell(upper, suffix):
            cell = _CELL_TILT.fullmatch(upper)
            return f"BR.QCELL{cell.group(1) or cell.group(2)}.{suffix}"
        if kind == "quadrupole" and getattr(self.accelerator, "group_quadrupoles_by_cell", False):
            upper = _QFO_CELL.sub(r"\1CELL\2", upper)
        return f"{upper}.{suffix}"

    def _is_differential_cell(self, upper: str, suffix: str) -> bool:
        """``BR.QCELL<c>.tilt`` / ``.dy`` move QFO<c>1 and QFO<c>2 by +v and QDE<c> by -v."""
        flag = {"tilt": "differential_cell_tilt", "dy": "differential_cell_dy"}.get(suffix)
        return (
            flag is not None
            and getattr(self.accelerator, flag, False)
            and _CELL_TILT.fullmatch(upper) is not None
        )

    def _create_ac_knobs(self, spec) -> None:
        """Volt knobs of the AC kickers (one set per file with several files); each kicker follows its file's."""
        regex = lua_to_regex(spec.pattern)
        files = self.accelerator.acd_files
        for kicker in AC_KICKERS:
            if _AC_KIND[kicker] != spec.kind or not regex.search(kicker):
                continue
            knobs = (
                [f"{kicker}.volt"] if files == 1 else [f"{kicker}.volt_f{i}" for i in range(files)]
            )
            for knob in knobs:
                self.env.vars[knob] = 0.0
                if knob not in self.knob_names:
                    self.knob_names.append(knob)
            self.line.element_refs[kicker].volt = self.env.vars[
                knobs[0 if files == 1 else self.file_index]
            ]

    @staticmethod
    def _strength(element, attribute: str) -> float:
        value = getattr(element, attribute, 0.0)
        if value == "from_h":
            return float(element.h)
        return float(value or 0.0)

    def _install_knob(
        self, name: str, kind: str, attribute: str, knob: str, sign: float = 1.0
    ) -> None:
        env, element, refs = self.env, self.line[name], self.line.element_refs[name]
        if knob not in env.vars:
            env.vars[knob] = 0.0
        if attribute == "tilt":
            refs.rot_s_rad = sign * env.vars[knob]
        elif kind == "quadrupole":
            refs.k1 = float(element.k1) + env.vars[knob] / float(element.length)
        elif kind in ("sbend", "rbend"):
            refs.k0 = self._strength(element, "k0") + env.vars[knob] / float(element.length)

    def _insert_ac_kickers(self) -> None:
        """Before-marker, AC kickers and after-marker at the thin AC-dipole element (as MAD-NG)."""
        accelerator = self.accelerator
        acd = accelerator.ac_dipole_name.lower()
        if acd not in self.names:
            raise ValueError(f"AC-dipole element {acd!r} is not in the sequence")
        before = accelerator.acd_marker_name("before").lower()
        after = accelerator.acd_marker_name("after").lower()
        for marker in (before, after):
            self.env.new(marker, "Marker")
        for kicker, plane, _ in KICKER_SPECS:
            self.env.elements[kicker] = xt.ACDipole(
                plane="h" if plane == 0 else "v", volt=0.0, freq=0.0, lag=0.0, ramp=_FLAT_RAMP
            )
        index = self.names.index(acd)
        length = float(getattr(self.env.element_dict[acd], "length", 0.0))
        if length == 0.0:
            core = [acd]
            first = last = []
        else:  # MAD-NG thins a thick AC dipole to its centre
            first, last = (f"{acd}_{side}" for side in ("entry", "exit"))
            for half in (first, last):
                self.env.new(half, "Drift", length=length / 2, model="exact")
            core = [f"{acd}_thin"]
            self.env.new(core[0], "Marker")
            first, last = [first], [last]
        self.names[index : index + 1] = [*first, before, *core, *AC_KICKERS, after, *last]

    def set_ac_drive(
        self, freqs: tuple[float, float], turn_offset: int, *, reverse: bool = False
    ) -> None:
        """Drive tunes ``(h, v)``; xtrack turn ``t`` acts as MAD-NG turn ``t + AC_FIRST_TURN + turn_offset``.

        The xtrack ``lag`` is in turns, as MAD-NG's. ``reverse`` flips the kick (half a period
        of lag): a forced backtrack applies the ``ACDipole`` kick unchanged.
        """
        for kicker, plane, lag in KICKER_SPECS:
            element = self.line.element_dict[kicker]
            element.freq = float(freqs[plane])
            element.lag = lag + (AC_FIRST_TURN + turn_offset) * float(freqs[plane]) + 0.5 * reverse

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
        attribute = _FIXED_STRENGTHS.get(suffix)
        kind = self.kinds.get(element.upper())
        if (
            attribute is None
            or kind not in _FIXED_KINDS[attribute]
            or element.lower() not in self.names
        ):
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
        start, stop = _range_indices(names, self.bpm_range)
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

    def remove_zero_field_magnets(self) -> int:
        """Replace thick zero-field magnets by exact drifts and merge neighbouring drifts; returns how many removed.

        As the MAD-NG ``build_zero_field_removal_script``: call it once machine state and knobs are
        installed: a magnet whose strength comes from a variable later changed (not a knob) would
        stay a drift. A magnet carrying a knob, or misaligned, is kept.
        """
        line = self.line
        knobbed = {knob.rpartition(".")[0] for knob in self.knob_names}
        off: set[str] = set()
        for name in dict.fromkeys(line.element_names):
            element = line.element_dict[name]
            strengths = _ZERO_FIELD_STRENGTHS.get(type(element).__name__)
            if strengths is None or not float(element.length) > 0.0:
                continue
            attributes = (*strengths, *_ZERO_FIELD_ATTRIBUTES)
            if any(np.any(np.asarray(getattr(element, a)) != 0.0) for a in attributes):
                continue
            if name.upper() in knobbed:
                continue
            off.add(name)
        for name in off:
            self.env.new(f"{name}_off", "Drift", length=float(line[name].length), model="exact")
        names = [f"{name}_off" if name in off else name for name in line.element_names]
        self.line = self._make_line(names)
        self.line.discard_tracker()
        self.line.merge_consecutive_drifts(keep=[bpm.lower() for bpm in self.all_bpms])
        self.line.build_tracker()
        self.names = list(self.line.element_names)
        return len(off)

    def close(self) -> None:
        """Nothing to release: the line lives in this process."""
