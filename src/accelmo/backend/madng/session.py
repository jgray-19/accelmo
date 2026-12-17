"""The MAD-NG session of accelmo (:class:`MadInterface`), also the worker model of the engines.

Loads the sequence and beam, observes and thins the BPMs, applies the machine state and,
with ``create_knobs=True``, creates the fit knobs selected by the accelerator.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

import numpy as np
from pymadng_utils.mad.accelerator_mad_interface import (
    MAX_MULTIPOLE,
    MultipoleInfo,
)
from pymadng_utils.mad.knob_mad_interface import KnobMadInterface

from accelmo.machine.accelerators import LHC, Accelerator
from accelmo.machine.knob_names import absolute_name_from_dk_knob, is_magnet_strength_name
from accelmo.machine.knobs import Element, KnobPlan, plan_knobs
from accelmo.machine.machine_state import MachineState, resolve_machine_state

from .machine_state import set_vars
from .scripts import ELEMENT_TABLE, INSTALL_KNOBS, KNOBS, PYTHON_IN_MAD
from .sequence_edits import apply_b2_errors_to_sequence, ensure_cycleable_start_element

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path

    from accelmo.backend.protocol import TrackGeometry
    from accelmo.fitting.worker import WorkerConfig

BPM_PATTERN = "^BPM"
# Stops glibc brk grow/trim churn in MAD (5x faster Hessian tracks).
MAD_MALLOC_ENV = {"MALLOC_TOP_PAD_": "268435456", "MALLOC_TRIM_THRESHOLD_": "1073741824"}
LOGGER = logging.getLogger(__name__)


def _unique_names(names: Iterable[str]) -> list[str]:
    """Return names deduplicated in first-seen order."""
    return list(dict.fromkeys(names))


class MadInterface(KnobMadInterface):
    """MAD-NG session: sequence, beam, observed thin BPMs, machine state and (optionally) fit knobs.

    ``create_knobs=True`` creates the knobs selected by the accelerator's ``errors`` and
    ``misalignments`` (from the accelerator's ``knob_group_rules``)
    and then applies ``initial_model_values``.
    """

    accelerator: Accelerator

    def __init__(
        self,
        accelerator: Accelerator,
        *,
        magnet_range: str = "$start/$end",
        bpm_range: str | None = None,
        bad_bpms: list[str] | None = None,
        machine_state: MachineState | None = None,
        b2_errors: Path | None = None,
        create_knobs: bool = False,
        initial_model_values: dict[str, float] | None = None,
        py_name: str = "py",
        debug: bool = False,
        engine_logfile: Path | None = None,
        discard_mad_output: bool = False,
        tracking_anchor_mode: str | None = None,
        tracking_anchor_markers: list[str] | None = None,
        observe_anchor_markers: bool = True,
    ):
        if not isinstance(accelerator, Accelerator):
            raise TypeError(
                f"MadInterface needs an accelmo accelerator (accelmo.machine.accelerators), "
                f"got {type(accelerator).__module__}.{type(accelerator).__name__}"
            )
        stdout, redirect_stderr = self._resolve_mad_stdout(engine_logfile, discard_mad_output)
        for name, value in MAD_MALLOC_ENV.items():
            os.environ.setdefault(name, value)

        super().__init__(
            accelerator=accelerator,
            stdout=stdout,
            redirect_stderr=redirect_stderr,
            py_name=py_name,
            debug=debug,
        )
        if accelerator.quadrupole_fringe:
            self.enable_quadrupole_fringe()
        if accelerator.dipole_mult_fringe:
            self.mad.send(
                "loaded_sequence:foreach(\\e -> do e.fringe = MAD.gfunc.fset(e.fringe, MAD.element.flags.fringe.mult) end, "
                "{select=\\e -> e.kind == 'sbend' or e.kind == 'rbend'})"
            )
        if not accelerator.dipole_fshift:
            self.disable_dipole_fshift()

        self.accelerator = accelerator
        self.magnet_range = magnet_range
        self.bpm_range = bpm_range if bpm_range is not None else magnet_range
        self.knob_names: list[str] = []
        self.knob_name_set: set[str] = set()

        # Set MAD variables for ranges and patterns
        self.mad["magnet_range"] = self.magnet_range
        self.mad["bpm_range"] = self.bpm_range

        anchor_markers = self.prepare_tracking_anchors(
            mode=tracking_anchor_mode,
            marker_names=tracking_anchor_markers,
        )

        self.observe_bpms(bad_bpms=bad_bpms, unobserve_first=True)
        if observe_anchor_markers:
            for marker in anchor_markers:
                self.observe_element(marker)
        self.recount_bpms()
        self.make_all_monitors_thin(list(set(self.all_bpms) - set(anchor_markers)))

        self._apply_b2_errors(b2_errors, machine_state)

        if machine_state is not None:
            self._set_machine_state(machine_state)
        else:
            LOGGER.debug("Skipping machine state (not provided)")

        if create_knobs:
            if accelerator.has_any_optimisation():
                self._make_adj_knobs()
            else:
                LOGGER.warning("create_knobs=True but the accelerator selects no knobs")
        self.apply_initial_model_values(initial_model_values)

    @classmethod
    def for_worker(
        cls,
        config: WorkerConfig,
        init_knobs: Mapping[str, float],
        logfile: Path | None,
        geometry: TrackGeometry | None = None,
    ) -> MadInterface:
        """A worker's model: sequence, observed BPMs, knobs, cycled start.

        ``geometry`` is the tracked segment; without it the whole ring is observed, uncycled.
        """
        model = cls(
            accelerator=config.accelerator,
            magnet_range=config.magnet_range,
            bpm_range="$start/$end" if geometry is None else geometry.bpm_range,
            machine_state=config.machine_state,
            b2_errors=config.b2_errors,
            initial_model_values=dict(init_knobs),
            bad_bpms=config.bad_bpms,
            debug=config.debug,
            engine_logfile=logfile,
            py_name=PYTHON_IN_MAD,
            tracking_anchor_mode=None if geometry is None else geometry.anchor_mode,
            tracking_anchor_markers=None if geometry is None else list(geometry.anchor_sources),
            # Tracking workers read the anchor markers from the data; they never observe them.
            observe_anchor_markers=geometry is None,
            create_knobs=True,
        )
        if geometry is not None:
            model.cycle_to_start(geometry.cycle_target)
        model._settable = set(model.knob_names)
        missing = model._settable - set(init_knobs)
        if missing:
            raise ValueError(
                f"{len(missing)} MAD knobs have no initial value, e.g. {sorted(missing)[:5]}"
            )
        mad = model.mad
        mad["knob_names"] = model.knob_names
        # Without a tracking range (kicker mode) MAD tracks the full cycled ring and
        # observes every monitor, including the one wrapping past the start marker.
        full_ring = geometry is not None and geometry.tracking_range is None
        model.worker_nbpms = len(model.all_bpms) if full_ring else model.nbpms
        mad["nbpms"] = model.worker_nbpms
        mad["sdir"] = 1 if geometry is None else geometry.sdir
        mad.import_module("MAD", "damap", "matrix", "vector")
        mad.import_module("MAD.utility", "tblcat")
        mad.send(KNOBS.read_text())
        return model

    def set_worker_knobs(self, knobs: Mapping[str, float], *, plain: bool) -> None:
        """Set this process's knobs; ``plain`` assigns numbers instead of the TPSA constant part."""
        names = [name for name in knobs if name != "pt" and name in self._settable]
        if names:
            self.mad["set_names"] = names
            self.mad.send(f"set_knobs({'true' if plain else 'false'})")
            self.mad.send(np.array([[knobs[name]] for name in names], dtype=np.float64))

    def fitted_knobs_without_pt(self) -> list[str]:
        """``pt`` is applied per particle or pinned on the map, never a sequence knob."""
        names = [name for name in self.mad["knob_names"] if name != "pt"]
        self.mad["knob_names"] = names
        return names

    def create_base_damap(self, knob_order: int = 1) -> None:
        """Create the base DA map with the fitted knobs as parameters."""
        self.mad.send(
            f"da_x0_base = damap{{nv=6, np=#knob_names, "
            f"mo={knob_order}, po={knob_order}, to={knob_order}, pn=knob_names}}"
        )

    def silence(self) -> None:
        """Silence MAD-NG's console output."""
        self.mad.send("shush()")

    def observe_bpms(
        self,
        bpm_pattern: str | None = None,
        bad_bpms: list[str] | None = None,
        unobserve_first: bool = True,
    ) -> None:
        """Observe the BPMs matching ``bpm_pattern`` (default: the accelerator's)."""
        if bpm_pattern is None:
            bpm_pattern = self.accelerator.bpm_pattern
        super().observe_bpms(bpm_pattern, bad_bpms, unobserve_first)

    def get_bpm_list(self, bpm_range: str) -> tuple[list[str], list[str]]:
        """Observed BPM names in the whole sequence and in ``bpm_range``."""
        get_bpms_mad = f"""
        local all_bpms = {{}}
        local bpm_in_range = {{}}
        for _, elm in loaded_sequence:siter() do -- siter follows the cycle start (MAD-NG >= 1.2)
            if elm:is_observed() then
                table.insert(all_bpms, elm.name)
            end
        end
        for _, elm in loaded_sequence:iter("{bpm_range}") do
            if elm:is_observed() then
                table.insert(bpm_in_range, elm.name)
            end
        end
        {self.py_name}:send(all_bpms, true)
        {self.py_name}:send(bpm_in_range, true)
        """
        self.mad.send(get_bpms_mad)
        all_bpms = self.mad.receive()
        bpms_in_range = self.mad.receive()

        # Remove duplicate if the first and last BPM are the same physical element.
        if all_bpms[0] == all_bpms[-1] and len(all_bpms) > 1:
            all_bpms = all_bpms[:-1]
        bpms_in_range = [bpm for bpm in all_bpms if bpm in bpms_in_range]
        return all_bpms, bpms_in_range

    def prepare_tracking_anchors(
        self,
        *,
        mode: str | None,
        marker_names: list[str] | None,
    ) -> list[str]:
        """Prepare marker-anchored tracking modes through one monitor-anchor path.

        Returns the observed anchor markers the caller must keep through the BPM
        observation filter (the ACD before/after monitors; none for kicker mode).
        """
        anchor_markers = _unique_names(marker_names or [])
        if mode == "acd":
            acd_before, acd_after = self.insert_acd_markers()
            LOGGER.debug("Installed ACD markers: before=%s, after=%s", acd_before, acd_after)
            anchor_markers = _unique_names([*anchor_markers, acd_before, acd_after])
        elif mode == "kicker":
            if not anchor_markers:
                raise ValueError("Kicker tracking anchor mode requires a marker name")
            for source_name in anchor_markers:
                self.make_element_thin(
                    source_name,
                    marker_name=f"{source_name}_centre",
                    observe_after=False,
                )
            anchor_markers = []
        elif mode is not None:
            raise ValueError(f"Unsupported tracking anchor mode: {mode!r}")
        return anchor_markers

    def cycle_to_start(self, start_marker: str) -> None:
        """Cycle the loaded sequence so it begins at ``start_marker``.

        Cycling is never done implicitly during construction; callers (e.g. a
        worker that must track a range as one contiguous segment) request it
        explicitly. A non-BPM start element is first replaced with a same-name
        marker so MAD can cycle to it.
        """
        ensure_cycleable_start_element(self, start_marker, self.all_bpms)
        self.cycle_sequence(marker_name=start_marker)
        LOGGER.debug("Cycled sequence to start at: %s", start_marker)

    @staticmethod
    def _resolve_mad_stdout(
        engine_logfile: Path | None, discard_mad_output: bool
    ) -> tuple[Path | str | None, bool]:
        """Return (stdout, redirect_stderr) for the MAD process."""
        if engine_logfile is not None:
            if discard_mad_output:
                LOGGER.warning(
                    "MAD logfile specified, but discard_mad_output is True. MAD output will be logged."
                )
            LOGGER.debug("MAD logfile set to: %s", engine_logfile.absolute())
            return engine_logfile, True
        if discard_mad_output:
            return "/dev/null", True
        return None, False

    def _apply_b2_errors(self, b2_errors: Path | None, machine_state: MachineState | None) -> None:
        """Route a b2 dipole error table into this interface's loaded sequence."""
        if b2_errors is not None and not isinstance(self.accelerator, LHC):
            raise ValueError("b2_errors are only supported for LHC MAD interfaces.")
        apply_b2_errors_to_sequence(self.mad, self.py_name, b2_errors, machine_state)

    @property
    def nbpms(self) -> int:
        """Number of observed BPMs in ``bpm_range``."""
        return len(self.bpms_in_range)

    def recount_bpms(self) -> None:
        """Refresh ``all_bpms`` and ``bpms_in_range`` (after a cycle)."""
        self.all_bpms, self.bpms_in_range = self.get_bpm_list(self.bpm_range)

    def make_all_monitors_thin(self, monitors: list[str], observe_after: bool = True) -> None:
        """Replace monitor elements with thin observation markers."""
        self.make_elements_thin(monitors, observe_after=observe_after, require_kind="monitor")

    def _set_machine_state(self, machine_state: MachineState) -> None:
        """Put the model in *machine_state* (see :mod:`accelmo.machine.machine_state`)."""
        state = resolve_machine_state(machine_state)
        set_vars(self.mad, state)

    def apply_initial_model_values(self, values: dict[str, float] | None) -> None:
        """Apply a full initial machine-state map without changing the trainable set."""
        if not values:
            return

        unknown = [
            name
            for name in values
            if name != "pt" and not is_magnet_strength_name(name) and name not in self.knob_name_set
        ]
        if unknown:
            raise ValueError(
                "Unknown initial model value names: "
                + ", ".join(sorted(unknown)[:10])
                + ("..." if len(unknown) > 10 else "")
            )

        if "pt" in values:
            self.mad["loaded_sequence['pt']"] = float(values["pt"])

        knob_values = {
            name: float(value) for name, value in values.items() if name in self.knob_name_set
        }
        if knob_values:
            self.update_knob_values(knob_values)

        magnet_values = {
            name: float(value)
            for name, value in values.items()
            if name != "pt" and name not in self.knob_name_set and is_magnet_strength_name(name)
        }
        if magnet_values:
            self.set_magnet_strengths(magnet_values)

    def get_absolute_knob_values(self, knob_names: list[str]) -> dict[str, float]:
        """Return underlying absolute strengths for optimisation knob names.

        For ``*.dk0l/*.dk1l/*.dk2l`` (and skew equivalents) this returns the base
        element strength before any perturbation. For direct knobs it returns the
        current value from the sequence.
        """
        absolute_names = [absolute_name_from_dk_knob(knob) or knob for knob in knob_names]
        return self.get_base_magnet_strengths(absolute_names)

    def _script(self, path: Path) -> str:
        """A static script of ``mad_scripts``, which sends to Python as ``python``."""
        return f"local python = {self.py_name}\n{path.read_text()}"

    def _list_elements(self) -> list[Element]:
        """The elements of ``magnet_range`` that can carry a fit knob."""
        specs = self.accelerator.get_knob_specs()
        self.mad["table_kinds"] = sorted({spec.kind for spec in specs})
        self.mad["table_nonzero"] = sorted({s.nonzero_attr for s in specs if s.nonzero_attr})
        self.mad.send(self._script(ELEMENT_TABLE))
        names, kinds, nonzero = self.mad.recv(), self.mad.recv(), self.mad.recv()
        return [
            Element(name, kind, frozenset(flags.split(",")) - {""})
            for name, kind, flags in zip(names, kinds, nonzero, strict=True)
        ]

    def _install_knobs(self, plan: KnobPlan) -> None:
        mad = self.mad
        mad["knob_element"] = [m.element for m in plan.members]
        mad["knob_attr"] = [m.attribute for m in plan.members]
        mad["knob_name"] = [m.knob for m in plan.members]
        mad["knob_weight"] = [m.weight for m in plan.members]
        mad["knob_table"] = [m.multipole.dk_table if m.multipole else "" for m in plan.members]
        mad["knob_index"] = [m.multipole.index if m.multipole else 0 for m in plan.members]
        mad["knob_copy_from"] = [source for source, _ in plan.copies]
        mad["knob_copy_to"] = [copy for _, copy in plan.copies]
        mad["max_multipole"] = MAX_MULTIPOLE
        mad.send(self._script(INSTALL_KNOBS))
        if "pt" in plan.knob_names:
            mad.send("loaded_sequence['pt'] = loaded_sequence['pt'] or 0.0")

    def _make_adj_knobs(self) -> None:
        """Install the accelerator's fit knobs (:func:`accelmo.machine.knobs.plan_knobs`)."""
        accelerator = self.accelerator
        if accelerator.acd_drive_tunes is not None:
            self.install_ac_kickers((0.0, 0.0, 0.0, 0.0), accelerator.acd_drive_tunes[0])
        plan = plan_knobs(
            accelerator, self._list_elements() if accelerator.get_knob_specs() else []
        )
        self._install_knobs(plan)
        self.knob_names = list(plan.knob_names)
        self.knob_name_set = set(self.knob_names)
        self.mad["knob_names"] = self.knob_names

    def _set_multipole_perturbation(
        self,
        element_name: str,
        attr: str,
        info: MultipoleInfo,
        integrated_delta: float,
        target_strength: float,
    ) -> None:
        """Apply a perturbation through an existing optimisation knob when possible."""
        knob_name = f"{element_name}.{info.dk_suffix}"
        if self.accelerator.has_any_optimisation() and knob_name in self.knob_name_set:
            self.mad[f"loaded_sequence['{knob_name}']"] = integrated_delta
            return

        super()._set_multipole_perturbation(
            element_name,
            attr,
            info,
            integrated_delta,
            target_strength,
        )

    def knob_values(self) -> np.ndarray:
        """Retrieve the current values of all knobs from the MAD-NG session."""
        var_names = [f"loaded_sequence['{k}']" for k in self.knob_names]
        values = self.mad.recv_vars(*var_names)
        # recv_vars returns a scalar when only one variable is requested
        if len(self.knob_names) == 1:
            values = [values]
        return np.array(values, dtype=float)

    def update_knob_values(self, knob_values: dict[str, float]) -> None:
        """Update knob values in the MAD-NG session."""
        unknown = [n for n in knob_values if n not in self.knob_name_set]
        if unknown:
            raise ValueError(
                "Unknown knob names supplied to update_knob_values: "
                + ", ".join(unknown[:10])
                + ("..." if len(unknown) > 10 else "")
            )
        commands = [f"loaded_sequence['{n}'] = {v}" for n, v in knob_values.items()]
        if commands:
            self.mad.send("\n".join(commands))
