"""PSB-specific accelerator implementation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pymadng_utils.accelerators.psb import PSB as BasePSB  # noqa: N811

from accelmo.machine.accelerators.base import (
    MISALIGNMENT_ATTRS,
    Accelerator,
    KnobGroupRule,
    MagnetFamily,
)
from accelmo.machine.accelerators.magnet_grouping import (
    collapse_psb_grouped_quadrupole_knobs,
    expand_psb_grouped_quadrupole_knobs,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path


PSB_FLAT_BOTTOM_KINETIC_ENERGY_GEV = 0.160
#: Quadrupole attributes shared by the two QFO of a cell under ``group_quadrupoles_by_cell``.
CELL_GROUPED_QUAD_ATTRS = frozenset({"k1", "k0s", "k1s", "dx", "dy", "dz", "tilt"})


class PSB(BasePSB, Accelerator):
    """Proton Synchrotron Booster accelerator configuration."""

    PATTERN_SBENDS = r"^BR%.BHZ%d+$"
    PATTERN_RBENDS = r"^BR%.BSW%d+L%d+%.%d+$"
    PATTERN_QUADRUPOLE = "^BR%.Q[FD][OE]%d+$"
    PATTERN_SEXTUPOLE = r"^BR%d+%.XNO%d+L1$"
    PATTERN_SKEW_SEXTUPOLE = r"^BR%d+%.XSK[26]L4$"
    PATTERN_CORRECTOR_H = r"^B[RE]%d+%.DHZ%d+L%d+$"
    PATTERN_CORRECTOR_V = r"^B[RE]%d+%.DVT%d+L%d+$"
    BEND_PERTURBATION_PATTERN = r"(?i)^BR\.(?:BHZ\d+|BSW\d+L\d+\.\d+)$"
    QUAD_PERTURBATION_PATTERN = r"(?i)^BR\.Q(?:FO\d+|DE\d+)$"
    BPM_PATTERN_TEMPLATE = "^BR{ring}%.BPM%d+L{ring}$"

    FAMILIES = {
        "quad": MagnetFamily(
            {"quadrupole": PATTERN_QUADRUPOLE},
            errors=frozenset({"k1", "k0s", "k1s"}),
            misalignments=MISALIGNMENT_ATTRS,
            nonzero_attr="k1",
        ),
        "bend": MagnetFamily(
            {"sbend": PATTERN_SBENDS, "rbend": PATTERN_RBENDS},
            errors=frozenset({"k0"}),
            misalignments=MISALIGNMENT_ATTRS,
            nonzero_attr="k0",
        ),
        "sextupole": MagnetFamily(
            {"multipole": PATTERN_SEXTUPOLE}, errors=frozenset({"knl[3]"}), nonzero_attr="knl[3]"
        ),
        "skew_sextupole": MagnetFamily(
            {"multipole": PATTERN_SKEW_SEXTUPOLE},
            errors=frozenset({"ksl[3]"}),
            nonzero_attr="ksl[3]",
        ),
        "corrector": MagnetFamily(
            {"hkicker": PATTERN_CORRECTOR_H, "vkicker": PATTERN_CORRECTOR_V},
            errors=frozenset({"kick"}),
        ),
        # Flattop AC kickers installed at the AC dipole (``acd_drive_tunes``).
        "acd": MagnetFamily(
            {"hackicker": "^hackicker_[ab]$", "vackicker": "^vackicker_[ab]$"},
            errors=frozenset({"volt"}),
        ),
    }

    def __init__(
        self,
        ring: int,
        sequence_file: Path | str,
        kinetic_energy: float = PSB_FLAT_BOTTOM_KINETIC_ENERGY_GEV,
        particle: str = "proton",
        bpm_pattern: str | None = None,
        errors: Mapping[str, Iterable[str]] | None = None,
        misalignments: Mapping[str, Iterable[str]] | None = None,
        optimise_energy: bool = False,
        group_quadrupoles_by_cell: bool = False,
        differential_cell_tilt: bool = False,
        differential_cell_dy: bool = False,
        group_bends_by_cell: bool = False,
        custom_knobs_to_optimise: list[str] | None = None,
        backend: str = "madng",
        acd_drive_tunes: tuple[tuple[float, float], ...] | None = None,
        quadrupole_fringe: bool = True,
        dipole_fshift: bool = True,
    ):
        """Initialise PSB accelerator for a specific ring.

        ``errors`` / ``misalignments`` are keyed by ``FAMILIES``: ``quad``,
        ``bend``, ``sextupole``, ``skew_sextupole``, ``corrector``, ``acd``.
        ``acd_drive_tunes`` installs flattop AC kickers at the AC dipole: one (qx, qy) drive
        tune pair per measurement file. Each plane is kicked by a sin(phi) + b cos(phi)
        (``AC_KICKERS``, knobs ``hackicker_a.volt`` etc., start at 0; set them through
        initial knobs). With more than one file each file gets its own (a, b) knobs
        (``hackicker_a.volt_f<i>``).
        ``differential_cell_tilt`` (needs ``group_quadrupoles_by_cell``) fits one roll per cell,
        ``BR.QCELL<c>.tilt``: QFO<c>1/2 roll by +v and QDE<c> by -v. The common QFO/QDE roll
        drives ~60x less f1001 than the differential one and is left out.
        ``differential_cell_dy`` does the same for vertical offsets, ``BR.QCELL<c>.dy``.
        ``group_bends_by_cell`` fits one bend kick (``BR.BHZCELL<c>.dk0l``) per cell, shared by both bends of the cell.
        """
        if ring not in (1, 2, 3, 4):
            raise ValueError(f"PSB ring must be 1, 2, 3, or 4, got {ring}")

        super().__init__(
            ring=ring,
            sequence_file=sequence_file,
            kinetic_energy=kinetic_energy,
            bpm_pattern=bpm_pattern or self.BPM_PATTERN_TEMPLATE.format(ring=ring),
            particle=particle,
        )
        self.configure_fit(
            errors=errors,
            misalignments=misalignments,
            optimise_energy=optimise_energy,
            custom_knobs_to_optimise=custom_knobs_to_optimise,
            backend=backend,
            acd_drive_tunes=acd_drive_tunes,
            quadrupole_fringe=quadrupole_fringe,
            dipole_fshift=dipole_fshift,
        )
        self.group_quadrupoles_by_cell = bool(group_quadrupoles_by_cell)
        self.differential_cell_tilt = bool(differential_cell_tilt)
        if self.differential_cell_tilt and not self.group_quadrupoles_by_cell:
            raise ValueError("differential_cell_tilt needs group_quadrupoles_by_cell")
        self.group_bends_by_cell = bool(group_bends_by_cell)
        self.differential_cell_dy = bool(differential_cell_dy)
        if self.differential_cell_dy and not self.group_quadrupoles_by_cell:
            raise ValueError("differential_cell_dy needs group_quadrupoles_by_cell")

    def copy_with(self, **overrides) -> PSB:
        """Return a new PSB instance with selected parameters overridden."""
        kwargs: dict[str, Any] = {
            "ring": self.ring,
            "sequence_file": self.sequence_file,
            "kinetic_energy": self.kinetic_energy,
            "particle": self.particle,
            "bpm_pattern": self.bpm_pattern,
            "group_quadrupoles_by_cell": self.group_quadrupoles_by_cell,
            "differential_cell_tilt": self.differential_cell_tilt,
            "differential_cell_dy": self.differential_cell_dy,
            "group_bends_by_cell": self.group_bends_by_cell,
            "acd_drive_tunes": self.acd_drive_tunes,
            "quadrupole_fringe": self.quadrupole_fringe,
            "dipole_fshift": self.dipole_fshift,
            **self.selection_kwargs(),
        }
        return PSB(**{**kwargs, **overrides})

    def knob_group_rules(self) -> tuple[KnobGroupRule, ...]:
        """Cell grouping: QFO<c>1/2 share a knob; differential knobs move QDE<c> by -v."""
        rules = []
        if self.group_bends_by_cell:
            rules.append(
                KnobGroupRule("sbend", frozenset({"k0"}), r"^(BR%.BHZ)(%d+)%d$", "%1CELL%2")
            )
        if self.group_quadrupoles_by_cell:
            differential = frozenset(
                attr
                for attr, on in (
                    ("tilt", self.differential_cell_tilt),
                    ("dy", self.differential_cell_dy),
                )
                if on
            )
            rules += [
                KnobGroupRule("quadrupole", differential, r"^BR%.QFO(%d+)%d$", "BR.QCELL%1"),
                KnobGroupRule("quadrupole", differential, r"^BR%.QDE(%d+)$", "BR.QCELL%1", -1.0),
                KnobGroupRule(
                    "quadrupole",
                    CELL_GROUPED_QUAD_ATTRS - differential,
                    r"^(BR%.QFO)(%d+)(%d)$",
                    "%1CELL%2",
                ),
            ]
        return tuple(rule for rule in rules if rule.attributes)

    def format_result_knobs(self, knobs: dict[str, float]) -> dict[str, float]:
        """Return physical PSB knob values, expanding cell-grouped QFO knobs."""
        formatted = super().format_result_knobs(knobs)
        if not (self.group_quadrupoles_by_cell or self.group_bends_by_cell):
            return formatted
        return expand_psb_grouped_quadrupole_knobs(
            formatted,
            differential_tilt=self.differential_cell_tilt,
            differential_dy=self.differential_cell_dy,
            group_bends=self.group_bends_by_cell,
        )

    def normalise_initial_knobs(self, knobs: dict[str, float]) -> dict[str, float]:
        """Collapse physical PSB QFO pairs when native grouping is enabled."""
        if not (self.group_quadrupoles_by_cell or self.group_bends_by_cell):
            return super().normalise_initial_knobs(knobs)
        return collapse_psb_grouped_quadrupole_knobs(
            knobs,
            differential_tilt=self.differential_cell_tilt,
            differential_dy=self.differential_cell_dy,
            group_bends=self.group_bends_by_cell,
        )

    @property
    def seq_name(self) -> str:
        """Return the sequence name for the selected PSB ring."""
        return f"psb{self.ring}"

    def get_perturbation_families(self) -> dict[str, dict[str, str | float | dict]]:
        """Return perturbation metadata for PSB ring bends and QFO/QDE quadrupoles."""
        return {
            "d": {
                "default_rel_std": 8e-4,
                "pattern": self.BEND_PERTURBATION_PATTERN,
            },
            "q": {
                "default_rel_std": 2e-3,
                "pattern": self.QUAD_PERTURBATION_PATTERN,
            },
        }

    @staticmethod
    def infer_monitor_plane(bpm_name: str) -> str:
        """Infer measurement plane from PSB monitor names, including ACD markers."""
        name = bpm_name.upper()
        if any(token in name for token in (".BPM", ".BWS", ".BPP", ".BPT")):
            return "HV"
        if name.endswith(("_AFTER", "_BEFORE")):
            return "HV"
        raise ValueError(f"Unsupported PSB monitor name for plane inference: {bpm_name}")
