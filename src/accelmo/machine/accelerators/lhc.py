"""LHC-specific accelerator implementation."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from pymadng_utils.accelerators.lhc import LHC as BaseLHC  # noqa: N811

from accelmo.machine.accelerators.base import Accelerator, KnobGroupRule, MagnetFamily
from accelmo.machine.knobs import Element

LOGGER = logging.getLogger(__name__)

#: Arcs whose four MQS share one circuit (``kqs.a<arc>b<beam>``); the others have one per side.
WHOLE_ARC_MQS = {1: ("23", "45", "67", "81"), 2: ("12", "34", "56", "78")}
MQS_CELLS = (23, 27)
#: Cells of the arc trim quadrupoles (MQT) wired in series.
MQT_CELLS = range(14, 22)
#: Cells with no MQT in the sequence.
MQT_ABSENT = {1: ("14L1", "16L1", "18L1", "20L1"), 2: ()}
#: Arc dipoles of a half-cell, by cell.
ARC_BENDS = dict.fromkeys(range(8, 12), "AB") | dict.fromkeys(range(12, 35), "ABC")

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path


class LHC(BaseLHC, Accelerator):
    """Large Hadron Collider accelerator configuration.

    This class encapsulates LHC-specific parameters like beam numbers,
    default BPMs, and sequence file locations.
    """

    # LHC magnet patterns as class constants
    PATTERN_MAIN_BEND = "MB%."
    PATTERN_RBEND = "MB[RXWAL]%w*%."
    PATTERN_MAIN_QUAD = "MQ%."
    PATTERN_CORRECTOR = "MCB"
    PATTERN_QUAD_NON_TUNE = "MQ[^.TS]"  # Explicitly not MQS, MQT or MQ., but still quadrupoles
    # With the MQ. main quads (``quad`` family) this covers every "MQ[^ST]" quadrupole.
    PATTERN_QUAD_DISPLACEMENT_Y_OTHER = (
        "MQ[^.ST]"  # Non-main quads with potential vertical misalignments
    )
    PATTERN_QUAD_DISPLACEMENT_X = (
        "MQ[^.TSYM]"  # Triplet quadrupoles, warm quads with potential horizontal misalignments
    )
    PATTERN_SEXTUPOLE = "MSS?%."
    PATTERN_SKEW_QUAD = "MQSX?%."
    # Long trim quadrupoles (Q6 of IR3/7, Q7-Q11), own aperture and circuit per beam
    PATTERN_MQTL = "^MQTL[HI]%."
    PATTERN_MQT = "^MQT%."
    QUAD_ERROR_TABLE = {
        "MQ.": 18e-4,
        "MQM": 12e-4,
        "MQY": 8e-4,
        "MQX": 10e-4,
        "MQW": 15e-4,
        # "MQT": 75e-4,
    }
    BPM_PATTERN = "^BPM.*$"

    FAMILIES = {
        "bend": MagnetFamily(
            {"sbend": PATTERN_MAIN_BEND, "rbend": PATTERN_RBEND},
            errors=frozenset({"k0"}),
            nonzero_attr="k0",
        ),
        "quad": MagnetFamily(
            {"quadrupole": PATTERN_MAIN_QUAD},
            errors=frozenset({"k1"}),
            misalignments=frozenset({"dy", "tilt"}),
            nonzero_attr="k1",
        ),
        "other_quad": MagnetFamily(
            {"quadrupole": PATTERN_QUAD_NON_TUNE},
            errors=frozenset({"k1"}),
            misalignments=frozenset({"dx", "dy", "tilt"}),
            nonzero_attr="k1",
            attr_patterns={
                "dx": PATTERN_QUAD_DISPLACEMENT_X,
                "dy": PATTERN_QUAD_DISPLACEMENT_Y_OTHER,
            },
        ),
        "mqtl": MagnetFamily(
            {"quadrupole": PATTERN_MQTL}, errors=frozenset({"k1"}), nonzero_attr="k1"
        ),
        # MQT: one knob per arc circuit, "KQTF.A<arc>B<beam>.dk1l", per magnet; Q12/Q13 are their own.
        "mqt": MagnetFamily(
            {"quadrupole": PATTERN_MQT}, errors=frozenset({"k1"}), nonzero_attr="k1"
        ),
        # MQS (one knob per circuit, "KQS.<circuit>.dk1sl", per magnet) and MQSX.
        "skew_quad": MagnetFamily({"quadrupole": PATTERN_SKEW_QUAD}, errors=frozenset({"k1s"})),
        # Mean skew gradient of the arc dipoles, one knob per arc: "MB.A<arc>.B<beam>.dk1sl", per dipole.
        "bend_skew": MagnetFamily({"sbend": PATTERN_MAIN_BEND}, errors=frozenset({"k1s"})),
        "sextupole": MagnetFamily(
            {"sextupole": PATTERN_SEXTUPOLE}, errors=frozenset({"k2"}), nonzero_attr="k2"
        ),
        "corrector": MagnetFamily(
            {"hkicker": PATTERN_CORRECTOR, "vkicker": PATTERN_CORRECTOR},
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
        beam: int,
        sequence_file: Path | str,
        energy: float = 6800.0,
        particle: str = "proton",
        bpm_pattern: str = BPM_PATTERN,
        errors: Mapping[str, Iterable[str]] | None = None,
        misalignments: Mapping[str, Iterable[str]] | None = None,
        optimise_energy: bool = False,
        normalise_bends: bool | None = None,
        custom_knobs_to_optimise: list[str] | None = None,
        backend: str = "madng",
        seq_dir: int | None = None,
        acd_drive_tunes: tuple[tuple[float, float], ...] | None = None,
        dipole_fshift: bool = True,
    ):
        """Initialise LHC accelerator for a specific beam.

        Args:
            beam: Beam number (1 or 2)
            sequence_file: Path to sequence file
            energy: Total beam energy in GeV
            bpm_pattern: Pattern for identifying BPMs in the sequence
            errors: Field errors to fit, keyed by ``FAMILIES`` (``bend``, ``quad``
                (MQ. main quads), ``other_quad``, ``skew_quad``, ``bend_skew``, ``sextupole``,
                ``corrector``)
            misalignments: Alignment errors to fit (``quad``: dy/tilt, ``other_quad``: dx/dy/tilt)
            optimise_energy: Whether to optimise beam energy
            normalise_bends: Whether to normalise bend strengths (default: when fitting bend k0)
            acd_drive_tunes: One (qx, qy) AC-dipole drive tune pair per file (see ``Accelerator``)
            seq_dir: Sequence direction, required for beam 2: -1 for the MAD-X beam-2 sequence,
                1 for the beam-4 sequence (also named ``lhcb2``)

        Raises:
            ValueError: If an invalid beam number is provided
        """
        if beam not in (1, 2):
            raise ValueError(f"LHC beam must be 1 or 2, got {beam}")

        super().__init__(
            beam=beam,
            sequence_file=sequence_file,
            energy=energy,
            bpm_pattern=bpm_pattern,
            particle=particle,
            seq_dir=seq_dir,
        )
        self.configure_fit(
            errors=errors,
            misalignments=misalignments,
            optimise_energy=optimise_energy,
            custom_knobs_to_optimise=custom_knobs_to_optimise,
            backend=backend,
            acd_drive_tunes=acd_drive_tunes,
            dipole_fshift=dipole_fshift,
        )
        if normalise_bends is None:
            normalise_bends = self.optimises("bend", "k0")
        self.normalise_bends = normalise_bends

    def copy_with(self, **overrides) -> LHC:
        """Return a new LHC instance with selected parameters overridden."""
        kwargs: dict[str, Any] = {
            "beam": self.beam,
            "sequence_file": self.sequence_file,
            "energy": self.energy,
            "particle": self.particle,
            "dipole_fshift": self.dipole_fshift,
            "bpm_pattern": self.bpm_pattern,
            "normalise_bends": self.normalise_bends,
            "seq_dir": self.seq_dir,
            "acd_drive_tunes": self.acd_drive_tunes,
            **self.selection_kwargs(),
        }
        return LHC(**{**kwargs, **overrides})

    def corrector_files(self) -> tuple[Path, ...]:
        """omc3's corrector lists of this beam, for :func:`accelmo.correction.load_correctors`."""
        from omc3.model.accelerators.lhc import Lhc

        folder = Lhc.DEFAULT_CORRECTORS_DIR
        own = folder / f"correctors_b{self.beam}"
        return (
            own / "beta_correctors.json",
            own / "coupling_correctors.json",
            folder / "triplet_correctors.json",
        )

    def _mqs_circuits(self) -> dict[str, list[str]]:
        """The MQS magnets of every arc skew quadrupole circuit, by circuit (``KQS.L8B1``)."""
        circuits: dict[str, list[str]] = {}
        for left in range(1, 9):
            right = left % 8 + 1
            whole = f"{left}{right}" in WHOLE_ARC_MQS[self.beam]
            for side in (f"R{left}", f"L{right}"):
                circuit = f"KQS.{f'A{left}{right}' if whole else side}B{self.beam}"
                circuits.setdefault(circuit, []).extend(
                    f"MQS.{cell}{side}.B{self.beam}" for cell in MQS_CELLS
                )
        return circuits

    def _mqt_circuits(self) -> dict[str, list[str]]:
        """The MQT magnets of every arc trim circuit, by circuit (``KQTF.A12B1``)."""
        circuits: dict[str, list[str]] = {}
        for left in range(1, 9):
            right = left % 8 + 1
            for index, family in enumerate("FD"):
                parity = (left + self.beam - 1 + index) % 2
                circuits[f"KQT{family}.A{left}{right}B{self.beam}"] = [
                    f"MQT.{cell}{side}.B{self.beam}"
                    for side in (f"R{left}", f"L{right}")
                    for cell in MQT_CELLS
                    if cell % 2 == parity and f"{cell}{side}" not in MQT_ABSENT[self.beam]
                ]
        return circuits

    def _skew_groups(self) -> dict[str, tuple[str, list[str]]]:
        """Element kind and magnets of every fitted knob that several magnets share as a skew gradient."""
        groups = {}
        if self.optimises("skew_quad", "k1s"):
            groups |= {c: ("quadrupole", magnets) for c, magnets in self._mqs_circuits().items()}
        if self.optimises("bend_skew", "k1s"):
            for left in range(1, 9):
                right = left % 8 + 1
                groups[f"MB.A{left}{right}.B{self.beam}"] = (
                    "sbend",
                    [
                        f"MB.{letter}{cell}{side}.B{self.beam}"
                        for side in (f"R{left}", f"L{right}")
                        for cell, letters in ARC_BENDS.items()
                        for letter in letters
                    ],
                )
        return groups

    def knob_group_rules(self) -> tuple[KnobGroupRule, ...]:
        """Magnets with one skew gradient knob; with ``normalise_bends`` the MB.A/B/C/D of a half-cell share k0."""
        rules = [
            KnobGroupRule(kind, frozenset({"k1s"}), f"^{magnet.replace('.', '%.')}$", knob)
            for knob, (kind, magnets) in self._skew_groups().items()
            for magnet in magnets
        ]
        if self.optimises("mqt", "k1"):
            rules += [
                KnobGroupRule(
                    "quadrupole", frozenset({"k1"}), f"^{magnet.replace('.', '%.')}$", circuit
                )
                for circuit, magnets in self._mqt_circuits().items()
                for magnet in magnets
            ]
        if self.optimises("mqtl", "k1"):
            rules.append(
                KnobGroupRule(
                    "quadrupole",
                    frozenset({"k1"}),
                    "^(MQTL[HI]%.)[A-F](%d[LR]%d%.B[12])$",
                    "%1%2",
                )
            )
        if self.normalise_bends and self.optimises("bend", "k0"):
            rules.append(
                KnobGroupRule(
                    "sbend", frozenset({"k0"}), "(MB%.)([ABCD])([0-9]+[LR][1-8]%.B[12])", "%1%3"
                )
            )
        return tuple(rules)

    def group_elements(self) -> tuple[Element, ...]:
        """The magnets that share a skew gradient, MQT or MQTL knob."""
        groups = list(self._skew_groups().values())
        if self.optimises("mqt", "k1"):
            groups += [("quadrupole", magnets) for magnets in self._mqt_circuits().values()]
        if self.optimises("mqtl", "k1"):
            mqtl = [
                f"MQTL{kind}.{module}{cell}{side}{ir}.B{self.beam}"
                for kind, cell, modules in (("H", 6, "ABCDEF"), ("I", 9, "AB"))
                for module in modules
                for side in "LR"
                for ir in (3, 7)
            ]
            groups.append(("quadrupole", mqtl))
        return tuple(
            Element(magnet, kind, frozenset()) for kind, magnets in groups for magnet in magnets
        )

    @staticmethod
    def infer_monitor_plane(bpm_name: str) -> str:
        """LHC BPMs measure both planes simultaneously."""
        del bpm_name
        return "HV"

    def get_perturbation_families(self) -> dict[str, dict[str, float | str | dict]]:
        """Return perturbation-family metadata for LHC."""
        return {
            "d": {
                "default_rel_std": 1e-4,
                "pattern": "MB\\.",
            },
            "q": {
                "relative_error_table": self.QUAD_ERROR_TABLE,
            },
            "s": {
                "default_rel_std": 1e-4,
                "pattern": "MS\\.",
            },
        }
