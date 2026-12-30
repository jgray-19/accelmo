"""Base accelerator class defining the interface for all accelerators."""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar, NamedTuple

from pymadng_utils.accelerators.base import Accelerator as BaseAccelerator
from pymadng_utils.mad.ac_kickers import AC_KICKERS

from accelmo.machine.accelerators.magnet_grouping import (
    collapse_group_knobs,
    expand_group_covariance,
    expand_group_knobs,
)

LOGGER = logging.getLogger(__name__)
_INDEXED_RESULT_MULTIPOLE_RE = re.compile(r"\.(knl|ksl)\[(\d+)\]$")

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    import pandas as pd

    from accelmo.machine.knobs import Element


class KnobSpec(NamedTuple):
    """Specification for a single optimisable knob type."""

    kind: str
    attribute: str
    pattern: str
    nonzero_attr: str | None
    label: str


class KnobGroupRule(NamedTuple):
    """Elements of ``kind`` matching the Lua ``pattern`` share knob ``gsub(name, pattern, replacement)``.

    The knob keeps the attribute suffix (``.dk1l``, ``.tilt``, ...); each element gets ``weight * knob``.
    """

    kind: str
    attributes: frozenset[str]
    pattern: str
    replacement: str
    weight: float = 1.0


class SeriesKnob(NamedTuple):
    """Knob ``<element>.<suffix>@<tag>``: it adds to ``element``'s ``attribute`` only in series whose machine state sets ``gate_<tag>`` to 1."""

    element: str
    attribute: str
    tag: str


MISALIGNMENT_ATTRS = frozenset({"dx", "dy", "dz", "tilt"})


@dataclass(frozen=True)
class MagnetFamily:
    """A group of magnets sharing name patterns and the attributes that may be fitted.

    Attributes:
        patterns: Element kind -> Lua name pattern (one entry per kind; see
            :func:`accelmo.machine.patterns.lua_to_regex`).
        errors: Field attributes that may be fitted (``k1``, ``k0s``, ``knl[3]``, ``kick`` ...).
        misalignments: Alignment attributes that may be fitted (subset of ``MISALIGNMENT_ATTRS``).
        nonzero_attr: Only create knobs on elements where this attribute is nonzero.
        attr_patterns: Per-attribute pattern overriding ``patterns`` for every kind.
    """

    patterns: Mapping[str, str]
    errors: frozenset[str] = frozenset()
    misalignments: frozenset[str] = frozenset()
    nonzero_attr: str | None = None
    attr_patterns: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.misalignments - MISALIGNMENT_ATTRS or self.errors & MISALIGNMENT_ATTRS:
            raise ValueError(f"Misalignment attributes must be in {sorted(MISALIGNMENT_ATTRS)}")


def _normalise_selection(
    selection: Mapping[str, Iterable[str]] | None,
    families: Mapping[str, MagnetFamily],
    allowed: str,
) -> dict[str, frozenset[str]]:
    """Validate ``selection`` against each family's ``allowed`` attrs; drop empty entries."""
    result: dict[str, frozenset[str]] = {}
    for name, attrs in (selection or {}).items():
        if isinstance(attrs, str):
            raise TypeError(f"{allowed}[{name!r}] must be a collection of attributes, not a string")
        if name not in families:
            raise ValueError(f"Unknown magnet family {name!r}; valid: {sorted(families)}")
        attrs = frozenset(attrs)
        valid = getattr(families[name], allowed)
        if attrs - valid:
            raise ValueError(
                f"{allowed}[{name!r}] got {sorted(attrs - valid)}; valid: {sorted(valid)}"
            )
        if attrs:
            result[name] = attrs
    return result


class Accelerator(BaseAccelerator, ABC):
    """Abstract base class for accelerator definitions.

    This class encapsulates all backend-neutral machine configuration; the
    backend-specific code lives in ``accelmo.backend.<name>``.

    Subclasses declare ``FAMILIES``; callers pick what to fit with ``errors``
    and ``misalignments``, both keyed by family name.
    """

    FAMILIES: ClassVar[dict[str, MagnetFamily]] = {}
    #: MAD-NG ``method`` of the closed-orbit and closed-twiss solves.
    CLOSED_ORBIT_METHOD: ClassVar[int] = 6

    def configure_fit(
        self,
        *,
        errors: Mapping[str, Iterable[str]] | None,
        misalignments: Mapping[str, Iterable[str]] | None,
        optimise_energy: bool,
        custom_knobs_to_optimise: list[str] | None,
        backend: str,
        acd_drive_tunes: tuple[tuple[float, float], ...] | None = None,
        quadrupole_fringe: bool = False,
        dipole_mult_fringe: bool = False,
        dipole_fshift: bool = True,
    ) -> None:
        """Set what is fitted and how the model is built; each subclass calls it after its machine base.

        The machine (sequence, energy, BPM pattern) is the pymadng-utils base constructor's.

        Args:
            errors: Field errors to fit, keyed by ``FAMILIES`` name,
                e.g. ``{"quad": {"k1"}, "bend": {"k0"}}``
            misalignments: Alignment errors to fit, keyed by ``FAMILIES`` name,
                e.g. ``{"quad": {"dx", "dy", "dz", "tilt"}}``
            optimise_energy: Fit the beam energy (``pt``)
            custom_knobs_to_optimise: Extra global knob names to fit
            backend: Model backend of the fits (``accelmo.backend.BACKENDS``)
            acd_drive_tunes: Installs flattop AC kickers at the AC dipole: one (qx, qy) drive
                tune pair per measurement file. Each plane is kicked by a sin(phi) + b cos(phi)
                (``AC_KICKERS``, knobs ``hackicker_a.volt`` etc., start at 0). With more than
                one file each file gets its own (a, b) knobs (``hackicker_a.volt_f<i>``).
            quadrupole_fringe: Hard-edge quadrupole fringe in both codes
            dipole_mult_fringe: Hard-edge multipole fringe of the dipoles in both codes
            dipole_fshift: MAD-NG 1.2.0 dipole soft-edge orbit shift (xtrack has none)
        """
        self.errors = _normalise_selection(errors, self.FAMILIES, "errors")
        self.misalignments = _normalise_selection(misalignments, self.FAMILIES, "misalignments")
        self.optimise_energy = optimise_energy
        self.custom_knobs_to_optimise = custom_knobs_to_optimise
        self.backend = backend
        self.acd_drive_tunes = acd_drive_tunes
        self.quadrupole_fringe = quadrupole_fringe
        self.dipole_mult_fringe = dipole_mult_fringe
        self.dipole_fshift = dipole_fshift
        if "acd" in self.errors and acd_drive_tunes is None:
            raise ValueError("Fitting the acd family needs acd_drive_tunes")
        self.acd_files = len(acd_drive_tunes or ((),))
        if self.acd_files > 1 and "volt" not in self.errors.get("acd", ()):
            raise ValueError("More than one ACD file needs the kick fitted (one (a, b) per file)")

    def selection_kwargs(self) -> dict:
        """Return the constructor kwargs describing what is optimised (for ``copy_with``)."""
        return {
            "errors": self.errors,
            "misalignments": self.misalignments,
            "optimise_energy": self.optimise_energy,
            "custom_knobs_to_optimise": self.custom_knobs_to_optimise,
            "backend": self.backend,
        }

    def optimises(self, family: str, attribute: str) -> bool:
        """Return whether ``attribute`` of ``family`` is fitted (as error or misalignment)."""
        return attribute in self.errors.get(family, ()) or attribute in self.misalignments.get(
            family, ()
        )

    def get_knob_specs(self) -> list[KnobSpec]:
        """Expand the selected errors and misalignments into one spec per element kind."""
        specs = []
        for selection in (self.errors, self.misalignments):
            for name, attrs in selection.items():
                family = self.FAMILIES[name]
                for attr in sorted(attrs):
                    for kind, pattern in family.patterns.items():
                        pattern = family.attr_patterns.get(attr, pattern)
                        specs.append(
                            KnobSpec(kind, attr, pattern, family.nonzero_attr, f"{name} {attr}")
                        )
        return specs

    def has_any_optimisation(self) -> bool:
        """Check if any optimisation is enabled."""
        return (
            bool(self.errors or self.misalignments)
            or self.optimise_energy
            or bool(self.custom_knobs_to_optimise)
        )

    @property
    def ac_dipole_name(self) -> str:
        """Return the AC-dipole exciter name for machines that define one."""
        raise NotImplementedError(f"{type(self).__name__} does not define an AC-dipole exciter")

    @property
    @abstractmethod
    def tune_variables(self) -> tuple[str, str]:
        """Return the names of the horizontal and vertical tune variables."""

    @property
    @abstractmethod
    def tune_integers(self) -> tuple[int, int]:
        """Return the integer tune values."""

    def log_optimisation_targets(self) -> None:
        """Log the optimisation targets for this accelerator."""
        # Use an ordered-dict trick to deduplicate labels while preserving insertion order.
        seen: dict[str, None] = {}
        for spec in self.get_knob_specs():
            seen[spec.label] = None
        if self.optimise_energy:
            seen["beam energy"] = None
        if self.custom_knobs_to_optimise:
            seen[f"custom knobs: {self.custom_knobs_to_optimise}"] = None
        if seen:
            LOGGER.debug("Optimisation targets: %s", ", ".join(seen))
        else:
            LOGGER.debug("No optimisation targets set.")

    @abstractmethod
    def copy_with(self, **overrides) -> Accelerator:
        """Return a new instance of the same type with selected parameters overridden."""

    def series_knobs(self) -> tuple[SeriesKnob, ...]:
        """Knobs that act in some series only (see :class:`SeriesKnob`); none by default."""
        return ()

    def knob_group_rules(self) -> tuple[KnobGroupRule, ...]:
        """Rules for elements that share one knob; the first matching rule applies."""
        return ()

    def group_elements(self) -> tuple[Element, ...]:
        """The elements :meth:`knob_group_rules` act on, to expand shared knobs without a model."""
        return ()

    def expand_knobs(self, values: dict[str, float]) -> dict[str, float]:
        """Physical knob values of shared-knob ``values``, each element taking ``weight * value``."""
        return expand_group_knobs(values, self.knob_group_rules(), self.group_elements())

    def expand_covariance(self, covariance: pd.DataFrame) -> pd.DataFrame:
        """Covariance of the shared knobs as one over the physical knobs."""
        return expand_group_covariance(covariance, self.knob_group_rules(), self.group_elements())

    def normalise_initial_knobs(self, knobs: dict[str, float]) -> dict[str, float]:
        """Map physical initial values into optimisation-space (shared) knob names."""
        return collapse_group_knobs(knobs, self.knob_group_rules(), self.group_elements())

    def format_result_knob_names(self, knob_names: list[str]) -> list[str]:
        """Format knob names for result reporting.

        Args:
            knob_names: Knob names as used in optimisation

        Returns:
            Knob names adjusted for reporting (default: unchanged)
        """
        formatted = []
        for knob_name in knob_names:
            match = _INDEXED_RESULT_MULTIPOLE_RE.search(knob_name)
            if match is not None:
                table, index_str = match.groups()
                order = int(index_str) - 1
                suffix = f".dk{order}l" if table == "knl" else f".dk{order}sl"
                knob_name = _INDEXED_RESULT_MULTIPOLE_RE.sub(suffix, knob_name)
            formatted.append(knob_name)
        return formatted

    def format_result_knobs(self, knobs: dict[str, float]) -> dict[str, float]:
        """Map optimisation-space knob values to user-facing result names."""
        names = self.format_result_knob_names(list(knobs))
        return self.expand_knobs(dict(zip(names, knobs.values(), strict=True)))

    def format_result_uncertainties(self, sigmas: dict[str, float]) -> dict[str, float]:
        """:meth:`format_result_knobs` for standard deviations (a sign-flipped knob keeps sigma)."""
        return {name: abs(value) for name, value in self.format_result_knobs(sigmas).items()}

    @property
    def has_ac_kickers(self) -> bool:
        """True when ``acd_drive_tunes`` is set (the kicks' phase depends on the start turn)."""
        return self.acd_drive_tunes is not None

    def ac_kicker_freqs(self, file_index: int) -> tuple[float, float]:
        """Drive tunes of the AC kickers for file ``file_index`` (needs ``acd_drive_tunes``)."""
        if self.acd_drive_tunes is None:
            raise ValueError("ac_kicker_freqs needs acd_drive_tunes")
        return self.acd_drive_tunes[file_index]

    def ac_kicker_volt_knobs(self, file_index: int) -> tuple[str, str, str, str] | None:
        """Per-file AC-kicker voltage knobs, or None with one ACD file."""
        if self.acd_files == 1:
            return None
        h_a, h_b, v_a, v_b = (f"{name}.volt_f{file_index}" for name in AC_KICKERS)
        return h_a, h_b, v_a, v_b

    def get_perturbation_families(self) -> dict[str, dict[str, str | float | dict]]:
        """Return per-family override metadata keyed by family code d/q/s."""
        return {}

    @staticmethod
    @abstractmethod
    def infer_monitor_plane(bpm_name: str) -> str:
        """Infer measurement plane from BPM name."""


def without_kickers(accelerator: Accelerator) -> Accelerator:
    """``accelerator`` without the AC kickers and their knobs."""
    return accelerator.copy_with(
        acd_drive_tunes=None, errors={k: v for k, v in accelerator.errors.items() if k != "acd"}
    )
