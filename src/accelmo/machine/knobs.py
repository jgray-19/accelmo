"""Which elements carry which knob: decided here in Python, installed by each backend.

A backend lists its elements (:class:`Element`); :func:`plan_knobs` applies the accelerator's
knob specs and group rules and returns what to install.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, NamedTuple

from pymadng_utils.mad.ac_kickers import AC_KICKERS
from pymadng_utils.mad.accelerator_mad_interface import (
    MAX_MULTIPOLE,
    MULTIPOLE_ATTRS,
    MultipoleInfo,
)

from accelmo.machine.patterns import lua_replacement_to_regex, lua_to_regex

if TYPE_CHECKING:
    from collections.abc import Iterable

    from accelmo.machine.accelerators import Accelerator

_INDEXED_MULTIPOLE_RE = re.compile(r"^(knl|ksl)\[(\d+)\]$")
#: A magnet at or below this |strength| is off and gets no knob (k1: m^-2); others: exactly zero.
OFF_STRENGTHS = {"k1": 1e-6}


class Element(NamedTuple):
    """A model element a knob may sit on; ``nonzero`` lists its powered ``nonzero_attr`` strengths."""

    name: str
    kind: str
    nonzero: frozenset[str]


class KnobMember(NamedTuple):
    """Element ``element`` takes ``weight * knob`` for ``attribute``."""

    knob: str
    element: str
    kind: str
    attribute: str
    weight: float

    @property
    def multipole(self) -> MultipoleInfo | None:
        """The ``dknl``/``dksl`` slot this knob perturbs, or ``None`` for a direct attribute."""
        return multipole_info(self.attribute)


class KnobPlan(NamedTuple):
    """``members`` to install (one per element and attribute) and the fitted ``knob_names``.

    ``knob_names`` follow the first appearance of each knob along the elements, then the
    per-file AC-kicker voltages, then ``pt``.
    """

    members: tuple[KnobMember, ...]
    knob_names: tuple[str, ...]
    #: ``(knob, copy)``: with several ACD files each ``<kicker>.volt`` starts every per-file knob.
    copies: tuple[tuple[str, str], ...] = ()


def multipole_info(attribute: str) -> MultipoleInfo | None:
    """Multipole metadata of ``k1``, ``k0s``, ``knl[3]``, ...; ``None`` for a direct attribute."""
    if attribute in MULTIPOLE_ATTRS:
        return MULTIPOLE_ATTRS[attribute]
    match = _INDEXED_MULTIPOLE_RE.fullmatch(attribute)
    if match is None:
        return None
    table, index = match.group(1), int(match.group(2))
    if not 1 <= index <= MAX_MULTIPOLE:
        return None
    return MULTIPOLE_ATTRS[f"k{index - 1}" if table == "knl" else f"k{index - 1}s"]


def knob_suffix(attribute: str) -> str:
    """Knob name suffix: the ``dk<n>l`` of a multipole attribute, else the attribute."""
    info = multipole_info(attribute)
    return attribute if info is None else info.dk_suffix


def plan_knobs(accelerator: Accelerator, elements: Iterable[Element]) -> KnobPlan:
    """Knobs of ``accelerator``'s fit over ``elements`` (in sequence order)."""
    specs = [(spec, lua_to_regex(spec.pattern)) for spec in accelerator.get_knob_specs()]
    rules = [
        (rule, lua_to_regex(rule.pattern), lua_replacement_to_regex(rule.replacement))
        for rule in accelerator.knob_group_rules()
    ]
    members: list[KnobMember] = []
    seen: set[tuple[str, str]] = set()
    elements = list(elements)
    for element in elements:
        for spec, regex in specs:
            if (
                element.kind != spec.kind
                or not regex.search(element.name)
                or (spec.nonzero_attr is not None and spec.nonzero_attr not in element.nonzero)
                or (element.name, spec.attribute) in seen
            ):
                continue
            seen.add((element.name, spec.attribute))
            knob, weight = f"{element.name}.{knob_suffix(spec.attribute)}", 1.0
            for rule, pattern, replacement in rules:
                if (
                    rule.kind == spec.kind
                    and spec.attribute in rule.attributes
                    and pattern.search(element.name)
                ):
                    knob = f"{pattern.sub(replacement, element.name, count=1)}.{knob_suffix(spec.attribute)}"
                    weight = rule.weight
                    break
            members.append(KnobMember(knob, element.name, element.kind, spec.attribute, weight))

    kinds = {element.name: element.kind for element in elements}
    for extra in accelerator.series_knobs():
        if (extra.element, extra.attribute) not in seen:
            raise ValueError(
                f"Series knob on {extra.element} {extra.attribute} needs that attribute fitted on the element"
            )
        members.append(
            KnobMember(
                f"{extra.element}.{knob_suffix(extra.attribute)}@{extra.tag}",
                extra.element,
                kinds[extra.element],
                extra.attribute,
                1.0,
            )
        )

    names = list(dict.fromkeys(member.knob for member in members))
    copies = []
    if accelerator.acd_files > 1:
        for kicker in AC_KICKERS:
            base = f"{kicker}.volt"
            if base in names:
                names.remove(base)
                copies += [(base, f"{base}_f{index}") for index in range(accelerator.acd_files)]
        names += [copy for _, copy in copies]
    if accelerator.optimise_energy:
        names.append("pt")
    if accelerator.custom_knobs_to_optimise is not None:
        keep = set(accelerator.custom_knobs_to_optimise)
        names = [name for name in names if name in keep]
    return KnobPlan(tuple(members), tuple(names), tuple(copies))
