"""Expand and collapse shared (grouped) knobs from an accelerator's ``knob_group_rules``."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from accelmo.machine.knobs import knob_suffix
from accelmo.machine.patterns import lua_replacement_to_regex, lua_to_regex

if TYPE_CHECKING:
    from collections.abc import Iterable

    from accelmo.machine.accelerators.base import KnobGroupRule
    from accelmo.machine.knobs import Element

RTOL = 1e-12
ATOL = 1e-15


def group_members(
    rules: Iterable[KnobGroupRule], elements: Iterable[Element]
) -> dict[str, list[tuple[str, float]]]:
    """Shared knob name -> ``[(physical knob name, weight)]``; the first matching rule applies per attribute."""
    compiled = [
        (rule, lua_to_regex(rule.pattern), lua_replacement_to_regex(rule.replacement))
        for rule in rules
    ]
    members: dict[str, list[tuple[str, float]]] = {}
    for element in elements:
        taken: set[str] = set()
        for rule, pattern, replacement in compiled:
            if rule.kind != element.kind or not pattern.search(element.name):
                continue
            shared = pattern.sub(replacement, element.name, count=1)
            for attribute in sorted(rule.attributes - taken):
                suffix = knob_suffix(attribute)
                members.setdefault(f"{shared}.{suffix}", []).append(
                    (f"{element.name}.{suffix}", rule.weight)
                )
            taken |= rule.attributes
    return members


def expand_group_knobs(
    values: dict[str, float], rules: Iterable[KnobGroupRule], elements: Iterable[Element]
) -> dict[str, float]:
    """Physical knob values of shared-knob ``values`` (``weight * value``); other names pass through."""
    members = group_members(rules, elements)
    expanded: dict[str, float] = {}
    for name, value in values.items():
        for physical, weight in members.get(name, [(name, 1.0)]):
            expanded[physical] = weight * float(value)
    return expanded


def collapse_group_knobs(
    values: dict[str, float], rules: Iterable[KnobGroupRule], elements: Iterable[Element]
) -> dict[str, float]:
    """Shared-knob values of physical ``values``; every member must be present and consistent."""
    members = group_members(rules, elements)
    shared_of = {
        physical: (shared, weight)
        for shared, group in members.items()
        for physical, weight in group
    }
    collapsed: dict[str, float] = {}
    found: dict[str, dict[str, float]] = {}
    for name, value in values.items():
        if name in shared_of:
            shared, weight = shared_of[name]
            found.setdefault(shared, {})[name] = float(value) / weight
        else:
            collapsed[name] = float(value)
    for shared, group in found.items():
        expected = {physical for physical, _ in members[shared]}
        if set(group) != expected:
            raise ValueError(
                f"Shared knob {shared} needs all of {sorted(expected)}, got {sorted(group)}"
            )
        scaled = list(group.values())
        if not np.allclose(scaled, scaled[0], rtol=RTOL, atol=ATOL):
            raise ValueError(
                f"Shared knob {shared} has unequal physical values (divided by their weights): "
                + ", ".join(f"{name}={value:.15g}" for name, value in group.items())
            )
        collapsed[shared] = scaled[0]
    return collapsed


def expand_group_covariance(
    covariance: pd.DataFrame, rules: Iterable[KnobGroupRule], elements: Iterable[Element]
) -> pd.DataFrame:
    """Covariance of the shared knobs as one over the physical knobs, ``M C M^T``.

    ``M`` is the linear map of :func:`expand_group_knobs`; names it leaves unchanged keep theirs.
    """
    rules, elements = tuple(rules), tuple(elements)
    columns = {name: expand_group_knobs({name: 1.0}, rules, elements) for name in covariance.index}
    physical = sorted({knob for expanded in columns.values() for knob in expanded})
    expansion = pd.DataFrame(0.0, index=physical, columns=list(covariance.index))
    for name, expanded in columns.items():
        for knob, factor in expanded.items():
            expansion.loc[knob, name] = factor
    matrix = expansion.to_numpy() @ covariance.to_numpy(float) @ expansion.to_numpy().T
    return pd.DataFrame(matrix, index=physical, columns=physical)
