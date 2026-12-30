"""Reading a MAD-X sequence for xsuite: element kinds, the cached environment, line ranges."""

from __future__ import annotations

import fcntl
import re
from typing import TYPE_CHECKING

import xtrack as xt

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

#: MAD-X base element kinds the knob families select.
KINDS = {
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
_DECLARATION = re.compile(r"^\s*([A-Za-z_][\w.$]*)\s*:\s*([A-Za-z_][\w.$]*)", re.MULTILINE)
_NAME_DOLLAR = re.compile(r"(?<=\w)\$(?=\w)")
_KILL_FRINGE = re.compile(r"\bkill_(ent|exi)_fringe\s*:?=\s*true\b", re.IGNORECASE)


def madx_element_kinds(sequence_file: Path) -> dict[str, str]:
    """Base MAD-X kind of every element declared in a sequence file (upper-case names)."""
    parents = {
        name.upper(): parent.lower()
        for name, parent in _DECLARATION.findall(sequence_file.read_text())
    }
    kinds = {}
    for name, first in parents.items():
        parent, seen = first, {name}
        while parent not in KINDS and parent.upper() in parents and parent.upper() not in seen:
            seen.add(parent.upper())
            parent = parents[parent.upper()]
        kinds[name] = parent
    return kinds


def madx_killed_fringes(sequence_file: Path) -> dict[str, set[str]]:
    """Faces (``ent``, ``exi``) without a fringe per lower-case element; xsuite's loader drops them."""
    killed = {}
    for statement in sequence_file.read_text().split(";"):
        declaration = _DECLARATION.search(statement)
        faces = {face.lower() for face in _KILL_FRINGE.findall(statement)}
        if declaration and faces:
            killed[declaration[1].lower()] = faces
    return killed


def range_indices(names: Sequence[str], span: str) -> tuple[int, int]:
    """``first/last`` (``$start``/``$end`` allowed) as inclusive indices into ``names``."""
    first, last = span.split("/")
    upper = [name.upper() for name in names]
    start = 0 if first == "$start" else upper.index(first.upper())
    stop = len(names) - 1 if last == "$end" else upper.index(last.upper())
    return start, stop


def load_environment(sequence_file: Path) -> xt.Environment:
    """The sequence as an xsuite environment, through a JSON cache shared by the workers."""
    cache = sequence_file.with_suffix(".json")
    with sequence_file.with_suffix(".json.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not cache.exists() or sequence_file.stat().st_mtime > cache.stat().st_mtime:
            # xsuite's parser rejects the `$` inside MAD-X names such as `arc10$start`
            text = _NAME_DOLLAR.sub("_", sequence_file.read_text())
            written = cache.with_suffix(".json.tmp")
            xt.load(string=text, format="madx", _rbend_correct_k0=True).to_json(written)
            written.replace(cache)  # readers hold no lock, so the cache appears complete
    return xt.Environment.from_json(cache)
