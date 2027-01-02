"""The circuits a correction may change, read from omc3's corrector lists or a file like them."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

KEYS = {"size", "min", "max"}


@dataclass(frozen=True)
class Corrector:
    """A circuit: a MAD-X variable, the typical size of its trim and its strength limits."""

    name: str
    #: A trim of this size costs as much as one observable off by its tolerance.
    size: float
    #: Limits of the total strength (present setting plus trim), in the unit of the variable.
    minimum: float = -math.inf
    maximum: float = math.inf

    def __post_init__(self) -> None:
        if not self.size > 0:
            raise ValueError(f"{self.name}: the trim size must be > 0, got {self.size}")
        if not self.minimum < self.maximum:
            raise ValueError(f"{self.name}: limits {self.minimum} to {self.maximum} leave no range")


def load_correctors(
    files: Path | Iterable[Path], categories: Iterable[str], *, default_size: float | None = None
) -> list[Corrector]:
    """The circuits of ``categories``, each once, in file order.

    A file is omc3's: ``{category: [variable, ...]}``. A category may also give each variable its
    trim size and limits: ``{category: {variable: {"size": 1e-5, "min": 0, "max": 8.8e-3}}}``, all
    three optional. As in omc3, a category of a later file replaces that of an earlier one.
    Variables without a size take ``default_size``.
    """
    merged: dict[str, list | dict] = {}
    for file in [files] if isinstance(files, str | Path) else files:
        merged |= json.loads(Path(file).read_text())
    categories = list(categories)
    if unknown := sorted(set(categories) - set(merged)):
        raise ValueError(f"No corrector categories {unknown}; the files have {sorted(merged)}")

    settings: dict[str, dict[str, float]] = {}
    for category in categories:
        entries = merged[category]
        for name in entries:
            given = entries[name] if isinstance(entries, dict) else {}
            if wrong := sorted(set(given) - KEYS):
                raise ValueError(f"{name}: unknown settings {wrong}, only {sorted(KEYS)}")
            settings.setdefault(name.lower(), {}).update(given)
    unsized = [name for name, given in settings.items() if "size" not in given]
    if unsized and default_size is None:
        raise ValueError(f"No trim size for {unsized[:5]}: give one in the file or a default_size")
    return [
        Corrector(
            name,
            float(given.get("size", default_size)),
            float(given.get("min", -math.inf)),
            float(given.get("max", math.inf)),
        )
        for name, given in settings.items()
    ]
