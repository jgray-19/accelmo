"""Model backends: MAD-NG (``madng``), xtrack (``xtrack``) and both (``mixed``). See :mod:`accelmo.backend.protocol`."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from accelmo.backend.protocol import Backend

BACKENDS = ("madng", "xtrack", "mixed")


def get_backend(name: str) -> Backend:
    """The backend module ``accelmo.backend.<name>.engines``."""
    if name not in BACKENDS:
        raise ValueError(f"Unknown backend {name!r}; valid: {BACKENDS}")
    try:
        return cast("Backend", import_module(f"accelmo.backend.{name}.engines"))
    except ModuleNotFoundError as err:
        if name == "xtrack" and err.name == "xtrack":
            raise ImportError(
                "The xtrack backend needs xtrack (with tpsa), which is not installed by accelmo."
            ) from err
        raise
