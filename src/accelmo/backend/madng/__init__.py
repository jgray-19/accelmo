"""MAD-NG backend: everything that imports ``pymadng`` or ``pymadng_utils.mad`` or sends Lua."""

from .session import MadInterface

__all__ = ["MadInterface"]
