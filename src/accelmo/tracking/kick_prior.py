"""Gaussian prior holding the AC-kick amplitudes of files driven at the same setting equal."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

#: ``<plane>ackicker_<a|b>.volt_f<file>``: the in-phase (a) and quadrature (b) kick of one file.
KICK_KNOB_RE = re.compile(r"^([hv])ackicker_([ab])\.volt_f(\d+)$")
#: ``all``: one amplitude for both planes and every file; ``planes``: one per plane.
EQUAL_KICK_GROUPS = ("all", "planes")


class ZeroStartKicksError(ValueError):
    """A group's kicks are all zero at the start: no amplitude scale to hold them equal at."""


class EqualKickPrior:
    """``|v|² = a² + b²`` of every (plane, file) kick relative to its group's current mean ``|v|²``
    equal to 1 within ``2 sigma`` (``sigma`` relative on the amplitude).

    Scale-free: it neither favours nor resists a common rescaling of a group's kicks. The drive
    phases stay free. ``groups`` is one of :data:`EQUAL_KICK_GROUPS`. ``hold_scale`` also holds each
    group's mean ``|v|²`` at its start value (same width), which fixes the kick scale.
    """

    def __init__(
        self,
        knob_names: Sequence[str],
        start: np.ndarray,
        groups: str,
        sigma: float,
        hold_scale: bool = False,
    ) -> None:
        if groups not in EQUAL_KICK_GROUPS:
            raise ValueError(f"equal_kicks must be one of {EQUAL_KICK_GROUPS}, got {groups!r}")
        index: dict[tuple[str, str], dict[str, int]] = {}
        for i, name in enumerate(knob_names):
            if match := KICK_KNOB_RE.match(name):
                plane, part, file = match.groups()
                index.setdefault((plane, file), {})[part] = i
        if not index or any(len(parts) != 2 for parts in index.values()):
            raise ValueError("equal_kicks needs both kick components (a, b) of every file")
        self.name = f"equal kicks ({groups})"
        keys = sorted(index, key=lambda key: (key[0], int(key[1])))
        self.a = np.array([index[key]["a"] for key in keys])
        self.b = np.array([index[key]["b"] for key in keys])
        planes = np.array([key[0] for key in keys])
        self.groups = (
            [np.arange(len(keys))]
            if groups == "all"
            else [np.flatnonzero(planes == p) for p in sorted(set(planes))]
        )
        self.n_params = len(knob_names)
        squared = self._squared(start)
        if not all(squared[group].any() for group in self.groups):
            raise ZeroStartKicksError("equal_kicks needs nonzero start kicks in every group")
        self.width = 2.0 * sigma
        self.reference = [squared[group].mean() for group in self.groups] if hold_scale else None

    def _squared(self, params: np.ndarray) -> np.ndarray:
        return params[self.a] ** 2 + params[self.b] ** 2

    def residual(self, params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """See :meth:`accelmo.fitting.priors.Prior.residual`."""
        squared = self._squared(params)
        d_squared = np.zeros((len(squared), self.n_params))
        rows = np.arange(len(squared))
        d_squared[rows, self.a] = 2.0 * params[self.a]
        d_squared[rows, self.b] = 2.0 * params[self.b]
        r, jac = [], []
        for group in self.groups:
            mean, d_mean = squared[group].mean(), d_squared[group].mean(axis=0)
            ratio = squared[group] / mean
            r.append((ratio - 1.0) / self.width)
            jac.append((d_squared[group] - ratio[:, None] * d_mean) / (mean * self.width))
        if self.reference is not None:
            for group, ref in zip(self.groups, self.reference, strict=True):
                r.append(np.array([(squared[group].mean() / ref - 1.0) / self.width]))
                jac.append((d_squared[group].mean(axis=0) / (ref * self.width))[None, :])
        return np.concatenate(r), np.vstack(jac)
