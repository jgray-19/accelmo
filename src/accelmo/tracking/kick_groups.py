"""AC-kick files that share a drive amplitude: one amplitude per group and plane, a phase per file.

The workers track each file with its own in-phase and quadrature kicks ``a`` and ``b``. A grouped
file is fitted as ``a = A cos(phi)``, ``b = A sin(phi)``, with ``A`` shared by its group.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

#: ``<plane>ackicker_<a|b>.volt_f<file>``: the in-phase (a) and quadrature (b) kick of one file.
KICK_KNOB_RE = re.compile(r"^([hv])ackicker_([ab])\.volt_f(\d+)$")
#: Fit parameters that replace the kick knobs of grouped files.
KICK_PARAM_RE = re.compile(r"^[hv]ackicker\.(amp_g|phase_f)(\d+)$")


class KickGroups:
    """The map from fit parameters to the knobs, for ``groups`` of file indices.

    ``names`` are the fit parameters: the knobs, with the ``a`` of each grouped file replaced by
    its phase (rad) and its ``b`` removed, and the amplitudes inserted before the last
    ``n_trailing`` knobs. Files in no group keep their own ``a`` and ``b``.
    """

    def __init__(
        self, knob_names: Sequence[str], groups: Sequence[Sequence[int]], n_trailing: int = 0
    ) -> None:
        kicks: dict[tuple[str, int], dict[str, int]] = {}
        for i, name in enumerate(knob_names):
            if match := KICK_KNOB_RE.match(name):
                plane, part, file = match.groups()
                kicks.setdefault((plane, int(file)), {})[part] = i
        planes = sorted({plane for plane, _ in kicks})
        group_of = {file: g for g, files in enumerate(groups) for file in files}
        missing = [
            (plane, file)
            for file in group_of
            for plane in planes
            if len(kicks.get((plane, file), {})) != 2
        ]
        if not planes or missing:
            raise ValueError(f"kick_groups needs the kick knobs a and b of every file: {missing}")

        grouped = [(plane, file) for plane in planes for file in sorted(group_of)]
        phase_at = {kicks[key]["a"]: f"{key[0]}ackicker.phase_f{key[1]}" for key in grouped}
        dropped = {kicks[key]["b"] for key in grouped}
        kept = [i for i in range(len(knob_names)) if i not in dropped]
        head, tail = kept[: len(kept) - n_trailing], kept[len(kept) - n_trailing :]
        amplitudes = [f"{p}ackicker.amp_g{g}" for p in planes for g in range(len(groups))]
        self.knob_names = list(knob_names)
        self.names = [
            *(phase_at.get(i, knob_names[i]) for i in head),
            *amplitudes,
            *(knob_names[i] for i in tail),
        ]
        column = {name: j for j, name in enumerate(self.names)}
        ungrouped = [i for i in kept if i not in phase_at]
        self._free_knobs = np.array(ungrouped, dtype=int)
        self._free_params = np.array([column[knob_names[i]] for i in ungrouped], dtype=int)
        self._a = np.array([kicks[key]["a"] for key in grouped], dtype=int)
        self._b = np.array([kicks[key]["b"] for key in grouped], dtype=int)
        self._phase = np.array([column[phase_at[kicks[key]["a"]]] for key in grouped], dtype=int)
        self._amplitude = np.array(
            [column[f"{plane}ackicker.amp_g{group_of[file]}"] for plane, file in grouped], dtype=int
        )

    def params(self, knobs: Mapping[str, float]) -> np.ndarray:
        """Fit parameters of ``knobs``: each amplitude is the mean of its files' ``hypot(a, b)``."""
        values = np.array([knobs[name] for name in self.knob_names], dtype=float)
        a, b = values[self._a], values[self._b]
        radius = np.hypot(a, b)
        if not np.all(radius > 0):
            raise ValueError("kick_groups needs nonzero start kicks; fit them ungrouped first")
        params = np.zeros(len(self.names))
        params[self._free_params] = values[self._free_knobs]
        params[self._phase] = np.arctan2(b, a)
        np.add.at(params, self._amplitude, radius / np.bincount(self._amplitude)[self._amplitude])
        return params

    def knobs(self, params: np.ndarray) -> np.ndarray:
        """The knob values at ``params``, in ``knob_names`` order."""
        values = np.zeros(len(self.knob_names))
        values[self._free_knobs] = params[self._free_params]
        amplitude, phase = params[self._amplitude], params[self._phase]
        values[self._a] = amplitude * np.cos(phase)
        values[self._b] = amplitude * np.sin(phase)
        return values

    def jacobian(self, params: np.ndarray) -> np.ndarray:
        """``d knobs / d params``, ``(n_knobs, n_params)``."""
        jacobian = np.zeros((len(self.knob_names), len(self.names)))
        jacobian[self._free_knobs, self._free_params] = 1.0
        amplitude, phase = params[self._amplitude], params[self._phase]
        jacobian[self._a, self._amplitude] = np.cos(phase)
        jacobian[self._b, self._amplitude] = np.sin(phase)
        jacobian[self._a, self._phase] = -amplitude * np.sin(phase)
        jacobian[self._b, self._phase] = amplitude * np.cos(phase)
        return jacobian
