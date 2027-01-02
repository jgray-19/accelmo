"""BPM readout errors (gains and rolls), shared by the closed-orbit (poco) and tracking fits.

The readout acts on the model, as in MATLAB LOCO [2, eq. 4]::

    (x_read)   (a  b) (x)
    (y_read) = (c  d) (y)      M = G R(θ),  G = diag(1 + gx, 1 + gy),

    R(θ) = ( cos θ   sin θ)    a = (1 + gx) cos θ,   b = (1 + gx) sin θ,
           (-sin θ   cos θ)    c = -(1 + gy) sin θ,  d = (1 + gy) cos θ.

``R`` takes the beam position into the frame of a BPM rolled by ``θ`` (MAD tilt
convention), then ``G`` is the electronics gain. This is LOCO's general ``(a, b, c, d)``
restricted to a rigid roll; without rolls it is ``diag(1 + gx, 1 + gy)``. Because ``M``
multiplies the model (not the measurement, as in the original LOCO [1]), a single-plane
BPM still mixes both model planes and only its measured reading enters the loss [2].
Momenta are never read. The derivatives are::

    ∂M/∂gx = E_xx R,   ∂M/∂gy = E_yy R,   ∂M/∂θ = G R',   R' = (-sin θ   cos θ)
                                                               (-cos θ  -sin θ)
    ∂²M/∂g∂θ = E R',   ∂²M/∂θ² = -M,      ∂²M/∂g∂g = 0,

with ``E_xx = diag(1, 0)``, ``E_yy = diag(0, 1)``. The parameters travel in the knob dict
as ``bpmgain.<x|y>.<BPM>`` and ``bpmroll.<BPM>``.

A closed-orbit fit of absolute orbits may also fit a BPM offset ``o_p`` in the planes of
``ReadoutLayout.offset_planes``: the reading is ``M m + o`` with ``o`` in the units of the orbit, and
``∂(reading_a)/∂o_p = δ_ap``. Offsets are not part of :func:`readout_matrices`.

[1] J. Safranek, "Experimental determination of storage ring optics using orbit response
    measurements", Nucl. Instrum. Methods A 388, 27 (1997).
[2] J. Safranek, G. Portmann, A. Terebilo, C. Steier, "MATLAB-based LOCO", EPAC 2002,
    WEPLE003, sec. 3.4.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping

    from turn_by_turn.structures import TbtData

GAIN_PREFIX = "bpmgain"
ROLL_PREFIX = "bpmroll"
OFFSET_PREFIX = "bpmoffset"
PLANES = ("x", "y")


def roll_names(names: list[str]) -> list[str]:
    """The BPM roll parameters among ``names``."""
    return [name for name in names if name.startswith(f"{ROLL_PREFIX}.")]


def bpm_gain_name(plane: str, bpm: str) -> str:
    """Fit-parameter name of the gain of ``bpm`` in ``plane``."""
    return f"{GAIN_PREFIX}.{plane}.{bpm}"


def bpm_roll_name(bpm: str) -> str:
    """Fit-parameter name of the roll of ``bpm``."""
    return f"{ROLL_PREFIX}.{bpm}"


def bpm_offset_name(plane: str, bpm: str) -> str:
    """Fit-parameter name of the offset of ``bpm`` in ``plane``."""
    return f"{OFFSET_PREFIX}.{plane}.{bpm}"


def readout_sigmas(
    names: list[str],
    gain_sigma: float | None,
    roll_sigma: float | None,
    offset_sigma: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Prior width of each readout parameter of ``names`` (offsets: per plane); 0 where its kind has none."""
    rolls = set(roll_names(names))
    return np.array(
        [
            (
                roll_sigma
                if name in rolls
                else (offset_sigma or {}).get(name.split(".", 2)[1])
                if name.startswith(f"{OFFSET_PREFIX}.")
                else gain_sigma
            )
            or 0.0
            for name in names
        ]
    )


def is_bpm_readout(name: str) -> bool:
    """True if ``name`` is a BPM gain, roll or offset parameter."""
    return name.startswith((f"{GAIN_PREFIX}.", f"{ROLL_PREFIX}.", f"{OFFSET_PREFIX}."))


def without_bpm_readout(knobs: dict[str, float]) -> dict[str, float]:
    """``knobs`` without the BPM readout parameters."""
    return {k: v for k, v in knobs.items() if not is_bpm_readout(k)}


def only_bpm_readout(knobs: dict[str, float]) -> dict[str, float]:
    """Only the BPM readout parameters of ``knobs``."""
    return {k: v for k, v in knobs.items() if is_bpm_readout(k)}


def zero_mean_gain_groups(names: list[str], planes: tuple[str, ...]) -> list[np.ndarray]:
    """Per plane of ``planes``, the indices into ``names`` of that plane's BPM gains.

    These are the groups whose mean a fit with ``zero_mean_gain_planes`` holds at 0.
    """
    if unknown := sorted(set(planes) - set(PLANES)):
        raise ValueError(f"zero_mean_gain_planes must be among {PLANES}, got {unknown}")
    groups = []
    for plane in planes:
        prefix = f"{GAIN_PREFIX}.{plane}."
        group = np.array([i for i, name in enumerate(names) if name.startswith(prefix)], dtype=int)
        if not len(group):
            raise ValueError(f"zero_mean_gain_planes: no fitted BPM {plane} gains")
        groups.append(group)
    return groups


def zero_mean_roll_group(names: list[str]) -> np.ndarray:
    """The indices into ``names`` of the BPM rolls, the group whose mean a ``zero_mean_roll`` fit holds at 0."""
    rolls = set(roll_names(names))
    group = np.array([i for i, name in enumerate(names) if name in rolls], dtype=int)
    if not len(group):
        raise ValueError("zero_mean_roll: no fitted BPM rolls")
    return group


def bpm_gains(knobs: dict[str, float], plane: str, bpms: list[str] | tuple[str, ...]) -> np.ndarray:
    """The ``plane`` gain of each of ``bpms`` from ``knobs``; 0 where a gain is absent."""
    return np.array([knobs.get(bpm_gain_name(plane, bpm), 0.0) for bpm in bpms])


@dataclass(frozen=True)
class ReadoutLayout:
    """The fitted readout parameters: per BPM ``gx, gy``, with ``rolls`` ``θ``, then one offset per ``offset_planes``."""

    bpms: tuple[str, ...] = ()
    rolls: bool = False
    offset_planes: tuple[str, ...] = ()

    @property
    def n_matrix(self) -> int:
        """Parameters per BPM that enter ``M``: the gains and the roll."""
        return 3 if self.rolls else 2

    @property
    def per_bpm(self) -> int:
        """Parameters per BPM."""
        return self.n_matrix + len(self.offset_planes)

    @property
    def size(self) -> int:
        """Number of readout parameters."""
        return self.per_bpm * len(self.bpms)

    def bpm_names(self, bpm: str) -> list[str]:
        """The parameter names of one BPM, in layout order."""
        names = [bpm_gain_name(plane, bpm) for plane in PLANES]
        if self.rolls:
            names.append(bpm_roll_name(bpm))
        return [*names, *(bpm_offset_name(plane, bpm) for plane in self.offset_planes)]

    @property
    def names(self) -> list[str]:
        """Every parameter name, BPM by BPM."""
        return [name for bpm in self.bpms for name in self.bpm_names(bpm)]

    def params(self, knobs: dict[str, float]) -> np.ndarray:
        """``(n_bpms, per_bpm)`` parameters from ``knobs``; 0 where absent."""
        return np.array(
            [[knobs.get(name, 0.0) for name in self.bpm_names(bpm)] for bpm in self.bpms]
        ).reshape(len(self.bpms), self.per_bpm)

    def offsets(self, params: np.ndarray) -> np.ndarray:
        """``(n_bpms, 2)`` offsets in plane order (x, y) from ``params``; 0 in planes without one."""
        out = np.zeros((len(self.bpms), 2))
        for i, plane in enumerate(self.offset_planes):
            out[:, PLANES.index(plane)] = params[:, self.n_matrix + i]
        return out

    def point_index(self, point_names: list[str]) -> np.ndarray:
        """Index of each observation point's BPM in ``bpms``; -1 for points with no readout."""
        index = {bpm: i for i, bpm in enumerate(self.bpms)}
        return np.array([index.get(name, -1) for name in point_names], dtype=np.int64)


#: No fitted readout.
NO_READOUT = ReadoutLayout()


def readout_matrices(params: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``M = G R(θ)``, ``∂M/∂p`` and ``∂²M/∂p∂q`` (module docstring) per BPM.

    ``params`` is ``(n, k)`` with ``p = (gx, gy)`` or ``(gx, gy, θ)`` (offsets are not passed). Shapes ``(n, 2, 2)``,
    ``(n, k, 2, 2)`` and ``(n, k, k, 2, 2)``.
    """
    n, k = params.shape
    theta = params[:, 2] if k == 3 else np.zeros(n)
    c, s = np.cos(theta), np.sin(theta)
    rot = np.stack([np.stack([c, s], -1), np.stack([-s, c], -1)], -2)
    drot = np.stack([np.stack([-s, c], -1), np.stack([-c, -s], -1)], -2)
    gain = 1.0 + params[:, :2]
    m = gain[:, :, None] * rot
    dm = np.zeros((n, k, 2, 2))
    d2m = np.zeros((n, k, k, 2, 2))
    for plane in range(2):
        dm[:, plane, plane] = rot[:, plane]
    if k == 3:
        dm[:, 2] = gain[:, :, None] * drot
        for plane in range(2):
            d2m[:, plane, 2, plane] = drot[:, plane]
            d2m[:, 2, plane, plane] = drot[:, plane]
        d2m[:, 2, 2] = -m
    return m, dm, d2m


def _bpm_key(name: object) -> str:
    return str(name).strip().strip('"').upper()


def remove_readout_from_tbt(tbt: TbtData, readout: Mapping[str, float]) -> TbtData:
    """``tbt`` with the readout ``(x, y)_read = diag(1 + g) R(theta) (x, y)`` inverted per BPM.

    ``readout`` holds ``bpmgain.<plane>.<BPM>`` and ``bpmroll.<BPM>`` values (upper-case BPM
    names); BPMs without one are untouched. The inversion divides by ``1 + g``, then rotates
    by ``-theta``. Apply it before harmonic analysis: it mixes the planes, so it cannot be
    undone on per-plane spectra.
    """

    def gain(frame, plane):
        return np.array(
            [1 + readout.get(bpm_gain_name(plane, _bpm_key(n)), 0.0) for n in frame.index]
        )

    def matrix(m):
        x, y = m.X.div(gain(m.X, "x"), axis=0), m.Y.div(gain(m.Y, "y"), axis=0)
        theta = np.array([readout.get(bpm_roll_name(_bpm_key(n)), 0.0) for n in x.index])[:, None]
        c, s = np.cos(theta), np.sin(theta)
        return replace(m, X=x * c - y * s, Y=x * s + y * c)

    return replace(tbt, matrices=[matrix(m) for m in tbt.matrices])
