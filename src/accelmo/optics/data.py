"""Measured optics as frames of an optics fit: omc3 folders and MAD-X or xsuite twiss tables.

A frame is indexed by BPM. It holds ``BETX``, ``ALFX``, ``DX``, ... with ``ERR<name>``; the phase
advance ``PHASEX`` (turns) from the row's BPM to the BPM ``NAME2X``, with ``ERRPHASEX``; the same
for y; the tunes ``Q1``, ``Q2`` and coupling ``F1001R``, ... A BPM without a value has NaN there.

The closed twiss is the free periodic solution, so optics measured with an AC dipole must be
compensated. omc3 compensates phase and beta with ``compensation="equation"``, but writes the *driven*
f1001 and f1010 then: fit coupling to free oscillations only.

omc3 gives f1001 and f1010 of several files with different drive phases an arbitrary common phase:
measure coupling from one file, or from files with one kick phase.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import tfs

if TYPE_CHECKING:
    from collections.abc import Mapping

logger = logging.getLogger(__name__)

PLANES = ("X", "Y")
RDTS = ("F1001", "F1010")
BETA_SOURCES = ("phase", "amplitude")
TWISS_CODES = ("madx", "xsuite")
XSUITE_TUNES = {"q1": "qx", "q2": "qy"}
#: Family -> twiss column (``mu`` and ``q``: the plane).
TWISS_FAMILIES = {
    "betx": "betx",
    "bety": "bety",
    "alfx": "alfx",
    "alfy": "alfy",
    "dx": "dx",
    "dy": "dy",
    "dpx": "dpx",
    "dpy": "dpy",
    "mu1": "x",
    "mu2": "y",
    "q1": "q1",
    "q2": "q2",
}
#: omc3 writes no tune error; this one is of the order of the spread between LHC files, in turns.
TUNE_ERROR = 1e-4
#: Change of sign from the measured beam to the one tracked the other way (x and s are reversed). f1001 and f1010 become their conjugates.
REVERSED_SIGN = ("ALFX", "ALFY", "X", "DX", "DPY", "F1001I", "F1010I")
DRIVEN_RDTS = "equation"


def load_omc3_optics(
    optics_dir: Path,
    *,
    beta_source: str = "phase",
    reverse: bool = False,
    tune_error: float = TUNE_ERROR,
    error_floor: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """The omc3 results in ``optics_dir`` as a frame for :class:`~accelmo.optics.OpticsFitter`.

    Args:
        beta_source: ``phase`` (free of BPM gains) or ``amplitude``. Alpha is always from phase.
        reverse: The model tracks against omc3's BPM order (LHC beam 2 as beam 4).
        tune_error: Error of both tunes.
        error_floor: Systematic error per value column (``{"BETX": 0.5, "F1001R": 1e-3}``), added in
            quadrature; ``PHASEX`` and ``PHASEY`` are per BPM-to-BPM advance (turns). A family omc3
            gives no errors (one file) needs one to be fitted, and its phase errors from one file are
            too small (4 times in simulated LHC data): choose a floor that brings chi² to one per point.
    """
    if beta_source not in BETA_SOURCES:
        raise ValueError(f"beta_source must be one of {BETA_SOURCES}, got {beta_source!r}")
    optics_dir = Path(optics_dir)
    columns: dict[str, pd.Series] = {}
    tunes: dict[str, float] = {}
    for plane in PLANES:
        phase = _read(optics_dir, f"phase_{plane.lower()}")
        if phase is not None:
            columns |= _phase_pairs(phase, plane, reverse=reverse)
            tunes |= {f"Q{n}": float(phase.headers[f"Q{n}"]) % 1 for n in (1, 2)}
        for table, value in (
            (f"beta_{beta_source}", f"BET{plane}"),
            ("beta_phase", f"ALF{plane}"),
            ("orbit", plane),
            ("dispersion", f"D{plane}"),
            ("dispersion", f"DP{plane}"),
        ):
            columns |= _value_and_error(_read(optics_dir, f"{table}_{plane.lower()}"), value, value)
    for rdt in RDTS:
        table = _read(optics_dir, rdt.lower())
        if table is not None and table.headers.get("Compensation") == DRIVEN_RDTS:
            logger.warning("%s: %s is the driven one, not to be fitted", optics_dir, rdt.lower())
        for part, value in (("R", "REAL"), ("I", "IMAG")):
            columns |= _value_and_error(table, value, f"{rdt}{part}")
    if not columns:
        raise FileNotFoundError(f"No omc3 optics tables in {optics_dir}")

    frame = pd.DataFrame(columns)
    for name, tune in tunes.items():
        frame[name], frame[f"ERR{name}"] = tune, tune_error
    if reverse:
        flipped = [name for name in REVERSED_SIGN if name in frame]
        frame[flipped] *= -1
    for name, floor in (error_floor or {}).items():
        frame[f"ERR{name}"] = np.hypot(frame[f"ERR{name}"], floor)
    logger.info("Loaded %d BPMs of measured optics from %s", len(frame), optics_dir)
    return frame


def from_twiss(
    table: pd.DataFrame,
    code: str,
    sigmas: Mapping[str, float],
    *,
    beta0: float | None = None,
    reverse: bool = False,
) -> pd.DataFrame:
    """A MAD-X or xsuite twiss table of the BPMs as a frame; only the families of ``sigmas`` are fitted.

    Args:
        table: One row per BPM in ring order, indexed by name or with a ``NAME``/``name`` column.
        code: ``madx`` or ``xsuite``.
        sigmas: 1-sigma per family: ``betx``, ``bety`` relative; ``mu1``, ``mu2`` (turns per
            BPM-to-BPM advance), ``q1``, ``q2`` (turns), ``alfx``, ``alfy``, ``dx``, ``dy``, ``dpx``,
            ``dpy`` absolute.
        beta0: Needed for ``xsuite``, whose dispersion is per delta: ``dx/beta0`` is MAD's ``d/dpt``.
        reverse: As in :func:`load_omc3_optics`.
    """
    if code not in TWISS_CODES:
        raise ValueError(f"code must be one of {TWISS_CODES}, got {code!r}")
    if code == "xsuite" and beta0 is None:
        raise ValueError("An xsuite table needs beta0")
    if unknown := set(sigmas) - set(TWISS_FAMILIES):
        raise ValueError(f"Unknown families {sorted(unknown)}; known: {sorted(TWISS_FAMILIES)}")
    data = table.rename(columns=str.lower)
    names = data["name"] if "name" in data else data.index.to_series()
    data.index = pd.Index(names.astype(str).str.upper(), name="NAME")
    order = slice(None, None, -1) if reverse else slice(None)
    columns: dict[str, pd.Series] = {}
    for family, sigma in sigmas.items():
        column = TWISS_FAMILIES[family]
        if family in ("q1", "q2"):
            value = _twiss_tune(table, family if code == "madx" else XSUITE_TUNES[family])
            columns[column.upper()] = pd.Series(value % 1, data.index)
            columns[f"ERR{column.upper()}"] = pd.Series(sigma, data.index)
        elif family in ("mu1", "mu2"):
            mu = data[f"mu{column}"].to_numpy(float)[order]
            bpms = data.index[order]
            pairs = {
                f"PHASE{column.upper()}": np.mod((-1 if reverse else 1) * np.diff(mu), 1.0),
                f"ERRPHASE{column.upper()}": sigma,
                f"NAME2{column.upper()}": bpms[1:],
            }
            columns |= dict(pd.DataFrame(pairs, index=bpms[:-1]).items())
        else:
            value = data[column].astype(float)
            if code == "xsuite" and column in ("dx", "dy", "dpx", "dpy"):
                value = value / beta0
            error = sigma * value.abs() if family in ("betx", "bety") else sigma
            columns[column.upper()] = value
            columns[f"ERR{column.upper()}"] = pd.Series(error, data.index)
    frame = pd.DataFrame(columns)
    if reverse:
        flipped = [name for name in REVERSED_SIGN if name in frame]
        frame[flipped] *= -1
    frame.attrs["observables"] = tuple(sigmas)
    return frame


def _twiss_tune(table: pd.DataFrame, name: str) -> float:
    """The tune ``name`` from a table's headers or attributes."""
    for source in (getattr(table, "headers", {}), table.attrs):
        for key, value in source.items():
            if key.lower() == name:
                return float(value)
    raise ValueError(f"The twiss table has no tune {name} in its headers or attrs")


def share_dispersion(
    frames: Mapping[float, pd.DataFrame], dispersion: pd.DataFrame
) -> dict[float, pd.DataFrame]:
    """``frames`` (one per momentum) with the one ``dispersion`` measured over all of them.

    It enters the chi² once per frame, so its errors grow by ``sqrt(n)``: ``n`` copies then weigh as
    much as the one measurement. Only the BPMs of both are kept.
    """
    replication = float(np.sqrt(len(frames)))
    shared = {}
    for pt, frame in frames.items():
        bpms = frame.index.intersection(dispersion.index)
        shared[pt] = frame.loc[bpms].copy()
        for name in ("DX", "DY"):
            shared[pt][name] = dispersion.loc[bpms, name]
            shared[pt][f"ERR{name}"] = dispersion.loc[bpms, f"ERR{name}"] * replication
    return shared


def _read(optics_dir: Path, name: str) -> tfs.TfsDataFrame | None:
    path = optics_dir / f"{name}.tfs"
    return tfs.read(path, index="NAME") if path.exists() else None


def _value_and_error(table: pd.DataFrame | None, source: str, name: str) -> dict[str, pd.Series]:
    if table is None or source not in table:
        return {}
    error = f"ERR{source}"  # omc3 writes none for DPX and DPY
    return {name: table[source]} | ({f"ERR{name}": table[error]} if error in table else {})


def _phase_pairs(table: pd.DataFrame, plane: str, *, reverse: bool) -> dict[str, pd.Series]:
    """Advance of every BPM pair of omc3's table, from each BPM to the next in the model's order."""
    if table["NAME2"].iloc[-1] == table.index[0]:  # a closed ring: omc3's last step leads back
        table = table.iloc[:-1]
    first, second = table.index.to_numpy(), table["NAME2"].to_numpy()
    if reverse:
        first, second = second, first
    index = pd.Index(first, name="NAME")
    return {
        f"PHASE{plane}": pd.Series(table[f"PHASE{plane}"].to_numpy(float), index),
        f"ERRPHASE{plane}": pd.Series(table[f"ERRPHASE{plane}"].to_numpy(float), index),
        f"NAME2{plane}": pd.Series(second, index),
    }
