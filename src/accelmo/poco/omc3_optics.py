"""omc3 optics results as the measurement frame of a closed-twiss fit.

:func:`load_omc3_optics` reads what an omc3 output folder holds (phase, beta, alpha, orbit, dispersion,
coupling, tunes, with their errors) into one frame indexed by BPM, with the columns of
:data:`~accelmo.poco.fitter.MEASUREMENT_COLUMNS`. It works for any machine: a table that is missing
gives no columns, a BPM missing from a table (or read in one plane only) gives NaN there and is left
out of that observable.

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
    """The omc3 results in ``optics_dir`` as a frame for :func:`~accelmo.poco.closed_twiss_series`.

    Args:
        beta_source: ``phase`` (free of BPM gains) or ``amplitude``. Alpha is always from phase.
        reverse: The model tracks against omc3's BPM order (LHC beam 2 as beam 4).
        tune_error: Error of both tunes.
        error_floor: Systematic error per value column (``{"BETX": 0.5, "F1001R": 1e-3}``), added in
            quadrature; ``MUX`` and ``MUY`` are per BPM-to-BPM advance (turns). A family omc3 gives
            no errors (one file) needs one to be fitted, and its phase errors from one file are too
            small (4 times in simulated LHC data): choose a floor that brings chi² to one per point.
    """
    if beta_source not in BETA_SOURCES:
        raise ValueError(f"beta_source must be one of {BETA_SOURCES}, got {beta_source!r}")
    optics_dir = Path(optics_dir)
    floors = dict(error_floor or {})
    columns: dict[str, pd.Series] = {}
    tunes: dict[str, float] = {}
    for number, plane in enumerate(PLANES, start=1):
        phase = _read(optics_dir, f"phase_{plane.lower()}")
        if phase is not None:
            mu, variance = _cumulative_phase(
                phase, plane, reverse=reverse, floor=floors.pop(f"MU{plane}", 0.0)
            )
            columns |= {f"MU{plane}": mu, f"mu{number}_var": variance}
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
    for name, floor in floors.items():
        frame[f"ERR{name}"] = np.hypot(frame[f"ERR{name}"], floor)
    logger.info("Loaded %d BPMs of measured optics from %s", len(frame), optics_dir)
    return frame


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


def _cumulative_phase(
    table: pd.DataFrame, plane: str, *, reverse: bool, floor: float
) -> tuple[pd.Series, pd.Series]:
    """Phase and its variance summed along the measured BPM chain, from its first BPM (turns)."""
    names = [*table.index, table["NAME2"].iloc[-1]]
    if list(table["NAME2"]) != names[1:]:
        raise ValueError(f"The phase table of plane {plane} is not one chain of neighbouring BPMs")
    steps = table[f"PHASE{plane}"].to_numpy(float)
    variances = table[f"ERRPHASE{plane}"].to_numpy(float) ** 2 + floor**2
    if not np.all(np.isfinite(steps) & np.isfinite(variances)):
        raise ValueError(f"The phase table of plane {plane} has NaN advances or errors")
    if names[-1] == names[0]:  # a closed ring: the last step leads back to the first BPM
        names, steps, variances = names[:-1], steps[:-1], variances[:-1]
    if reverse:
        names, steps, variances = names[::-1], steps[::-1], variances[::-1]
    return tuple(
        pd.Series(np.concatenate([[0.0], np.cumsum(values)]), index=names)
        for values in (steps, variances)
    )
