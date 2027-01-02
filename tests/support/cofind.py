"""Closed-orbit worker solves."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from accelmo.backend.madng.engines import read_orbit_only
from accelmo.backend.madng.scripts import CLOSED_ORBIT_SCRIPT, KNOBS, TWISS_SCRIPT

if TYPE_CHECKING:
    from pymadng import MAD

    from accelmo.backend.madng import MadInterface


COORDS = ["x", "px", "y", "py"]


def _send_init(
    iface: MadInterface, knobs: list[str], optics_columns: list[str], delta: float
) -> None:
    """Install the closed-orbit and closed-twiss scripts as the engines do, in one process."""
    mad = iface.mad
    mad["nbpms"] = iface.nbpms
    mad["knob_names"] = knobs
    mad["optics_columns"] = optics_columns
    mad["orbit_coords"] = COORDS
    mad["map_order"] = 2 if optics_columns else 1
    mad["fit_pt"] = False
    mad.send(KNOBS.read_text())
    mad.send(
        "\n".join(
            line
            for line in (CLOSED_ORBIT_SCRIPT + "\n" + TWISS_SCRIPT.read_text()).splitlines()
            if line.strip() and not line.strip().startswith(("--", "!"))
        )
    )
    mad.send(f"x0map.pt:set0({delta:.15e})")


def _solve(mad: MAD, solver: str, n_knobs: int):
    """Run a solver and return (names, orbit (coord -> array), jacobian (coord -> matrix))."""
    mad.send(f"{solver}()")
    assert mad.recv(), f"{solver} failed"
    if solver == "compute_closed_orbit":
        names, orbit, jac = read_orbit_only(mad, len(COORDS), n_knobs)
        return names, dict(zip(COORDS, orbit)), dict(zip(COORDS, jac))
    frame = mad.closed_tbl.to_df(columns=["name", *COORDS])
    n_bpms = len(frame)
    mad.send("send_orbit_jacobian()")
    jacobian = {
        coord: np.asarray(mad.recv(), dtype=float).reshape(n_bpms, n_knobs) for coord in COORDS
    }
    return list(frame["name"]), {c: frame[c].to_numpy() for c in COORDS}, jacobian
