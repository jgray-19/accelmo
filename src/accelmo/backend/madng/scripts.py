"""Paths of the static MAD-NG scripts and the constants the engines share with them.

Python sets MAD-NG globals before a script runs; each script lists the ones it reads in its
header. ``tracking.mad`` and ``second_order.mad`` read ``observables``, ``batch_size``,
``num_batches``, ``batch`` (1-based), ``nbpms``, ``sdir``, ``tracking_range``, ``n_run_turns``,
``track_method``, ``optimise_energy``, ``closure_marker`` and ``knob_names``; the closed-orbit
and optics scripts read ``map_order``, ``optics_columns``, ``orbit_coords``, ``orbit_method``,
``co_key``, ``nbpms`` and ``knob_names``. The scripts set ``da_x0_base`` (knob parameter map), ``da_x0_c`` (maps per
batch and particle), ``x0map`` and ``closed_tbl`` (closed orbit).
"""

from __future__ import annotations

from pathlib import Path

MAD_SCRIPTS_DIR = Path(__file__).absolute().parent / "mad_scripts"

#: The closed-orbit script, its parts joined: one chunk, as they share file-local helpers.
CLOSED_ORBIT_SCRIPT = "\n".join(
    part.read_text() for part in sorted((MAD_SCRIPTS_DIR / "closed_orbit").glob("*.mad"))
)
#: The twiss solve of the optics fits, after the closed-orbit setup and buffers it shares.
TWISS_SCRIPT = MAD_SCRIPTS_DIR / "optics" / "closed_twiss.mad"
OPTICS_SCRIPT = "\n".join(
    path.read_text()
    for path in (
        MAD_SCRIPTS_DIR / "closed_orbit" / "1_setup.mad",
        MAD_SCRIPTS_DIR / "closed_orbit" / "2_orbit_buffers.mad",
        TWISS_SCRIPT,
    )
)
ELEMENT_TABLE = MAD_SCRIPTS_DIR / "element_table.mad"
INSTALL_KNOBS = MAD_SCRIPTS_DIR / "install_knobs.mad"
KNOBS = MAD_SCRIPTS_DIR / "knobs.mad"
OPTIMISE_FOR_TRACKING = MAD_SCRIPTS_DIR / "optimise_for_tracking.mad"
PARTICLE_MAPS = MAD_SCRIPTS_DIR / "particle_maps.mad"
SCALE_GLOBALS = MAD_SCRIPTS_DIR / "scale_globals.mad"
SECOND_ORDER = MAD_SCRIPTS_DIR / "second_order.mad"
SECOND_ORDER_REBUILD = MAD_SCRIPTS_DIR / "second_order_rebuild.mad"
TRACKING = MAD_SCRIPTS_DIR / "tracking.mad"

#: MAD-NG track ``method`` of every tracking script (loss, derivatives, second derivatives).
TRACK_METHOD = 6
TRACKING_OBSERVABLES = ("x", "y", "px", "py")
PYTHON_IN_MAD = "python"
