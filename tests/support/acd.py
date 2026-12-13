"""PSB AC-dipole data."""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

import xtrack as xt

from tests.support.tracks import _load_mad_twiss_for_tracking, strip_inline_flags

if TYPE_CHECKING:
    from pathlib import Path

    from accelmo.backend.madng.session import MadInterface
from pymadng_utils.io.utils import save_knobs
from xtrack_tools.monitors import get_monitor_names_at_pattern, process_tracking_data
from xtrack_tools.tracking import run_tracking

from tests.training.helpers import TRACK_COLUMNS, generate_xsuite_env_with_errors

logger = logging.getLogger(__name__)


PSB_HORIZONTAL_ACD_VOLTAGE = 7.65803463522e-05


PSB_VERTICAL_ACD_VOLTAGE = 4.86557716491e-05


def _generate_acd_track(
    interface_with_beam: MadInterface,
    flattop_turns: int,
    destination: Path,
    dpp_value: float,
    bpm_pattern: str = r"(?i)br3\.bpm.*",
    apply_orbit_correction: bool = True,
    target_qx: float = 0.17,
    target_qy: float = 0.23,
    rel_error: float = 0.02,
    ramp_up_turns: int = 3,
    equal_qfo_pairs: bool = False,
    extra_strengths: dict[str, float] | None = None,
) -> tuple[Path | None, dict[str, float], Path | None]:
    """Generate a parquet file with ACD-style tracking data (pre/post-kick markers)."""
    corrector_file: Path | None = None
    tune_knobs: Path | None = None
    if apply_orbit_correction:
        corrector_file = destination.parent / f"corrector_{destination.stem}.tfs"
    tune_knobs = destination.parent / f"tune_knobs_{destination.stem}.txt"

    env, magnet_strengths, matched_tunes, _ = generate_xsuite_env_with_errors(
        interface_with_beam,
        dpp_value=dpp_value,
        corrector_file=corrector_file,
        perturb_quads=True,
        apply_orbit_correction=apply_orbit_correction,
        target_qx=target_qx,
        target_qy=target_qy,
        rel_error=rel_error,
        equal_qfo_pairs=equal_qfo_pairs,
        extra_strengths=extra_strengths,
    )
    save_knobs(matched_tunes, tune_knobs)

    accelerator = interface_with_beam.accelerator
    acd_elem = accelerator.ac_dipole_name
    acd_after = accelerator.acd_marker_name("after")
    acd_before = accelerator.acd_marker_name("before")

    seq_name = accelerator.seq_name.lower()
    line: xt.Line = env[seq_name]

    mad_twiss = _load_mad_twiss_for_tracking(interface_with_beam, dpp_value)
    tws = line.twiss(method="4d")
    tt = line.get_table()
    s_acd = float(tt["s_center", acd_elem.lower()])
    s_before = s_acd - 1e-9
    s_after = s_acd + 1e-9

    acd_line = line.copy()

    elem_name_lower = acd_elem.lower()
    # The PSB AC dipole loads as a zero-length xsuite Marker, which carries no
    # `length` attribute at all; only the LHC element is a real thin kicker.
    elem_length = float(getattr(acd_line.element_dict[elem_name_lower], "length", 0.0))
    acd_line.env.elements[elem_name_lower + "_drift"] = xt.Drift(length=elem_length)
    acd_line.replace(elem_name_lower, elem_name_lower + "_drift")

    # MAD-X monitor elements load as zero-length Drifts in xsuite; merge_consecutive_drifts
    # would absorb them. Convert BPMs to Markers so they survive the merge.
    bpm_pattern_clean = strip_inline_flags(bpm_pattern)
    for name in list(acd_line.element_names):
        if re.match(rf"(?i:{bpm_pattern_clean})", name):
            acd_line.env.element_dict[name] = xt.Marker()

    acd_line.merge_consecutive_drifts()

    # Insert thin marker at _before (pre-kick observation point)
    acd_line.env.elements[acd_before] = xt.Marker()
    acd_line.insert(acd_line.env.place(acd_before, at=s_before))

    driven_tunes = (
        0.16,
        0.24,
    )  # Choose driven tunes to be close to but distinct from the natural tunes
    qxd_qx = driven_tunes[0] - tws["qx"] % 1
    qyd_qx = driven_tunes[1] - tws["qy"] % 1
    logger.info(f"Qxd/Qx: {qxd_qx}, Qyd/Qx: {qyd_qx}")

    # Ramp the exciter up over a few turns before the flattop. The first physical
    # turn always sees zero kick (the beam starts on the closed orbit) and the pre-kick
    # 'before' marker lags a further turn behind, so these warm-up turns are discarded
    # below; only the fully-driven flattop turns are kept.
    ramp_profile = [
        0,
        ramp_up_turns,
        ramp_up_turns + flattop_turns,
        ramp_up_turns + flattop_turns + 1,
    ]
    acd_line.env.elements[f"{elem_name_lower}h"] = xt.ACDipole(
        plane="x",
        volt=PSB_HORIZONTAL_ACD_VOLTAGE,
        freq=driven_tunes[0],
        lag=0,
        ramp=ramp_profile,
    )
    acd_line.env.elements[f"{elem_name_lower}v"] = xt.ACDipole(
        plane="y",
        volt=PSB_VERTICAL_ACD_VOLTAGE,
        freq=driven_tunes[1],
        lag=0,
        ramp=ramp_profile,
    )
    acd_line.insert(f"{elem_name_lower}v", at=s_acd)
    acd_line.insert(f"{elem_name_lower}h", at=s_acd)

    # Insert thin marker at _after (post-kick observation point, just after the exciter)
    acd_line.env.elements[acd_after] = xt.Marker()
    acd_line.insert(acd_line.env.place(acd_after, at=s_after))

    monitor_pattern = rf"(?i:{bpm_pattern_clean}|{re.escape(acd_before)}|{re.escape(acd_after)})"
    monitor_names = get_monitor_names_at_pattern(acd_line, monitor_pattern)

    start_elem = acd_line.element_names[0].upper()
    co_row = mad_twiss.loc[start_elem] if start_elem in mad_twiss.index else mad_twiss.iloc[0]
    particles: xt.Particles = acd_line.build_particles(
        x=float(co_row["x"]),
        px=float(co_row["px"]),
        y=float(co_row["y"]),
        py=float(co_row["py"]),
        delta=dpp_value,
    )

    monitored_line = run_tracking(
        line=acd_line,
        particles=particles,
        nturns=ramp_up_turns + flattop_turns,
        monitor_names=monitor_names,
    )
    tracking_df = process_tracking_data(
        monitored_line,
        ramp_turns=ramp_up_turns,
        flattop_turns=flattop_turns,
        add_variance_columns=True,
    )
    tracking_df["bunch_number"] = 0
    tracking_df = tracking_df.loc[:, TRACK_COLUMNS].copy()
    tracking_df["name"] = tracking_df["name"].astype(str)

    # process_tracking_data uppercases names; rename ACD markers back to lowercase
    # to match MAD-NG's naming convention (acd_marker_name returns lowercase suffix)
    tracking_df["name"] = tracking_df["name"].replace(
        {
            acd_before.upper(): acd_before,
            acd_after.upper(): acd_after,
        }
    )

    if acd_after not in set(tracking_df["name"]):
        raise ValueError(f"ACD 'after' marker {acd_after!r} missing from tracking output")
    if acd_before not in set(tracking_df["name"]):
        raise ValueError(f"ACD 'before' marker {acd_before!r} missing from tracking output")

    print(f"All BPMs in tracking data: {set(tracking_df['name'])}")

    tracking_df.to_parquet(destination, index=False)
    return corrector_file, magnet_strengths, tune_knobs
