"""Worker losses and truth errors of a fitter."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
from xtrack_tools.coordinates import create_initial_conditions

if TYPE_CHECKING:
    from pathlib import Path

    from accelmo.backend.madng.session import MadInterface
    from accelmo.tracking.fitter import TrackingFitter


def relative_truth_errors(
    estimate: dict[str, float],
    truth: dict[str, float],
    start: dict[str, float],
    skip: set[str] = frozenset(),
) -> tuple[float, float]:
    """Worst ``|est - true| / |true|`` and worst ``|est - true| / |start - true|`` over the fitted knobs."""
    names = [k for k in estimate if k not in skip]
    error = {k: abs(estimate[k] - truth[k]) for k in names}
    rel_error = max(error[k] / abs(truth[k]) for k in names)
    rel_improvement = max(error[k] / abs(start[k] - truth[k]) for k in names)
    return rel_error, rel_improvement


def evaluate_controller_worker_loss(
    ctrl: TrackingFitter,
    knobs: dict[str, float],
    *,
    enable_validation: bool | None = None,
) -> float:
    """Training chi² per weighted point at one knob setting."""
    return evaluate_controller_worker_losses(
        ctrl,
        [knobs],
        enable_validation=enable_validation,
    )[0]


def evaluate_controller_worker_losses(
    ctrl: TrackingFitter,
    knobs_list: list[dict[str, float]],
    *,
    enable_validation: bool | None = None,
) -> list[float]:
    """Training chi² per weighted point for several knob settings, from one worker startup."""
    session = ctrl.start_session(enable_validation=enable_validation)
    try:
        losses = []
        for knobs in knobs_list:
            losses.append(sum(session.training_losses(knobs)) / session.n_training_points)
    finally:
        session.terminate()
    return losses


def run_madng_tracking(
    interface: MadInterface,
    flattop_turns: int,
    action_list: list[float],
    angle_list: list[float],
    use_diagonal_kicks: bool,
    start_marker: str | None,
    destination: Path,
):
    if isinstance(start_marker, str):
        interface.cycle_sequence(start_marker)
        interface.observe_elements([start_marker])

    tws = interface.run_twiss(observe=0)
    tws = tws[tws["s"] == 0]
    if isinstance(start_marker, str):
        interface.unobserve_elements([start_marker])
    else:
        start_marker = tws.index[0]
    if len(action_list) > 1:
        raise ValueError("Currently only supports single particle tracking for MAD-NG")
    coords = create_initial_conditions(
        action=action_list[0],
        angle=angle_list[0],
        twiss_data=tws,
        kick_plane="xy",
        starting_bpm=start_marker,
    )
    coords = {k: float(v) for k, v in coords.items()}
    interface.observe_bpms()
    interface.mad["trk", "flw"] = interface.mad.track(
        sequence="loaded_sequence", X0=coords, nturn=flattop_turns
    )
    df = pd.DataFrame(interface.mad.trk.to_df())
    # add variance columns
    df["var_x"] = (1e-4) ** 2
    df["var_y"] = (1e-4) ** 2
    df["var_px"] = (1e-6) ** 2
    df["var_py"] = (1e-6) ** 2
    df["bunch_number"] = 0
    df.to_parquet(destination, index=False)
