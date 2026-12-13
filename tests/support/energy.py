"""Energy-only arc-by-arc cases."""

from __future__ import annotations

from typing import TYPE_CHECKING

from accelmo.config import OptimiserConfig, TrackingDataConfig, WorkerRuntime
from accelmo.fitting.config import OutputConfig, SequenceConfig
from accelmo.machine.machine_state import merge_machine_states
from accelmo.tracking.config.helpers import single_measurement_config
from accelmo.tracking.fitter import FitterOptions, TrackingFitter
from accelmo.tracking.plans import ArcByArcTrackingPlan

if TYPE_CHECKING:
    from pathlib import Path

    from accelmo.backend.madng.session import MadInterface
from tests.support.tracks import _generate_nonoise_track

DPP_VALUE = 1.25e-4


FLATTOP_TURNS = 256


ENERGY_RUNTIME = WorkerRuntime(num_workers=3)


def _make_tracking_data_energy(optimise_momenta: bool = True) -> TrackingDataConfig:
    return TrackingDataConfig(num_batches=2, optimise_momenta=optimise_momenta)


def _build_energy_optimisation_case(
    *,
    tmp_path: Path,
    loaded_interface: MadInterface,
    tracking_data: TrackingDataConfig,
    optimiser_config: OptimiserConfig,
    bpm_start_points: list[str],
    bpm_end_points: list[str],
    magnet_range: str,
    mad_log_name: str,
    bpm_pattern: str = "bpm.*[^k]",
    apply_orbit_correction: bool = True,
    target_qx: float = 0.28,
    target_qy: float = 0.31,
    dpp_value: float = DPP_VALUE,
    flattop_turns: int = FLATTOP_TURNS,
) -> tuple[TrackingFitter, dict[str, float]]:
    """Build one energy optimisation controller and its true internal knob values."""
    off_dpp_path = tmp_path / "track_off_dpp.parquet"
    corrector_file, _, tune_knobs = _generate_nonoise_track(
        loaded_interface,
        flattop_turns,
        off_dpp_path,
        dpp_value,
        bpm_pattern=bpm_pattern,
        apply_orbit_correction=apply_orbit_correction,
        target_qx=target_qx,
        target_qy=target_qy,
    )

    sequence_config = SequenceConfig(magnet_range=magnet_range)
    measurement_config = single_measurement_config(
        off_dpp_path, machine_state=merge_machine_states(corrector_file, tune_knobs)
    )

    accel = loaded_interface.accelerator.copy_with(optimise_energy=True)
    output_config = OutputConfig(
        engine_logfile=tmp_path / mad_log_name,
        write_run_log=False,
    )
    ctrl = TrackingFitter(
        ArcByArcTrackingPlan(
            bpm_start_points,
            bpm_end_points,
        ),
        accelerator=accel,
        solver=optimiser_config,
        runtime=ENERGY_RUNTIME,
        tracking_data=tracking_data,
        sequence_config=sequence_config,
        measurement_config=measurement_config,
        options=FitterOptions(
            output_config=output_config,
        ),
    )
    true_knobs = {"pt": loaded_interface.accelerator.dp2pt(dpp_value)}
    return ctrl, true_knobs


def _run_energy_optimisation_case(
    *,
    tmp_path: Path,
    loaded_interface: MadInterface,
    tracking_data: TrackingDataConfig,
    optimiser_config: OptimiserConfig,
    bpm_start_points: list[str],
    bpm_end_points: list[str],
    magnet_range: str,
    mad_log_name: str,
    bpm_pattern: str = "bpm.*[^k]",
    apply_orbit_correction: bool = True,
    target_qx: float = 0.28,
    target_qy: float = 0.31,
    dpp_value: float = DPP_VALUE,
) -> tuple[dict[str, float], dict[str, float]]:
    """Run one energy optimisation scenario and return estimate/uncertainty dictionaries."""
    ctrl, _true_knobs = _build_energy_optimisation_case(
        tmp_path=tmp_path,
        loaded_interface=loaded_interface,
        tracking_data=tracking_data,
        optimiser_config=optimiser_config,
        bpm_start_points=bpm_start_points,
        bpm_end_points=bpm_end_points,
        magnet_range=magnet_range,
        mad_log_name=mad_log_name,
        bpm_pattern=bpm_pattern,
        apply_orbit_correction=apply_orbit_correction,
        target_qx=target_qx,
        target_qy=target_qy,
        dpp_value=dpp_value,
    )
    return ctrl.run()
