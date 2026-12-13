# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); the package is alpha and the API may change in any release.

## [0.0.3]

### Added
- `analysis.analyse_correlations` and `plot_correlations`: tie factors, correlated pairs and tightest and loosest knob combinations of a fit's covariance.
- BPM rolls as fit parameters in tracking and POCO fits (`bpm_roll_sigma`, `zero_mean_roll`).
- `mixed` backend: MAD-NG for derivatives, plain xtrack for the loss-only trial points of tracking fits.
- `joint.JointFitter`: one Levenberg-Marquardt fit over several fitters.
- Tracking options `validation_files`, `equal_kicks`, `hold_kick_scale`, `held_knobs` and `zero_mean_gain_sigma`.
- AC-kicker (`acd`) fits and quadrupole tilts for the LHC.
- PSB options `group_bends_by_cell` and `differential_cell_dy`.
- Accelerator options `quadrupole_fringe` (on by default for PSB) and `dipole_fshift`.
- A tracking trial point that fails in MAD-NG is rejected, and a dead MAD-NG process is restarted.

### Changed
- MAD-NG engines make the sequence static; `ClosedOrbitEngine` takes `live_variables` and `set_vars` refuses other names.
- `ACDSinusoidFitter` and `ACDSinusoidTrackingPlan` are now `ACDMultiTurnFitter` and `ACDMultiTurnTrackingPlan`.
- Tracking plans are imported from `tracking` (module `tracking.plans`), no longer from `tracking.config`.
- `fitting.bpm_gains` is now `fitting.bpm_readout`; `backend.madng.interface` is now `backend.madng.session`.
- `bpm_gain_zero_mean_planes` is now `zero_mean_gain_planes`; `mad_logfile` is now `engine_logfile`.
- The longitudinal-misalignment attribute `ds` is now `dz`.
- `TrackingDataConfig.optimise_momenta` defaults to `False`.
- `WorkerRuntime.logging_level` defaults to `INFO`.
- Require `pymadng-utils>=0.0.5`; MAD-NG 1.2.0 is supported.

### Removed
- Zero-field magnet removal (MAD-NG and xtrack): it removed magnets that a later machine state switches on.
- The Newton loops of the MAD-NG and xtrack closed-orbit solves.
- `backend.madng.accelerator_hooks`.
- `Accelerator.get_bend_lengths` and `Accelerator.normalise_true_strengths`.

## [0.0.2] - 2026-11-26

### Added
- Terminal fit dashboard (`FitDashboard`).
- `accelmo.logs.configure_logging`; per-worker log files.
- Uncertainties from the true Hessian (MAD-NG order-2 TPSA), recorded in run logs and `FitResult`.

### Changed
- The uncertainty stage defaults to the true Hessian (`uncertainty_hessian="true"`).
- Faster closed-orbit fits with MAD-NG and xtrack.
- Require `rich`.

### Fixed
- True-Hessian normal matrix with `fit_start_coords`.
- Knob values, `pt` and (kick, gain) pairs are sent to MAD-NG as binary, without rounding.
- Unknown Hessian names are rejected; the memory preflight counts magnet knobs only.

## [0.0.1] - 2026-11-23

First alpha release.
