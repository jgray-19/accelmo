# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); the package is alpha and the API may change in any release.

## [0.0.3]

### Added
- `analysis.analyse_correlations` and `plot_correlations`: tie factors, correlated pairs and tightest and loosest knob combinations of a fit's covariance.
- Tracking fits fill `FitResult.covariance` and `fit_knobs`.
- BPM rolls as fit parameters in tracking and POCO fits (`bpm_roll_sigma`, `zero_mean_roll`).
- `mixed` backend: MAD-NG for derivatives, plain xtrack for the loss-only trial points of tracking fits.
- `joint.JointFitter`: one Levenberg-Marquardt fit over several fitters.
- Tracking options `kick_groups` (one shared AC-kick amplitude per group and plane), `held_knobs` and `zero_mean_gain_sigma`.
- AC-kicker (`acd`) fits and quadrupole tilts for the LHC.
- PSB options `group_bends_by_cell` and `differential_cell_dy`.
- Accelerator options `quadrupole_fringe` (on by default for PSB) and `dipole_fshift`.
- A tracking trial point that fails in MAD-NG is rejected, and a dead MAD-NG process is restarted.

### Changed
- MAD-NG engines make the sequence static; `ClosedOrbitEngine` takes `live_variables` and `set_vars` refuses other names.
- `ArcByArcFitter`, `ACDMarkerFitter`, `KickerFitter` and `ACDSinusoidFitter` are removed: use `TrackingFitter(plan, ...)` with `ArcByArcTrackingPlan`, `ACDArcByArcTrackingPlan`, `ACDTrackingPlan`, `KickerTrackingPlan` or `ACDMultiTurnTrackingPlan` (was `ACDSinusoidTrackingPlan`).
- The arc-by-arc plans take `bpm_start_points`, `bpm_end_points` and `use_fixed_bpm` (default `True`); the fitter no longer does.
- The LM `loss_callback` receives the training loss and gradient norm per weighted point, as the SGD one does.
- Tracking plans are imported from `tracking` (module `tracking.plans`), no longer from `tracking.config`.
- `fitting.bpm_gains` is now `fitting.bpm_readout`; `backend.madng.interface` is now `backend.madng.session`.
- `bpm_gain_zero_mean_planes` is now `zero_mean_gain_planes`; `mad_logfile` is now `engine_logfile`.
- The longitudinal-misalignment attribute `ds` is now `dz`.
- `TrackingDataConfig.optimise_momenta` defaults to `False`.
- `WorkerRuntime.logging_level` defaults to `INFO`.
- `WorkerRuntime.num_workers` is optional and limits how many workers compute at once; it no longer has to cover one worker per file.
- `TrackingDataConfig.validation_fraction` is the fraction of files of each machine setting held out, not a fraction of turns. A setting with one file has no validation.
- Require `pymadng-utils>=0.0.5`; MAD-NG 1.2.0 is supported.
- `CalibratedClosedOrbitFitter` holds zero-mean BPM gains and rolls with a `ZERO_MEAN_SIGMA` prior, as a joint fit does, not as a hard constraint.

### Fixed
- `TrackingFitter.recompute_uncertainties` keeps the BPM gains and rolls it is given, and includes the priors on a fitter that has not run.
- An interrupted LM fit (Ctrl-C) returns the last accepted knobs (and gains), not the starting ones.
- Closed-orbit series observing different BPMs or planes no longer share a worker.
- `CalibratedClosedOrbitFitter` passes `b2_errors` to the model and limits its sum threads to the worker limit.
- LM tracking fits report each accepted iteration to `loss_callback`.
- A tracking fit interrupted before its first SGD epoch, or before the solver of a repeated run, returns its starting knobs.
- A second `run()` of a fitter starts afresh: no optimiser state, best point, diagnostics, covariance or gains carry over.
- LM closed-orbit and closed-twiss fits keep to `num_workers` when different BPM sets need more processes.
- A short measurement file could get no training batch beside a much longer one.
- A second `run()` of a fitter writes its worker logs in its own run log, not the first one's.
- Starting more worker processes than MAD-NG pipes allow raises a clear error instead of failing in `select()`.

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
