# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); the package is alpha and the API may change in any release.

## [0.0.6] - 2026-12-30

### Added
- `accelmo.correction`: trims that bring an effective model to the design optics (`match_optics`, `OpticsGoals`, `load_correctors`, `Correction.write` for omc3 knob files), with exact derivatives, trim sizes and strength limits. `min_gain` leaves insensitive circuits at exactly zero.
- `accelmo.optics`: `OpticsFitter` fits magnet knobs to omc3 results (`load_omc3_optics`) or MAD-X/xsuite twiss tables (`from_twiss`) with MAD-NG's twiss, alone or in a `JointFitter`: phase, beta, alpha, dispersion, tunes and the parts of f1001 and f1010. `orbit_sigma` (off by default) holds the closed orbit at the initial model's; that biases a fit whose errors move the true orbit (e.g. through bumps). `share_dispersion` shares one dispersion between momenta.
- `run_levenberg_marquardt` and `LevenbergMarquardtOptimiser` take `bounds`.
- `ClosedOrbitFitter(zero_mean_knob_pattern=...)` and `TrackingParameters.zero_mean_knob_pattern` hold the mean error over the magnets of the matching knobs at 0.
- `LHC.corrector_files()`: omc3's corrector lists of the beam.

### Changed
- `start_bpms` takes one start solve per point: an accepted point applies it, trials are compared with the loss there, and the gradient includes it. A fit does not report convergence while the start step is significant (`docs/start_chain_rule.md`).
- `LMProblem.on_accept` may replace `point.loss`, and `LevenbergMarquardtOptimiser` gains `rebase` and takes `pending` (`LMPoint.pending`); `JointFitter` passes accepted points to its members' `on_accept`.
- `CalibratedClosedOrbitFitter` is gone: `ClosedOrbitFitter` fits BPM gains with `sigma_bpm` and corrector gains with `sigma_corrector` (both off by default; `sigma_corrector` replaces `fit_corrector_gains`), and `calibration_result` is `FitResult.extra`. Gains and knobs are solved in one dense Levenberg-Marquardt system, so damping now acts on the BPM gains too and `posterior_normal` covers every parameter.
- A closed-orbit worker leaves its normal matrix in shared memory instead of sending it through the pipe, and simple Gaussian priors are added without forming their Jacobian.
- BPM offset priors have a width per plane: `ClosedOrbitFitter(sigma_bpm_offset={"x": ..., "y": ...})` (replaces `bpm_offset_planes`) and `TrackingParameters.bpm_offset_sigma`.
- The natural-tune prior of multi-turn fits takes about 1 s per evaluation instead of 80 s for 1200 LHC knobs: `RingTunes` joins second-order maps of ring sectors. Same tunes and derivatives.
- The natural-tune prior also covers bend, quadrupole offset (`.dk0l`, `.dx`, `.dy`) knobs and uses the momentum of the file closest to 0.
- A fitted `pt` in closed-orbit fits has an exact derivative (no forward difference).
- The zero-mean knob prior is weighted by magnets and near exact (`KNOB_MEAN_SIGMA`).
- `closed_twiss_series` and the optics observables of `ClosedOrbitFitter` are gone: use `OpticsFitter`, jointly with `ClosedOrbitFitter` for measured orbits. `ClosedOrbitEngine` solves orbits only; the twiss solve is `OpticsEngine`. `END_MARKER` is in `accelmo.backend.protocol`.

### Fixed
- Optics phase residuals are wrapped to the nearest turn: a close BPM pair measured on the other side of 0 gave a residual of 1.
- A step of a multi-turn fit on which the closed orbit is lost is rejected; the natural-tune prior raised a `ValueError`.

## [0.0.5] - 2026-12-18

### Changed
- Require `pymadng-utils>=0.0.6` and `xsuite>=0.72.0` (xtrack TPSA API: `truncation_order`, `evaluate_jacobian`, `KnobParameters(line, descriptor)`).
- The xtrack `TrackingEngine` resets one `ParticlesTpsa` per start instead of building a new one for every track.
- `MadInterface` no longer applies `quadrupole_fringe` and `dipole_fshift` itself.

## [0.0.4] - 2026-12-17

### Added
- Calibrated closed-orbit fits: `bpm_offset_planes` and `sigma_bpm_offset` fit one BPM offset per BPM in each given plane (absolute orbit planes only); `zero_mean_knob_pattern` holds the mean of the matching magnet knobs at 0.
- Series knobs: `Accelerator.series_knobs()` returns `SeriesKnob(element, attribute, tag)`; the knob `<element>.<suffix>@<tag>` acts only in series whose `working_point` sets `gate_<tag>` to 1. `ClosedOrbitSeries` takes `working_point`.
- `Accelerator.expand_knobs`, `expand_covariance` and `group_elements`: shared-knob results and covariances are expanded to physical knobs for any accelerator.
- PSB option `group_triplets_by_cell`: one gradient error `BR.QCELL<c>.dk1l` per cell, added to QFO<c>1/2 and QDE<c>.
- Accelerator option `dipole_mult_fringe` (hard-edge multipole fringe of the dipoles, both codes).
- xtrack backend: corrector-gain fits (`extra_knobs`, gain columns by central differences), bends with a normal gradient, `kill_ent_fringe` / `kill_exi_fringe` of the MAD-X sequence, and `$` in MAD-X element names.
- `analysis.analyse_correlations` classifies `corrgain.*` knobs.

### Changed
- Shared-knob `sign` is now `weight` (`KnobGroupRule.weight`, `KnobMember.weight`, MAD-NG `knob_weight`) and is allowed for every attribute, not only `tilt` and `dy`.
- `differential_cell_tilt` and `differential_cell_dy` no longer need `group_quadrupoles_by_cell`.
- A fitted `pt` in a closed-orbit fit is a common shift of every measurement's `pt`, also with corrector-gain knobs; its Jacobian column follows the magnet knobs and precedes the gain columns. It needs absolute planes only.
- xtrack bend edges are `dipole-only`; the multipole edge is set on gradient bends only with `dipole_mult_fringe`.
- `xsuite>=0.71.1` is in the `xtrack` dependency group.

## [0.0.3] - 2026-12-13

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
