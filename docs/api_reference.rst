API Reference
=============

The reference covers every module of the ``accelmo`` package. Measurement and campaign
workflows are maintained in separate repositories.


Primary Entry Points
--------------------

.. autosummary::
   :nosignatures:

   accelmo.machine.accelerators.base.Accelerator
   accelmo.machine.accelerators.lhc.LHC
   accelmo.machine.accelerators.psb.PSB
   accelmo.machine.accelerators.sps.SPS
   accelmo.machine.accelerators.fcc.FCC
   accelmo.config.OptimiserConfig
   accelmo.config.WorkerRuntime
   accelmo.config.TrackingDataConfig
   accelmo.config.TrackingParameters
   accelmo.tracking.fitter.TrackingFitter
   accelmo.tracking.plans.TrackingPlan
   accelmo.tracking.plans.ArcByArcTrackingPlan
   accelmo.tracking.plans.ACDArcByArcTrackingPlan
   accelmo.tracking.plans.ACDTrackingPlan
   accelmo.tracking.plans.KickerTrackingPlan
   accelmo.tracking.plans.ACDMultiTurnTrackingPlan
   accelmo.tracking.fitter.FitterOptions
   accelmo.tracking.fitter.tracking_lm_config
   accelmo.tracking.config.models.MeasurementConfig
   accelmo.fitting.config.SequenceConfig
   accelmo.fitting.config.OutputConfig
   accelmo.fitting.results.FitResult
   accelmo.poco.closed_orbit.ClosedOrbitFitter
   accelmo.poco.closed_orbit.ClosedOrbitSeries
   accelmo.optics.fitter.OpticsFitter
   accelmo.joint.JointFitter
   accelmo.optimisers.levenberg_marquardt.LevenbergMarquardtConfig


Accelerators And Configuration
------------------------------

.. autosummary::
   :toctree: _autosummary

   accelmo.machine
   accelmo.machine.accelerators
   accelmo.machine.accelerators.base
   accelmo.machine.accelerators.lhc
   accelmo.machine.accelerators.psb
   accelmo.machine.accelerators.sps
   accelmo.machine.accelerators.fcc
   accelmo.machine.accelerators.magnet_grouping
   accelmo.machine.accelerators.selection
   accelmo.machine.patterns
   accelmo.machine.machine_state
   accelmo.machine.knobs
   accelmo.machine.b2_errors
   accelmo.machine.knob_names
   accelmo.config


Backends
--------

The engine protocols are specified in :doc:`backends`.

.. autosummary::
   :toctree: _autosummary

   accelmo.backend
   accelmo.backend.protocol
   accelmo.backend.madng
   accelmo.backend.madng.session
   accelmo.backend.madng.sequence_edits
   accelmo.backend.madng.engines
   accelmo.backend.madng.machine_state
   accelmo.backend.madng.scripts
   accelmo.backend.xtrack
   accelmo.backend.xtrack.engines
   accelmo.backend.xtrack.model
   accelmo.backend.xtrack.sequence
   accelmo.backend.xtrack.ac_kickers


Closed-Orbit Fitting (POCO)
---------------------------

.. autosummary::
   :toctree: _autosummary

   accelmo.poco
   accelmo.poco.closed_orbit
   accelmo.poco.fitter
   accelmo.poco.calibration
   accelmo.poco.workers
   accelmo.poco.workers.closed_orbit
   accelmo.poco.workers.orbit_residuals
   accelmo.optics
   accelmo.optics.data
   accelmo.optics.fitter
   accelmo.correction
   accelmo.correction.correctors
   accelmo.correction.goals
   accelmo.correction.match
   accelmo.momentum_reference


Tracking Fits
-------------

.. autosummary::
   :toctree: _autosummary

   accelmo.tracking
   accelmo.tracking.fitter
   accelmo.tracking.lm_problem
   accelmo.tracking.session
   accelmo.tracking.ranges
   accelmo.tracking.data_manager
   accelmo.tracking.worker
   accelmo.tracking.dispatch
   accelmo.tracking.dispatch.payloads
   accelmo.tracking.dispatch.setup
   accelmo.tracking.dispatch.split
   accelmo.tracking.dispatch.turn_planner
   accelmo.tracking.uncertainty
   accelmo.tracking.worker_uncertainty
   accelmo.tracking.uncertainty_report
   accelmo.tracking.priors
   accelmo.tracking.tune_prior
   accelmo.tracking.readout
   accelmo.tracking.kick_groups
   accelmo.tracking.orbit_errors
   accelmo.tracking.normal_blocks
   accelmo.tracking.memory
   accelmo.tracking.ic_iteration
   accelmo.tracking.optimisation
   accelmo.tracking.optimisation.loop
   accelmo.tracking.optimisation.scheduler
   accelmo.tracking.optimisation.checkpointing
   accelmo.tracking.config
   accelmo.tracking.config.helpers
   accelmo.tracking.config.models
   accelmo.tracking.plans


Shared Fitting Base
-------------------

.. autosummary::
   :toctree: _autosummary

   accelmo.fitting
   accelmo.fitting.setup
   accelmo.fitting.config
   accelmo.fitting.protocol
   accelmo.fitting.lm_loop
   accelmo.fitting.objective
   accelmo.fitting.priors
   accelmo.fitting.worker
   accelmo.fitting.shared_block
   accelmo.fitting.shared_reference
   accelmo.fitting.pool
   accelmo.fitting.worker_logging
   accelmo.fitting.lifecycle
   accelmo.fitting.reduction
   accelmo.fitting.weights
   accelmo.fitting.bpm_readout
   accelmo.fitting.uncertainty
   accelmo.fitting.results


Optimisers And Numerical Helpers
--------------------------------

.. autosummary::
   :toctree: _autosummary

   accelmo.optimisers
   accelmo.optimisers.base
   accelmo.optimisers.adam
   accelmo.optimisers.lbfgs
   accelmo.optimisers.levenberg_marquardt


Analysis
--------

.. autosummary::
   :toctree: _autosummary

   accelmo.analysis
   accelmo.analysis.degeneracy_checker
   accelmo.analysis.correlations
   accelmo.analysis.scoring
   accelmo.analysis.acd_optics
   accelmo.analysis.optics_comparison


Run Logs And Monitor
--------------------

.. autosummary::
   :toctree: _autosummary

   accelmo.logs
   accelmo.dashboard
   accelmo.dashboard.fit
   accelmo.dashboard.plot
   accelmo.runlog
   accelmo.runlog.reader
   accelmo.runlog.writer
   accelmo.monitor
   accelmo.monitor.source
   accelmo.monitor.view
   accelmo.monitor.cache
   accelmo.monitor.panels
   accelmo.monitor.app
