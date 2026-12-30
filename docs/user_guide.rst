User Guide
==========

Tracking fits
-------------

A tracking fit tracks measured start coordinates through the MAD-NG model and fits the
knobs to the measured turn-by-turn data. ``fitter.run()`` returns a
:class:`~accelmo.fitting.results.FitResult`: knobs, 1-sigma uncertainties under the same
names, and ``diagnostics`` (stop reason and epoch).

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Object
     - Role
   * - :class:`~accelmo.machine.accelerators.base.Accelerator` subclass
     - Machine definition: sequence file, kinetic energy, BPM pattern and the knob
       families to fit (``errors``, ``misalignments``).
   * - ``solver``
     - :class:`~accelmo.config.OptimiserConfig` (``adam`` or ``lbfgs``: epoch count,
       learning-rate schedule, stopping rule) or a Levenberg-Marquardt config from
       :func:`~accelmo.tracking.fitter.tracking_lm_config`.
   * - :class:`~accelmo.config.WorkerRuntime`
     - Worker count, worker log level and BLAS threads.
   * - :class:`~accelmo.config.TrackingDataConfig`
     - Batch count, data and validation fractions, momenta in the loss, track length.
   * - :class:`~accelmo.fitting.config.SequenceConfig`
     - Magnet range exposed to MAD-NG and BPMs to exclude.
   * - :class:`~accelmo.tracking.config.models.MeasurementConfig`
     - Measurement files, each with a :class:`~accelmo.tracking.config.models.MeasurementDetails`
       (MAD interface options, momentum offset, first BPM).
   * - :class:`~accelmo.tracking.fitter.FitterOptions` (optional)
     - Starting knobs, true strengths, output and checkpoint settings, callbacks, and the
       :class:`~accelmo.config.TrackingParameters` (BPM gains, starts, prior widths).

Plans
~~~~~

:class:`~accelmo.tracking.fitter.TrackingFitter` takes a tracking plan as its first
argument. The plans, knob families and solvers are listed in :doc:`fit_families`.

Example
~~~~~~~

.. code-block:: python

   from pathlib import Path

   from accelmo.config import OptimiserConfig, TrackingDataConfig, WorkerRuntime
   from accelmo.fitting.config import OutputConfig, SequenceConfig
   from accelmo.machine.accelerators import LHC
   from accelmo.tracking import (
       ArcByArcTrackingPlan,
       FitterOptions,
       MeasurementConfig,
       MeasurementDetails,
       TrackingFitter,
   )

   accelerator = LHC(beam=1, sequence_file="lhcb1.seq", errors={"quad": {"k1"}})

   fitter = TrackingFitter(
       ArcByArcTrackingPlan(["BPM.12R1.B1"], ["BPM.20R1.B1"]),
       accelerator=accelerator,
       solver=OptimiserConfig(
           max_epochs=200,
           warmup_epochs=10,
           warmup_lr_start=1e-6,
           max_lr=1e-4,
           min_lr=1e-6,
       ),
       runtime=WorkerRuntime(num_workers=8),
       tracking_data=TrackingDataConfig(num_batches=4),
       sequence_config=SequenceConfig(magnet_range="$start/$end"),
       measurement_config=MeasurementConfig(
           {Path("measurement.parquet"): MeasurementDetails()}
       ),
       options=FitterOptions(output_config=OutputConfig(write_run_log=False)),
   )
   result = fitter.run()
   print(result.knobs, result.uncertainties, result.diagnostics.reason)

``num_workers`` is the most workers computing at once; it defaults to, and is clipped at, the
machine limit (CPUs or open files). A fit with more workers than that (at least one per file
and range) runs them in turns. All of them stay in memory.

Without a ``runtime`` or ``tracking_data`` a tracking fit plans itself: as many workers as the
limit allows, then the fewest batches with which they fit in the free memory. Any turn count
works. Only when even one-turn batches do not fit are there fewer workers. A given
``num_workers`` is the limit, a given ``num_batches`` the fewest batches. Adam steps once per
batch, so it needs ``num_batches``.

FitterOptions
~~~~~~~~~~~~~

``initial_knob_strengths``
    Starting values, in optimisation space. Knobs left out keep the model value.
``true_strengths``
    Reference values (file or dictionary) used to report the error of the fit.
``debug``
    Debug every backend: the worker log files are written at DEBUG and, for MAD-NG, the
    process runs in its debug mode. ``engine_logfile`` is the MAD-NG output file; xtrack has none.
``output_config``
    :class:`~accelmo.fitting.config.OutputConfig`: run log, TensorBoard logging,
    uncertainty estimation and log files.
``checkpoint_config``
    :class:`~accelmo.tracking.config.models.CheckpointConfig`: periodic checkpoints and restart.
``loss_callback``
    Called each epoch (LM: each accepted iteration) with the losses per weighted point.

Validation
~~~~~~~~~~

``TrackingDataConfig.validation_fraction`` (default 0.1) holds out that fraction of the
measurement files (shots) of each machine setting (momentum offset, machine state, b2 errors),
taking the first ones in the order given. A setting with several files holds out at least one
and trains at least one; a setting with one file has no validation. ``data_fraction`` is
applied to the training and the held-out turns. Kicker and multi-turn ACD fits have no validation.

Closed-orbit fits
-----------------

:class:`~accelmo.poco.closed_orbit.ClosedOrbitFitter` fits knobs to one or more
:class:`~accelmo.poco.closed_orbit.ClosedOrbitSeries` with Levenberg-Marquardt
(:class:`~accelmo.optimisers.levenberg_marquardt.LevenbergMarquardtConfig`) and returns a
:class:`~accelmo.fitting.results.FitResult`.

``machine_state``
    MAD-X globals (quadrupole strengths, corrector kicks, tune knobs) at which a
    series was measured. Fixed; may differ between series. A dictionary, knobs file or
    TFS corrector table (:func:`accelmo.machine.machine_state.merge_machine_states`
    combines several). Set on the fitter, it is the default for every series.
``absolute_planes``
    Planes fitted as absolute orbits. The other planes are fitted as the change from the
    fitter's ``machine_state`` to the series' state and need a ``reference`` orbit
    (errors added in quadrature). Measured orbits are always passed in absolute.
``observables``
    ``x`` and ``y``.

Accepted iterations are stored in ``fitter.history``. ``fitter.close()`` shuts down MAD-NG.

Weights are the inverse measurement variances; ``use_errors=False`` normalises every
observable family equally. ``knob_sigmas`` adds a Gaussian prior.

With ``sigma_bpm`` the fitter also fits BPM gains, and with ``sigma_corrector`` one gain
per ``k_<corrector>`` kick in a ``machine_state``; both are Gaussian prior widths. The
fitted gains are in ``result.extra``.

Optics fits
-----------

:class:`~accelmo.optics.fitter.OpticsFitter` takes one measured-optics frame per ``pt``, from
:func:`~accelmo.optics.data.load_omc3_optics` or
:func:`~accelmo.optics.data.from_twiss` (a MAD-X or xsuite twiss table with one sigma per
family fitted: beta relative, the rest absolute).

.. code-block:: python

   from accelmo.optics import OpticsFitter, from_twiss, load_omc3_optics

   datasets = {0.0: load_omc3_optics("optics_0"), pt: load_omc3_optics("optics_p")}
   datasets = {0.0: from_twiss(table, "madx", {"betx": 0.01, "mu1": 1e-3, "dx": 5e-3})}
   fitter = OpticsFitter(accelerator, datasets, knob_sigmas=sigmas)
   result = fitter.run()
   fitter.close()

By default ``mu1``, ``mu2``, ``betx``, ``bety``, ``dx`` and ``dy`` are fitted where the frame has
them; ``observables`` adds ``alfx``, ``alfy``, ``dpx``, ``dpy``, ``q1``, ``q2`` and the parts of
f1001 and f1010. A fitter has one ``machine_state``; join several, or a
``ClosedOrbitFitter`` of measured orbits, with :class:`~accelmo.joint.JointFitter`.

``orbit_sigma`` (off by default) holds the closed orbit at that of the initial model, bumps
included, per ``pt``. It biases a fit whose errors move the true orbit (e.g. through bumps).

Degeneracy analysis
-------------------

:meth:`~accelmo.tracking.fitter.TrackingFitter.check_degeneracy` lists the knob
combinations the data do not constrain: near-zero eigenvalues of the Gauss-Newton matrix
at the initial knobs (:mod:`accelmo.analysis.degeneracy_checker`).

Terminal dashboard and logs
---------------------------

A tracking fit draws a live terminal dashboard (:class:`~accelmo.dashboard.FitDashboard`)
when the output is a terminal.

:func:`accelmo.logs.configure_logging` prints WARNING and above to the terminal and, with
``file=``, writes INFO and above to a file.

Workers log at ``WorkerRuntime.logging_level`` (default INFO; ``debug`` sets DEBUG) to
``workers/python_worker_<id>.log`` in the run log directory, or to their own
``python_logfile``. WARNING and above are relayed to the main process.

.. note::

   Only the ``fork`` start method is supported. With ``spawn`` or ``forkserver`` (default on
   macOS, Windows and Python 3.14), worker warnings do not reach the main process.

Monitoring a fit
----------------

Every fit writes a run log under ``OutputConfig.run_log_root`` (switch off with
``OutputConfig(write_run_log=False)``). Serve live plots of running and finished fits
with:

.. code-block:: bash

   uv sync --extra monitor
   python -m accelmo.monitor RUN_LOG_ROOT --spec my_package.monitor:SPEC

``accelmo-monitor`` is the same command as ``python -m accelmo.monitor``. Then open
``http://localhost:5006``. On a remote machine, forward the port with
``ssh -L 5006:localhost:5006 host``. Without ``--spec`` only the generic panels are
shown. See :mod:`accelmo.monitor` and :mod:`accelmo.runlog`.

Testing
-------

.. code-block:: bash

   pytest -m "not slow"     # fast suite
   pytest -m slow           # convergence and end-to-end tests
   pytest --cov=accelmo

Markers are listed in ``tests/README.md``. Tests marked ``serial`` must not run in
parallel (do not combine with ``-n``). The tests under ``tests/training/`` double as
worked examples.
