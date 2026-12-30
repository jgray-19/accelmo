Architecture
============

Process model
-------------

A worker is a ``multiprocessing.Process`` that owns one MAD-NG instance and computes the
model and its knob derivatives. The main process sums the replies and updates the knobs.

There are two fitting engines, built the same way:

- **Tracking** (``tracking``): ``TrackingFitter``, given a ``TrackingPlan``, fits
  turn-by-turn data with mini-batch gradient descent (Adam or L-BFGS, ``tracking.optimisation``) or
  Levenberg-Marquardt (``fitting.lm_loop``), optionally with the start coordinates.
- **POCO** (``poco``): ``ClosedOrbitFitter`` fits closed-orbit series,
  with BPM and corrector gains if asked, with
  Levenberg-Marquardt (``fitting.lm_loop``).

Measured optics are fitted by ``OpticsFitter`` (``optics``): MAD-NG's own parametric ``twiss``
in one process, the closed orbit optionally held where the initial model has it, the same
Levenberg-Marquardt loop.

Both compose a :class:`~accelmo.fitting.setup.MachineSetup`: the MAD-NG model and its BPMs,
the knobs and their starting values and the output settings. Workers run with a
``WorkerRuntime``; a tracking fit adds its ``TrackingDataConfig``, ``TrackingParameters`` and
BPM ranges (``tracking.ranges``).

Worker protocol
---------------

Messages are typed dataclasses in :mod:`accelmo.fitting.protocol`. Every worker runs
the same loop, :meth:`AbstractWorker.run <accelmo.fitting.worker.AbstractWorker.run>`:

1. Receive ``Start(knobs)`` and build the MAD-NG session.
2. Answer each ``Evaluate(knobs, batch)`` with one ``GradReply`` (loss, gradient and,
   for POCO workers, the Hessian and normal matrix), and each command (``TotalChi2``,
   ``SetKnobs``, ``UpdateInitCoords``, ``SetUncertaintyMode``) with one
   ``Ack`` or ``LossReply``.
3. On ``Stop``, a training tracking worker replies with its ``UncertaintyPart``, then exits.

A worker sends exactly one reply per request. A failure sends one ``ErrorReply``
instead, and the worker exits without sending anything else; the main process raises
it. A NaN loss marks a worker that lost its particles or closed orbit: it is left out
of the sums and of the averaged loss
(:func:`~accelmo.fitting.reduction.reduce_replies`).

Run logs and monitoring
-----------------------

Every fit writes a run log (:mod:`accelmo.runlog`) under
``OutputConfig.run_log_root``, one directory per fit:

``stage.json``
    Name, start time, knob names and ``OutputConfig.run_metadata`` (how to rebuild
    the model). Written once.
``history.jsonl``
    One JSON object per step: ``step``, ``time`` and the logged scalars.
``knobs.f64``
    Raw float64 rows ``[step, knob_0, knob_1, ...]``; step -1 holds the starting knobs.
``result.json``
    How the fit ended. Written when it finishes.

Workers log to ``workers/python_worker_<id>.log`` in the same directory
(:mod:`accelmo.fitting.worker_logging`); their warnings are relayed to the main process.
The fitters feed :class:`~accelmo.dashboard.FitDashboard`. The worker pool requires the
``fork`` start method (:func:`~accelmo.fitting.worker_logging.start_relay` runs before the fork).

Optics are not stored. :mod:`accelmo.monitor` recomputes them from the knobs on demand,
caches them, and serves live plots of a running or finished fit
(``python -m accelmo.monitor RUN_LOG_ROOT --spec module:SPEC``). The machine side
supplies an :class:`~accelmo.monitor.source.OpticsSource` (how to build the model and
twiss it) and any machine-specific panels, bundled in a
:class:`~accelmo.monitor.source.MonitorSpec`.

Run lifecycle
-------------

:func:`~accelmo.fitting.lifecycle.run_with_workers` returns the best result so far on Ctrl-C
and always stops the workers and closes the run log. A tracking fit:

1. Load the data (:class:`~accelmo.tracking.data_manager.DataManager`), split the turns into training and held-out
   validation batches with a seeded shuffle, and plan the
   workers and ``num_batches`` from the worker limit and the free memory.
2. Start a :class:`~accelmo.tracking.session.TrackingSession`: build the worker
   payloads, start the training and validation
   :class:`~accelmo.fitting.pool.WorkerPool`.
3. Run :class:`~accelmo.tracking.optimisation.loop.OptimisationLoop`: per epoch, evaluate every batch and take an optimiser step after
   each; score the held-out validation loss; keep the knobs with the lowest loss
   (validation when available); stop on a converged loss or gradient.
4. Set the workers to the best knobs and stop them; their uncertainty parts give
   ``Cov = A⁻¹ B A⁻¹`` (:func:`~accelmo.fitting.uncertainty.sandwich_uncertainties`).

Each fit returns a :class:`~accelmo.fitting.results.FitResult`: knobs, 1-sigma
uncertainties keyed by the same knob names, and
:class:`~accelmo.fitting.results.FitDiagnostics` (why and after how many iterations it stopped).

Package layout
--------------

Imports only point down this list; the two engines never import each other
(``tests/test_package_layers.py`` checks it).

``accelmo.dashboard``
    The live terminal view of a fit. Draws plain numbers; the fitters feed it.
``accelmo.monitor``
    Live plots served from run logs; optics recomputed from the logged knobs. Imports
    only ``runlog``; the machine side plugs in through ``OpticsSource``.

``accelmo.joint``
    ``JointFitter``: one Levenberg-Marquardt fit over several fitters of either engine.
``accelmo.momentum_reference``
    Momentum reference from blank measurements; uses both engines.
``accelmo.tracking``
    The tracking engine: ``TrackingFitter``, ``TrackingSession``, the tracking plans
    (``tracking.plans``), BPM ranges, ``DataManager``, priors and the LM objective.
    The tracking worker applies the BPM readout (``tracking.readout``) and computes its
    uncertainty part (``tracking.worker_uncertainty``), which ``tracking.uncertainty``
    combines. ``tracking.dispatch`` builds the worker payloads, plans turns and splits
    off the validation files; ``tracking.optimisation`` holds the optimisation loop, learning-rate schedule,
    checkpointing and initial-condition hook; ``tracking.config`` the measurement, kicker
    and checkpoint settings.
``accelmo.optics``
    ``OpticsFitter`` and the loaders of omc3 folders and twiss tables. Imports neither engine.
``accelmo.poco``
    The POCO engine: Levenberg-Marquardt fitters for closed-orbit
    data, priors, BPM-gain and corrector calibration, and their workers
    (``poco.workers``).
``accelmo.fitting``
    What both engines share: ``MachineSetup``, ``SequenceConfig`` and
    ``OutputConfig``, the worker protocol and base worker, the shared-memory
    reference, the worker pool, run lifecycle, reply reduction, loss weights,
    uncertainties and ``FitResult``.
``accelmo.optimisers``
    Adam, L-BFGS and Levenberg-Marquardt.
``accelmo.backend``
    The model backends behind ``backend.protocol``: ``madng`` (``MadInterface`` builds the
    model and adds the optimisation knobs and derivatives), ``xtrack`` and ``mixed``.
``accelmo.machine``
    ``machine.accelerators``: machine definitions (``LHC``, ``PSB``, ``SPS``,
    ``FCC``), knob families, BPM pattern and tune configuration. ``machine_state`` handles
    fixed machine-state inputs.
``accelmo.analysis``
    Degeneracy checks.
``accelmo.runlog``
    Run-log writer (:class:`~accelmo.runlog.writer.RunLog`) and reader
    (:class:`~accelmo.runlog.reader.StageLog`, :func:`~accelmo.runlog.reader.find_stages`).
``accelmo.config``
    ``OptimiserConfig``, ``WorkerRuntime``, ``TrackingDataConfig`` and ``TrackingParameters``. Imports no other ``accelmo`` module.

Knob conventions
----------------

Fitters work in a single *optimisation space*. Inputs (``initial_knob_strengths``,
``true_strengths``), internal algorithms and reported results all use the same knob
coordinates.

dp/p and pt are related by ``pymadng_utils.physics`` (or ``accelerator.dp2pt``).
Momentum offsets are carried through MAD-NG ``pt``.

Quadrupole tilts are fitted through ``<element>.tilt`` knobs.
