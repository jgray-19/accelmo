Fit Families
============

Measurements, fitters, fitted parameters and solvers.

Two engines
-----------

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * -
     - Tracking (``accelmo.tracking``)
     - POCO (``accelmo.poco``)
   * - Measurement
     - Turn-by-turn BPM data: ``x``, ``px``, ``y``, ``py`` per turn
     - Closed orbits at one or more momenta; measured optics with ``accelmo.optics``
   * - Model side
     - MAD-NG ``track`` from measured start coordinates, with the knobs as TPSA parameters
     - MAD-NG closed-orbit solve and parametric ``twiss`` with the knobs as TPSA parameters
   * - Solver
     - Adam, L-BFGS or Levenberg-Marquardt (``OptimiserConfig.optimiser_type``)
     - Levenberg-Marquardt
   * - Split of the data
     - Batches of turns, one particle per turn; held-out validation turns
     - One worker per series of measurements
   * - Result
     - ``FitResult``
     - ``FitResult``

The engines share the worker protocol, the worker pool, the weights, the uncertainty
estimate and the run log (``accelmo.fitting``). They do not import each other.

Tracking fitters
----------------

All tracking fitters are subclasses of :class:`~accelmo.tracking.fitter.TrackingFitter`.
They differ in where the particles start, which direction they are tracked, and which BPM
readings are compared.

.. list-table::
   :header-rows: 1
   :widths: 21 22 29 28

   * - Plan
     - Start coordinates
     - Tracking
     - Readings compared
   * - :class:`~accelmo.tracking.plans.ArcByArcTrackingPlan`
     - Measured, at the first BPM of each range
     - One turn, forward and backward over the ranges between ``bpm_start_points`` and
       ``bpm_end_points``
     - BPMs inside each range
   * - :class:`~accelmo.tracking.plans.ACDArcByArcTrackingPlan`
     - Same
     - Same. A range that contains the AC dipole is tracked the other way round the ring
     - BPMs inside each range
   * - :class:`~accelmo.tracking.plans.ACDTrackingPlan`
     - Measured, at the AC-dipole ``<acd>_before`` and ``<acd>_after`` marker rows
     - One turn, forward from ``after`` and backward from ``before``
     - All BPMs
   * - :class:`~accelmo.tracking.plans.KickerTrackingPlan`
     - Measured, at the kicker marker rows
     - ``turns_per_track`` turns forward, one worker per file
     - All BPMs
   * - :class:`~accelmo.tracking.plans.ACDMultiTurnTrackingPlan`
     - Measured, at the before-marker every ``turns_per_track`` turns
     - Back-to-back ``turns_per_track``-turn tracks through the model AC kickers
     - All BPMs, every turn

:class:`~accelmo.tracking.fitter.TrackingFitter` takes the plan (``tracking/plans.py``), which fixes the ranges
and the markers. The step-by-step run of one fit is in :doc:`tracking_tour`.

Measurement files
~~~~~~~~~~~~~~~~~

One parquet file per measurement, with the columns
``name, turn, bunch_number, x, px, y, py, var_x, var_y, var_px, var_py``.
:class:`~accelmo.tracking.config.models.MeasurementConfig` maps each file to a
:class:`~accelmo.tracking.config.models.MeasurementDetails` (MAD interface options,
momentum offset ``machine_deltap``, ``first_bpm``). Columns, units and the machine state are
described in :doc:`measurement_data`.

* ``ACDTrackingPlan`` and ``ACDMultiTurnTrackingPlan`` need ``<acd>_before`` and ``<acd>_after``
  rows.
* ``KickerTrackingPlan`` needs ``x``, ``px``, ``y``, ``py`` at the kicker marker.

Tracking fit options
~~~~~~~~~~~~~~~~~~~~

These :class:`~accelmo.config.TrackingParameters` fields (``FitterOptions.parameters``) change
what a tracking fit parameterises. ``fit_start_coords`` and ``start_bpms`` need a
Levenberg-Marquardt fit (``solver=tracking_lm_config(n)``,
:func:`~accelmo.tracking.fitter.tracking_lm_config`); the priors apply to both solvers.
The last row and ``optimise_momenta`` are :class:`~accelmo.config.TrackingDataConfig` fields.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Field
     - Effect
   * - ``fit_start_coords``
     - Every particle's start ``x, px, y, py`` becomes a parameter
   * - ``bpm_gain_sigma``
     - One gain per BPM and plane, reading = (1 + g) x position, with a Gaussian prior of
       this width
   * - ``start_bpms``, ``start_drive_tunes``
     - Starts are solved from the first ``start_bpms`` BPMs of each track, one step per point, and
       follow the fit:
       x, px, y, py at the AC-dipole markers (needs ``start_drive_tunes``), px, py at a kicker
       (``docs/start_chain_rule.md``)
   * - ``knob_sigmas``
     - Zero-centred Gaussian prior on named knobs
   * - ``optimise_momenta``
     - Includes ``px`` and ``py`` in the loss (default ``False``)
   * - ``zero_mean_gain_planes``, ``zero_mean_gain_sigma``
     - Planes (``"x"``, ``"y"``) whose mean BPM gain is held at 0 with a Gaussian prior of this
       width; needs ``bpm_gain_sigma``
   * - ``zero_mean_knob_pattern``
     - Regex of magnet knobs whose mean error over their magnets is held at 0
   * - ``kick_groups``
     - LM only: groups of file indices driven at one setting. Each group has one amplitude per
       plane (``hackicker.amp_g<n>``, ``vackicker.amp_g<n>``) and every file its own drive phase
       (``hackicker.phase_f<i>``, rad); files in no group keep free ``a`` and ``b``. Needs
       nonzero start kicks
   * - ``held_knobs``
     - LM only: named parameters held at their start values with these absolute widths, to
       score held-out files at frozen optics
   * - ``validation_fraction``, ``data_fraction``
     - Fraction of each setting's files held out for validation (the LM run log then records
       ``validation_loss`` and ``train_data_loss``) and used fraction of each training file's
       turns

POCO fitters
------------

All POCO fitters are subclasses of :class:`~accelmo.poco.fitter.LMFitter` and use
Levenberg-Marquardt.

.. list-table::
   :header-rows: 1
   :widths: 27 33 40

   * - Fitter
     - Measurement
     - Fitted in addition to the knobs
   * - :class:`~accelmo.poco.closed_orbit.ClosedOrbitFitter`
     - :class:`~accelmo.poco.closed_orbit.ClosedOrbitSeries`: closed orbits (``x``, ``y``),
       each with a ``pt`` and a ``machine_state``
     - Nothing; ``accelerator.optimise_energy`` fits ``pt``.
       ``zero_mean_knob_pattern`` holds the mean error over the magnets of the matching knobs
       at 0, which removes the degeneracy of ``pt`` with the mean dipole error
   * - The same fitter with ``sigma_bpm``
     - Closed orbits
     - BPM gains and, with ``sigma_corrector``, corrector kick gains, with those Gaussian
       priors. ``zero_mean_gain_planes`` holds the mean BPM gain of a plane at 0
   * - :class:`~accelmo.optics.fitter.OpticsFitter`
     - omc3 folders or twiss tables: phase, beta, alpha, dispersion, tunes and coupling per ``pt``
     - Nothing; ``orbit_sigma`` optionally holds the closed orbit at the initial model's
       and ``zero_mean_roll`` the mean BPM roll (priors of width ``ZERO_MEAN_SIGMA``; the gain
       planes log a warning at every fit)

``machine_state`` is a set of fixed MAD globals (quadrupole strengths, corrector kicks, tune
knobs). Planes listed in ``absolute_planes`` are fitted as absolute orbits; the other planes
are fitted as the change from the fitter's own ``machine_state``, using each measurement's
``reference`` orbit.

Knob families
-------------

``Accelerator(errors=..., misalignments=...)`` chooses what is fitted. Both are dictionaries
from a family name to a set of attributes. Each family is a group of magnets selected by a
name pattern. Elements whose ``nonzero`` attribute is zero get no knob.

.. list-table::
   :header-rows: 1
   :widths: 12 18 30 20 20

   * - Machine
     - Family
     - Element pattern
     - ``errors``
     - ``misalignments``
   * - LHC
     - ``bend``
     - ``MB%.``, ``MB[RXWAL]%w*%.``
     - ``k0``
     -
   * -
     - ``quad``
     - ``MQ%.``
     - ``k1``
     - ``dy``, ``tilt``
   * -
     - ``other_quad``
     - ``MQ[^.TSY]``
     - ``k1``
     - ``dx``, ``dy``, ``tilt``
   * -
     - ``mqtl``
     - ``^MQTL[HI]%.``
     - ``k1``
     -
   * -
     - ``skew_quad``
     - ``MQSX?%.``
     - ``k1s``
     -
   * -
     - ``bend_skew``
     - ``MB%.`` (one knob per arc)
     - ``k1s``
     -
   * -
     - ``sextupole``
     - ``MSS?%.``
     - ``k2``
     -
   * -
     - ``corrector``
     - ``MCB``
     - ``kick``
     -
   * -
     - ``acd``
     - ``^hackicker_[ab]$``, ``^vackicker_[ab]$``
     - ``volt``
     -
   * - PSB
     - ``quad``
     - ``^BR%.Q[FD][OE]%d+$``
     - ``k0s``, ``k1``, ``k1s``
     - ``dx``, ``dy``, ``dz``, ``tilt``
   * -
     - ``bend``
     - ``^BR%.BHZ%d+$``, ``^BR%.BSW%d+L%d+%.%d+$``
     - ``k0``
     - ``dx``, ``dy``, ``dz``, ``tilt``
   * -
     - ``sextupole``
     - ``^BR%d+%.XNO%d+L1$``
     - ``knl[3]``
     -
   * -
     - ``skew_sextupole``
     - ``^BR%d+%.XSK[26]L4$``
     - ``ksl[3]``
     -
   * -
     - ``corrector``
     - ``^B[RE]%d+%.DHZ%d+L%d+$``, ``^B[RE]%d+%.DVT%d+L%d+$``
     - ``kick``
     -
   * -
     - ``acd``
     - ``^hackicker_[ab]$``, ``^vackicker_[ab]$``
     - ``volt``
     -
   * - SPS
     - ``quad``
     - ``^Q[FD]A?%.``
     - ``k1``
     -
   * -
     - ``sextupole``
     - ``^LS[FD]A?%.``
     - ``k2``
     -
   * - FCC
     - ``quad``
     - ``^Q[DF][123]AM?%.%d+$``
     - ``k1``
     -
   * -
     - ``corrector``
     - ``^[HV]COR_``
     - ``hkick``, ``vkick``
     -

Other fitted parameters:

``optimise_energy=True``
    Fits the beam momentum offset ``pt``.
``custom_knobs_to_optimise``
    Extra global MAD variables, by name.

PSB cell grouping (all need ``group_quadrupoles_by_cell`` except the bends):

``group_quadrupoles_by_cell``
    The two ``BR.QFO`` of a cell share one knob.
``differential_cell_tilt``, ``differential_cell_dy``
    ``BR.QCELL<c>.tilt`` / ``.dy`` move both QFO of cell c by +v and the QDE by -v.
``group_bends_by_cell``
    One bend kick ``BR.BHZCELL<c>.dk0l`` per cell, shared by the two bends of the cell.

``FitResult.fit_knobs`` holds the fitted knobs under the accelerator's own (grouped) names and
``FitResult.covariance`` the posterior covariance over them when uncertainties were computed;
the run log stores it as ``covariance.npz``.

Joint fits
----------

:class:`~accelmo.joint.JointFitter` runs one Levenberg-Marquardt fit over several fitters
(closed-orbit and tracking) at once: each member keeps its workers, model and data and the chi²
add. Parameters whose name matches a ``link`` pattern (:mod:`fnmatch`, e.g. ``"bpmgain.*"``) are
shared by every member; other names are shared only within a ``working_point``. Particle starts
and per-file kicks stay private to their member. Where members give different prior widths, the
first member's wins. :class:`~accelmo.joint.JointResult` returns the parameters, the posterior
covariance and each member's information split from the priors'.

Comparing fitted models with measured optics
--------------------------------------------

``python -m accelmo.analysis.optics_comparison`` propagates the fitted knob covariance through one
parametric closed twiss and plots model - measured phase advance, beta beating and tune against
an omc3 optics folder, per model, with the knob and measured errors in quadrature. See the module
docstring for the arguments.

Knob names follow the element name, for example ``MQ.12R3.B1.dk1l`` (integrated gradient
error) and ``<element>.tilt``. A tilt knob starts at 1e-9 rad. Values the fitter reports are
in optimisation space.

Solvers
-------

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - ``solver``
     - Behaviour
   * - ``OptimiserConfig(optimiser_type="adam")``
     - Mini-batch gradient descent: one step per batch, learning rate warmup then decay
   * - ``OptimiserConfig(optimiser_type="lbfgs")``
     - One quasi-Newton step per epoch on the gradient summed over every batch, normalised,
       history ``lbfgs_history_size``, step capped by ``lbfgs_max_step_norm``
   * - ``LevenbergMarquardtConfig`` (``tracking_lm_config``)
     - Gauss-Newton step with damping, over every batch. Required by the options above that
       add parameters

``stage_epochs`` runs the fit in stages that restart the learning-rate schedule. The POCO
fitters always use Levenberg-Marquardt, configured by
:class:`~accelmo.optimisers.levenberg_marquardt.LevenbergMarquardtConfig`.
