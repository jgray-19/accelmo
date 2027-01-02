Optics Corrections
==================

``accelmo.correction`` turns an effective model into trims of the machine's circuits that bring its
optics to the design. The effective model comes from any accelmo fit: a tracking fit, or an optics
fit of an omc3 results folder.

From an omc3 folder to a correction
-----------------------------------

.. code-block:: python

   from accelmo.fitting.config import SequenceConfig
   from accelmo.machine.accelerators import LHC
   from accelmo.analysis.optics_comparison import FittedModel
   from accelmo.correction import BETA, PHASE, TUNE, OpticsGoals, load_correctors, match_optics
   from accelmo.optics import OpticsFitter, load_omc3_optics

   machine = LHC(beam=1, sequence_file=sequence, errors={"quad": {"k1"}, "other_quad": {"k1"}})
   optics = load_omc3_optics(omc3_dir, error_floor={"PHASEX": 1e-3, "PHASEY": 1e-3})
   fitter = OpticsFitter(
       machine,
       {0.0: optics},
       observables=("mu1", "mu2", "q1", "q2"),
       machine_state=tune_knobs,
       knob_sigmas=sigmas,
   )
   result = fitter.run()
   fitter.close()

   model = FittedModel(
       "1.2 m", None, tune_knobs, pd.Series(result.fit_knobs), covariance=result.covariance
   )
   correctors = load_correctors("correctors.json", ["MQM_ALL", "MQT", "MQTL", "MQY"])
   correction = match_optics(machine, model, correctors, OpticsGoals(PHASE | TUNE | BETA))
   print(correction.summary())
   correction.write(output_dir)

:func:`~accelmo.optics.data.load_omc3_optics` reads phase, beta, alpha, orbit, dispersion,
f1001, f1010 and the tunes, with their errors, for any machine. Tables that are missing give no
columns. Pass ``reverse=True`` for LHC beam 2 tracked as beam 4.

* f1001 and f1010 measured with an AC dipole and ``compensation="equation"`` are the driven ones.
  The closed twiss is free: do not fit them. The loader warns.
* omc3's phase errors from one file are too small. ``error_floor`` adds a systematic error; choose
  it so that chi-square per point of the fit is about one.

Goals
-----

:class:`~accelmo.correction.goals.OpticsGoals` maps optical functions to tolerances (one sigma).
``PHASE``, ``TUNE``, ``BETA``, ``DISPERSION`` and ``COUPLING`` are ready-made and add up with ``|``;
any other MAD-NG optical function works the same way (``{"alfx": 0.02}``). ``elements`` sets goals at
single elements: ``OpticsGoals(PHASE | TUNE, elements={"IP1": {"betx": 1e-2, "bety": 1e-2}})``.
Phase is corrected as the advance between neighbouring BPMs, beta as the relative deviation.
No goal is required.

The match
---------

:func:`~accelmo.correction.match.match_optics` minimises, over the trims :math:`t_c`,

.. math::

   \sum_i \frac{(O_i(t) - O_i^\mathrm{design})^2}{\tau_i^2 + \sigma_i^2}
   + \sum_c \left[\left(\frac{t_c}{s_c}\right)^2 + g\,\frac{|t_c|}{s_c}\right] ,
   \qquad \sigma^2 = \operatorname{diag}(J C J^\mathsf{T}) ,

with :math:`\tau_i` the tolerance of the goal, :math:`s_c` the trim size of the circuit, :math:`C` the
covariance of the fitted knobs and :math:`J` the derivatives of the goals by them. Goals the fit knows
badly count less. The tunes are the exception, :math:`\sigma_i = 0`: trims move them by a known amount.
Without a covariance every :math:`\sigma_i` is zero.

Size of the trims
~~~~~~~~~~~~~~~~~

:math:`g` is ``min_gain``: a circuit stays at exactly zero unless trimming it by its size lowers
chi-square by more than this. A larger value leaves more of the insensitive circuits untouched, makes
the other trims smaller and corrects less. For the LHC at 1.2 m (simulated, mean of 8 machines with
6.5 % beta-beat before):

.. list-table::
   :header-rows: 1

   * - ``min_gain``
     - circuits
     - rms trim (1e-5 1/m²)
     - beta-beat left (%)
   * - 0
     - 159
     - 4.0
     - 0.96
   * - 100
     - 41
     - 1.5
     - 1.23
   * - 300 (default)
     - 30
     - 1.0
     - 1.42
   * - 1000
     - 20
     - 0.7
     - 1.79

Chi-square grows with the number of goals and with tighter tolerances, so other goals or another
machine may need another value; use 0 for a machine with few circuits. Smaller sizes in the corrector
file make all trims smaller without dropping circuits.

Solution
~~~~~~~~

Levenberg-Marquardt solves it. Every step has a new closed twiss of the effective model with the
circuits as TPSA parameters, so the derivatives are exact. The limits of the circuits hold at every
step (:math:`\mathrm{min} \le k_c + t_c \le \mathrm{max}`, with :math:`k_c` the present strength). A present
strength outside its limits, such as a circuit that is switched off, is an error: take it out of the
list.

Correctors
----------

:func:`~accelmo.correction.correctors.load_correctors` reads omc3's corrector lists
(``LHC.corrector_files()``) or a file of the same format with sizes and limits:

.. code-block:: json

   {
     "MQT": {
       "kqtf.a12b1": {"size": 2.9e-5, "min": -5.4e-3, "max": 5.4e-3},
       "kqtd.a12b1": {}
     },
     "MQY": ["kq4.l2b1", "kq4.r2b1"]
   }

Values are in the unit of the variable (for the LHC :math:`k_1`, 1/m²). ``default_size`` is the size of
circuits without one. In omc3's LHC lists the category ``MQS`` holds knobs only omc3's own model
defines; the real skew circuits are in ``MQSORG``.

Output
------

:meth:`Correction.write <accelmo.correction.match.Correction.write>` writes omc3's files:

``changeparameters_correct.madx``, ``changeparameters.tfs``
    The trims to add to the machine.
``changeparameters.madx``
    The opposite sign: added to the design model it gives the uncorrected machine.
