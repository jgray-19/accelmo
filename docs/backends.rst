Model backends
==============

A backend computes the model at the BPMs and its derivative by every knob. Choose with
``Accelerator(backend=...)``:

``madng``
    Production backend.
``xtrack``
    Limited reference implementation (see `xtrack backend requirements`_).
``mixed``
    MAD-NG, except the loss-only trial points of tracking fits
    (``TrackingEngine.track_plain``), which run in plain xtrack
    (``accelmo.backend.xtrack.plain``). Covers full-ring tracking from a marker, forward and
    backward, with the start closure, cell-grouped ``dk1l``, quadrupole ``tilt`` and AC kickers.

Backend interface
-----------------

A backend is the module ``accelmo.backend.<name>.engines``
(protocol: :mod:`accelmo.backend.protocol`):

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Name
     - Contract
   * - ``open_model(accelerator, *, magnet_range, ...)``
     - Parent-side ``Model``: ``knob_names``, ``all_bpms``, ``bpms_in_range``,
       ``cycle_to_start``, ``recount_bpms``, ``apply_initial_model_values``,
       ``knob_values``, ``close``. No derivatives.
   * - ``TrackingEngine(config, plan: TrackRequest, init_knobs, *, worker_id, logfile)``
     - ``set_knobs``, ``load_particles``, ``set_pts``, ``set_start_coords``,
       ``set_turn_offset``, ``preflight``, ``track(batch, *, start_derivatives) -> TrackResult``,
       ``track_plain``, ``begin_second_order``, ``second_order``, ``close``
   * - ``ClosedOrbitEngine(config, init_knobs, *, orbit_coords, worker_id, logfile, extra_knobs=None)``
     - ``knob_names``, ``fit_pt``, ``set_knobs``, ``get_vars``, ``set_vars``, ``set_pt``,
       ``set_warm_start``, ``solve(observables, *, jacobian=True) -> ClosedSolution | None``,
       ``scale_globals``, ``close``. ``extra_knobs`` and ``scale_globals`` are MAD-NG only
   * - ``OpticsEngine(config, init_knobs, *, optics_names, orbit_coords=(), logfile=None, extra_knobs=None, observe=())``
     - Parametric closed ``twiss``: ``solve(observables) -> ClosedSolution | None`` and the
       methods above. MAD-NG only
   * - ``SECOND_DERIVATIVES``
     - ``True`` when ``TrackingEngine.second_order`` exists: ``madng`` and ``mixed``
   * - ``closed_orbit_table(accelerator, magnet_strengths, pt, machine_state, columns)``
     - Plain closed-orbit table (momentum reference)

Conventions:

* Knobs are named as in :mod:`accelmo.machine.knob_names` (``MQ.1.dk1l``); ``pt`` is the last
  Jacobian column when ``fit_pt`` is true.
* ``TrackRequest.geometry`` (a ``TrackGeometry``) is the tracked segment: observed BPM range,
  ``sdir``, start marker, cycle target and anchors. ``ClosedOrbitEngine`` observes the whole ring.
* ``TrackResult.obs[o]`` is ``(P, N)``, ``d_dk[o]`` ``(P, K, N)``, ``d_dc0[o]`` ``(P, 4, N)``.
* ``ClosedSolution.values`` is ``(n_observables, n_bpms)`` and ``jacobian``
  ``(n_observables, n_bpms, n_knobs)``, rows in the requested order; ``jacobian=False``
  returns values only.
* A lost closed orbit is ``None``; lost particles are counted in ``TrackResult.n_lost``.
* ``get_vars`` / ``set_vars`` read and set global variables of the machine state.
* ``set_warm_start(key)`` starts the next closed-orbit search from the last orbit solved
  under ``key``; it may be a no-op.

Derivatives must come from automatic differentiation (TPSA in ``madng`` and ``xtrack``), not
finite differences. Backends return arrays; loss, weights and uncertainties are computed in
Python.

Adding a backend
----------------

``accelmo/backend/xtrack`` is the smallest complete example.

1. Create ``src/accelmo/backend/mycode/`` with ``__init__.py`` and ``engines.py``, and add
   the name to ``BACKENDS`` in ``src/accelmo/backend/__init__.py``.
2. Write the model (``mycode/model.py``). Load ``accelerator.sequence_file``, apply
   ``machine_state`` and ``b2_errors``, build the knobs from
   ``plan_knobs(accelerator, elements)`` (``accelmo.machine.knobs``) and select BPMs with
   ``lua_to_regex(accelerator.bpm_pattern)``.
3. Write ``TrackingEngine``, ``ClosedOrbitEngine``, ``OpticsEngine``, ``open_model``, ``closed_orbit_table``
   and ``SECOND_DERIVATIVES`` as in `Backend interface`_. ``preflight`` tracks one particle
   and returns ``{"observed", "expected", "lost"}``. Unsupported features raise
   ``NotImplementedError`` in a constructor or method.
4. Test with the files below, keeping their tolerances.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Test
     - Checks
   * - ``tests/backend/test_backends_same_knobs.py``
     - Same knob names and lengths as MAD-NG
   * - ``tests/mad/test_madng_xsuite_misalignment.py``
     - Orbit and Jacobian against the finite-difference reference (1e-3)
   * - ``tests/backend/test_xtrack_missing_madng_physics.py``
     - Known differences from MAD-NG, as strict ``xfail``
   * - ``tests/training/test_lhc_acd_pipeline.py``
     - Loss at the true strengths far below the nominal one
   * - ``tests/training/controller/``
     - ``relative_truth_errors`` against the MAD-NG values

xtrack backend requirements
---------------------------

Only knobs on TPSA-capable fields can be fitted (xtrack 0.118.6):

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Element class
     - Fitted knobs
   * - ``Quadrupole``
     - ``k1``
   * - ``Bend``, ``RBend``
     - ``k0``
   * - ``Sextupole``, ``Octupole``
     - None (not wired)
   * - ``Multipole``, ``Cavity``, AC kickers
     - None
   * - Misalignments (``dx``, ``dy``, ``dz``, ``tilt``)
     - None

* Proton machines only (synchrotron radiation off).
* ``Limit*`` elements are dropped.
* Not supported, raising ``NotImplementedError``: backward sequences (LHC beam 2),
  ``sdir = -1``, fitted ``pt``, LHC bend normalisation, ACD/kicker anchors, calibrated closed
  orbit, optics observables, a named range over more than one turn and the momentum reference.

xtrack against MAD-NG 1.2.0
---------------------------

Differences with xtrack 0.119.3 (strict ``xfail`` in
``tests/backend/test_xtrack_missing_madng_physics.py`` and
``tests/backend/test_xtrack_tpsa_knob_families.py``):

.. list-table::
   :header-rows: 1
   :widths: 34 36 30

   * - Difference
     - Size on PSB ring 3
     - Switch
   * - Dipole soft-edge orbit shift (``fshift``), MAD-NG only
     - 2e-7 m per turn on a 1 mm orbit
     - ``Accelerator(dipole_fshift=False)``
   * - Order k0\ :sup:`2` dipole soft-edge term, MAD-NG only
     - 6e-11 m per turn at y = 1 mm
     - None
   * - xtrack TPSA ``k1`` derivative of the quadrupole edge fringe is wrong
     - Knob Jacobians off by 3e-7
     - ``Accelerator(quadrupole_fringe=False)``
   * - xtrack TPSA ``k0`` derivative of the bend edge is wrong
     - 4e-4 on 6 (``edge="linear"`` or ``"full"``)
     - None

Static sequence (MAD-NG)
------------------------

MAD-NG engines call ``make_sequence_static``: deferred strengths are replaced by their
values, except those that follow a fitted knob or a variable in ``live_variables``.

* ``set_vars`` and ``scale_globals`` raise ``ValueError`` for a name outside
  ``live_variables``.
* Write ``MADX`` variables (tune matching, for example) before building the engine.
* The elements are shared with the ``MADX`` environment, so they are static there too.

MAD-NG tracks with ``method = 6`` (``accelmo.backend.madng.scripts.TRACK_METHOD``).
