Model backends
==============

The model backend does two jobs in every fit: it computes the model prediction at the BPMs,
and it returns the derivative of that prediction with respect to every knob. MAD-NG is the
production backend. ``xtrack`` is a reference implementation of the same interface, limited
in scope (see `xtrack backend requirements`_) and slower (``examples/benchmark_madng_vs_xsuite_psb.py``);
it shows what an xsuite-based fit needs. Cheetah (https://github.com/desy-ml/cheetah) is a
possible further backend. The backend is chosen with ``Accelerator(backend="madng" | "xtrack" | "mixed")``;
the interface is :mod:`accelmo.backend.protocol`.

``mixed`` is MAD-NG for everything except the loss-only trial points of tracking fits
(``TrackingEngine.track_plain``), which run in plain xtrack (``accelmo.backend.xtrack.plain``):
derivatives, second derivatives and closed orbits stay on MAD-NG. The xtrack engine covers
full-ring tracking from a marker, forward and backward, with the start closure, cell-grouped
``dk1l``, quadrupole ``tilt`` (``rot_s_rad``) and the AC kickers (four ``xt.ACDipole`` per ring,
lag in turns). A backward track is a forced backtrack (``ACDipole`` has no backtrack) started at
``at_turn = n_turns``; the kick is reversed with half a period of lag. On PSB ring 3
(``tests/backend/test_mixed_plain_tracking.py``) it agrees with MAD-NG ``track_plain`` to
1e-11 m after 200 turns and 3e-9 m after 8000 turns (signal 2e-2 m, pt = 1e-3, all knobs
random), and takes 1.4 s instead of 70 s for 8000 turns. Zero-voltage cavities are exact drifts
in the xtrack model: xtrack's own cavity drift differed by 3.5e-7 m per 200 turns off momentum.

Backend interface
-----------------

A backend is the module ``accelmo.backend.<name>.engines`` with:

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
   * - ``ClosedOrbitEngine(config, init_knobs, *, optics_names, orbit_coords, worker_id, logfile, extra_knobs=None)``
     - ``knob_names``, ``fit_pt``, ``set_knobs``, ``get_vars``, ``set_vars``, ``set_pt``,
       ``set_warm_start``, ``solve(observables, *, jacobian=True) -> ClosedSolution | None``,
       ``scale_globals``, ``close``. ``extra_knobs`` (zero-valued BPM-gain/corrector-gain knobs,
       ``pt`` not fitted), ``scale_globals`` and ``observe_end`` are MAD-NG only (xtrack raises
       ``NotImplementedError``)
   * - ``SECOND_DERIVATIVES``
     - ``True`` when ``TrackingEngine.second_order`` exists (true uncertainty Hessian): MAD-NG
       and ``mixed``; xtrack ``False``
   * - ``closed_orbit_table(accelerator, magnet_strengths, pt, machine_state, columns)``
     - Plain closed-orbit table (momentum reference)

Shapes and conventions (docstrings of :mod:`accelmo.backend.protocol`):

* Knobs are named as in :mod:`accelmo.machine.knob_names` (``MQ.1.dk1l``); ``pt`` is fitted
  as the last Jacobian column when ``fit_pt`` is true.
* ``TrackRequest.geometry`` (a ``TrackGeometry``) is the tracked segment: observed BPM range,
  ``sdir``, start marker, cycle target and anchors. A ``ClosedOrbitEngine`` has none: it
  observes the whole ring and does not cycle.
* ``TrackResult.obs[o]`` is ``(P, N)``, ``d_dk[o]`` ``(P, K, N)``, ``d_dc0[o]`` ``(P, 4, N)``.
* ``ClosedSolution.values`` is ``(n_observables, n_bpms)`` and ``jacobian``
  ``(n_observables, n_bpms, n_knobs)``, rows in the requested observable order;
  ``jacobian=False`` returns the values only (loss-only evaluation).
* A lost closed orbit is ``None``; lost particles are counted in ``TrackResult.n_lost``.
* ``get_vars`` / ``set_vars`` read and set global variables of the machine state (corrector
  kicks, tune knobs).
* ``set_warm_start(key)`` starts the next closed-orbit search from the last orbit solved
  under ``key``; a backend without warm starts makes it a no-op.

What the optimiser needs
------------------------

Python computes the loss, the gradient, the Gauss-Newton matrices, the weights and the
uncertainties. A worker only has to return arrays.

.. list-table::
   :header-rows: 1
   :widths: 18 44 38

   * - Fit
     - Input per evaluation
     - Output
   * - Tracking
     - Knob values, start coordinates ``(x, px, y, py)`` and ``pt`` of every particle
     - ``x, y, px, py`` at every observed point: ``(n_particles, n_points)``;
       ``d{o}_dk`` for each of them: ``(n_particles, n_knobs, n_points)``;
       with ``fit_start_coords``, ``d{o}_dc0``: ``(n_particles, 4, n_points)``;
       the number of lost particles
   * - Closed orbit and closed twiss
     - Knob values and the measurement ``pt``
     - BPM names in model order; values ``(n_observables, n_bpms)``; Jacobian
       ``(n_observables, n_bpms, n_knobs)``; ``None`` when the closed orbit is lost
   * - Validation (tracking)
     - Knob values, start coordinates, ``pt``
     - The observables only

The full Jacobian is needed, not only the gradient of the loss. Levenberg-Marquardt and the
sandwich uncertainties (``Cov = A⁻¹ B A⁻¹``) are built from it. Adam and L-BFGS need only
the gradient of the loss.

Everything outside ``accelmo/backend`` is backend independent: fitters, workers, the
worker pool and message protocol, data loading, optimisers, and the loss, gradient and
uncertainty assembly. A new backend implements the interface above; element patterns of
the accelerator families (MAD-NG Lua patterns today) are translated inside the backend.

Sources of the gradient
-----------------------

Only automatic differentiation is used. Finite differences are not a gradient source; the
tests use them as an independent check of the exact derivatives.

.. list-table::
   :header-rows: 1
   :widths: 16 28 30 26

   * -
     - MAD-NG (production)
     - xtrack (reference)
     - Cheetah (possible)
   * - Derivative method
     - Knobs are TPSA parameters; one pass returns the value and every derivative
     - Knobs are TPSA parameters of ``xtrack.tpsa.ParticlesTpsa`` (``KnobParameters``); one
       parametric track per particle returns the value and every derivative
     - PyTorch autograd through the tracking
   * - Model runs per gradient
     - 1 per batch
     - 1 per particle
     - 1 forward and 1 backward pass for the loss gradient
   * - Full Jacobian
     - Included
     - Included
     - One backward pass per output, or one forward-mode pass per knob
   * - Hardware
     - CPU
     - CPU only
     - CPU or GPU (PyTorch)
   * - Closed orbit
     - ``cofind`` and ``twiss``
     - ``line.twiss(method="4d")`` plus the fixed-point shift (below)
     - Not confirmed here
   * - Evidence in this repository
     - All fits
     - ``accelmo.backend.xtrack``, ``tests/backend/test_xtrack_backend.py``
     - None

xtrack
~~~~~~

xtrack is already the reference of this repository: ``xtrack_tools`` builds the lines that
generate every test measurement. Its exact derivatives come from ``xtrack.tpsa`` with the
``madng_tpsa`` package, which is the MAD-NG method.

``../poco_fodo_study/fodo_study/xs_ring.py`` implements it for the closed-orbit
Jacobian of a FODO ring:

1. Build the line, one line variable per fitted quadrupole strength, and set
   ``line.config.XTRACK_MULTIPOLE_NO_SYNRAD = True`` (TPSA tracking needs radiation off).
2. Make the knobs parameters: ``descriptor = madng_tpsa.Descriptor(6, 1, num_params=K,
   param_order=1)``, then ``KnobParameters(line, knob_names, descriptor).apply()``.
3. Find the closed orbit with ``line.twiss(method="4d", only_orbit=True)`` and start a
   ``ParticlesTpsa`` on it.
4. Track one turn with ``multi_element_monitor_at`` set to the BPMs and the monomials of
   interest recorded: ``R_s`` (the four transverse first-order terms) and ``P_s`` (one term
   per parameter).
5. Solve the fixed-point shift ``S = (I - R)^-1 P`` and return ``d(orbit_s)/dk = R_s S + P_s``.

The same module offers ``TpsaOptics`` (optical functions and their parameter derivatives
from a map of order 2 or more) and ``ActionTpsaTrack`` (a ``line.match`` action that returns
an analytic Jacobian).

Properties that bear on a worker:

* ``ParticlesTpsa`` is a single map: scalar coordinates only. A batch of ``P`` particles is
  ``P`` parametric tracks, run one after the other on the CPU.
* Radiation must be off.
* The reproducer ``../poco_fodo_study/scratch/xtrack_tpsa_monitor_overhead.py`` times the
  Python overhead of recording many monomials at many monitors.
* Not checked: which elements of the LHC, PSB and SPS lattices (edges, fringes, multipoles,
  kickers, ACD) the TPSA kernels support, and the time of one batch.

An xtrack worker:

1. Builds the line with ``xtrack_tools.env.initialise_env`` and sets the knobs as line
   variables.
2. Closed-orbit fits: returns the orbit (and, for closed twiss, the optics) at the BPM rows
   with the TPSA Jacobian.
3. Tracking fits: builds particles at the measured start coordinates, tracks the batch with
   one monitor per BPM, and returns the observables with the Jacobian.
4. Reports a lost particle through the lost-particle count and a lost closed orbit as
   ``None``.

Cheetah
~~~~~~~

Cheetah is a PyTorch package for differentiable beam dynamics. Its elements are
``torch.nn.Module`` objects, a lattice is a ``Segment``, a beam is a ``ParticleBeam`` or a
``ParameterBeam``, and it is vectorised with PyTorch broadcasting. Its documentation
describes the gradient of the beam position at the end of a lattice with respect to the
element strengths, and states that particle losses in ``Aperture`` are not differentiable.

A Cheetah worker would do the following:

1. Convert the lattice to a ``Segment`` and set the knob attributes as tensors with
   ``requires_grad=True``.
2. Track a ``ParticleBeam`` made of the measured start coordinates, with one observation
   point per BPM.
3. For Adam and L-BFGS: build the weighted loss in PyTorch and call ``backward`` once. The
   gradient arrives for all knobs.
4. For Levenberg-Marquardt and the uncertainties: build the Jacobian with
   ``torch.func.jacfwd`` or ``jacrev`` over the knob tensor, and return it in the contract
   shape.

Because PyTorch differentiates the loss directly, step 3 replaces both the observable
arrays and the derivative arrays for the gradient-descent optimisers. The worker reply
(``GradReply``) already carries only the loss and the gradient.

Items to check before choosing Cheetah. None of these is confirmed in this repository or in
the sources read for this page:

* Whether the element models cover what the fits use: thick and thin quadrupoles, dipoles
  with edges and fringes, sextupoles, kickers, and the misalignment and tilt attributes of
  each family in :doc:`fit_families`.
* The order of the tracking maps (linear or nonlinear) and the resulting difference from
  MAD-NG ``method=6``. The tests record the xsuite and MAD-NG agreement floor of the loss
  (``test_controller_acd.py``: about 5e-15 for the PSB ACD fit); a different model sets a
  different floor.
* Off-momentum tracking with ``pt`` per particle.
* A closed-orbit solve and a ring twiss, which the POCO fitters need. Without them a closed
  orbit has to be found with an outer solver, and its derivative needs the implicit
  function theorem.
* A path from the MAD-X sequences used here to a ``Segment``.

Tutorial: adding a backend
--------------------------

This walks through a backend called ``mycode``. ``accelmo/backend/xtrack`` is the smallest
complete example to copy from; ``accelmo/backend/madng`` is the production one. Nothing
outside ``accelmo/backend`` changes except the registry and the tests.

**1. Create the package.** ``src/accelmo/backend/mycode/`` with an empty ``__init__.py`` and
``engines.py``. Add the name to ``BACKENDS`` in ``src/accelmo/backend/__init__.py``;
``get_backend("mycode")`` imports ``accelmo.backend.mycode.engines``. If ``mycode`` is an
optional dependency, import it inside ``engines.py`` and give a clear error in ``get_backend``,
as for xtrack.

**2. Write the model.** Put the code that holds one lattice in ``mycode/model.py``
(xtrack: ``XtrackModel``). It must:

* load ``accelerator.sequence_file`` and apply ``machine_state`` and ``b2_errors``;
* build the knobs from ``plan_knobs(accelerator, elements)`` (``accelmo.machine.knobs``).
  The accelerator's ``knob_group_rules()`` decide which magnets share a knob; do not
  re-implement the grouping. Knob names and signs come from the plan;
* expose ``knob_names``, ``all_bpms``, ``bpms_in_range``, ``nbpms`` and the ``Model`` methods
  (``cycle_to_start``, ``recount_bpms``, ``apply_initial_model_values``, ``knob_values``,
  ``close``). BPM selection uses ``lua_to_regex(accelerator.bpm_pattern)`` from
  ``accelmo.machine.patterns``.

Anything the backend cannot do raises ``NotImplementedError`` naming the feature, in the
model's constructor or in the engine's, never later. xtrack does this for backward
sequences, fitted ``pt`` and AC kickers.

**3. Write the engines.** In ``mycode/engines.py``:

.. code-block:: python

   SECOND_DERIVATIVES = False  # True only if second_order exists


   class TrackingEngine:
       def __init__(self, config, plan, init_knobs, *, worker_id, logfile=None): ...
       def set_knobs(self, knobs): ...
       def load_particles(self, ...): ...
       def set_pts(self, pt, first_batch, last_batch): ...
       def set_start_coords(self, ...): ...
       def set_turn_offset(self, turn_offset): ...
       def preflight(self): ...
       def track(self, batch, *, start_derivatives): ...  # -> TrackResult
       def track_plain(self, batch): ...  # loss only, no derivatives
       def begin_second_order(self): ...
       def second_order(self, batch, weighted_residuals): ...
       def close(self): ...


   class ClosedOrbitEngine:
       def __init__(self, config, init_knobs, *, optics_names, orbit_coords, worker_id,
                    logfile=None, extra_knobs=None): ...
       # set_knobs, get_vars, set_vars, set_pt, set_warm_start, scale_globals, solve, close


   def open_model(accelerator, *, magnet_range, machine_state=None, b2_errors=None, ...): ...
   def closed_orbit_table(accelerator, magnet_strengths, pt, machine_state, columns): ...

The signatures are those of :mod:`accelmo.backend.protocol`; the shapes of ``TrackResult``
and ``ClosedSolution`` are in its docstrings and in `Backend interface`_. Start with the
tracking engine alone:

1. ``track_plain`` returns ``TrackResult(obs=...)`` with ``obs[o]`` of shape ``(P, N)``.
2. ``track`` adds ``d_dk[o]`` ``(P, K, N)`` and, with ``fit_start_coords``, ``d_dc0[o]``
   ``(P, 4, N)``. ``K`` is ``len(knob_names)``.
3. ``preflight`` tracks one particle and returns ``{"observed", "expected", "lost"}``; the worker checks the observation count against the expected one.
4. ``begin_second_order`` / ``second_order`` are optional. Without them leave
   ``SECOND_DERIVATIVES = False`` and the fitter uses Gauss-Newton.

A method the backend does not support is a method that raises ``NotImplementedError``
(``ClosedOrbitEngine.scale_globals`` in xtrack), not a silent no-op, except
``set_warm_start``, which may do nothing.

**4. Keep the derivatives exact.** The derivatives come from automatic differentiation or an
exact map derivative, never from finite differences (see `Sources of the gradient`_).

**5. Test it.** Copy these, change the backend name, and keep the tolerances:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Test
     - Checks
   * - ``tests/backend/test_backends_same_knobs.py``
     - ``mycode`` builds the same knobs, with the same names and lengths, as MAD-NG
   * - ``tests/mad/test_madng_xsuite_misalignment.py``
     - orbit and Jacobian columns agree with the reference finite difference
   * - ``tests/backend/test_xtrack_missing_madng_physics.py``
     - every known difference from MAD-NG is a strict ``xfail`` at the old bound, and the
       passing bound sits just above the measured residual

Where ``mycode`` physically differs from MAD-NG (fringes, edge models, integrator), record each
difference as an ``xfail`` and a row in a table like the one in `xtrack against MAD-NG 1.2.0`_.
Do not widen a tolerance to hide it.

**6. Run a fit.** Set ``Accelerator(backend="mycode")`` and run one controller test from
``tests/training/controller/``; compare ``relative_truth_errors`` with the MAD-NG numbers in
the test comments. ``backend="mixed"`` shows how two backends combine: ``mixed/engines.py``
holds a MAD-NG and an xtrack engine and sends ``track_plain`` to the second.

Checking a backend
------------------

Use the existing tests as the acceptance criteria.

1. **Jacobian.** Repeat ``tests/mad/test_madng_xsuite_misalignment.py`` with the new worker
   in place of MAD-NG: the orbit and the Jacobian columns must agree with the xsuite finite
   difference within the same 1e-3.
2. **Loss at the truth.** Run the pattern of ``tests/training/test_lhc_acd_pipeline.py``:
   the loss at the true strengths must be far below the loss at the nominal ones.
3. **Fit.** Run a controller test (``tests/training/controller/``) with Levenberg-Marquardt
   and compare ``relative_truth_errors`` with the MAD-NG values stored in the test comments.


xtrack backend requirements
---------------------------

``accelmo.backend.xtrack`` fits only knobs whose xsuite field is TPSA-capable. Measured on
xtrack 0.118.6 (``_float_or_tpsa_fields`` of each element class):

.. list-table::
   :header-rows: 1
   :widths: 16 34 50

   * - Element class
     - TPSA fields
     - Consequence
   * - ``Quadrupole``
     - ``k1``, ``k1s``
     - ``quad k1`` knobs supported (``<Q>.dk1l`` adds ``dk1l / L`` to ``k1``)
   * - ``Bend``, ``RBend``
     - ``k0``, ``k1``, ``k2``
     - ``bend k0`` knobs supported (``<B>.dk0l`` adds ``dk0l / L`` to ``k0``)
   * - ``Sextupole``, ``Octupole``
     - ``k2``, ``k2s`` / ``k3``, ``k3s``
     - Not wired yet (no family uses the thick field)
   * - ``Multipole`` (thin correctors, thin sextupoles)
     - none
     - No ``kick``, ``knl[n]`` or ``ksl[n]`` knobs; corrector kicks are machine state only
   * - Any element: ``shift_x``, ``shift_y``, ``rot_s_rad``
     - none
     - No misalignment knobs (``dx``, ``dy``, ``dz``, ``tilt``)
   * - ``Cavity``, AC kickers
     - none
     - No ``volt`` knobs, no AC-kicker tracking

Other requirements of the backend:

* TPSA tracking needs ``line.config.XTRACK_MULTIPOLE_NO_SYNRAD = True``: proton machines only.
* The TPSA kernels contain no aperture elements; the backend drops every ``Limit*`` element
  (MAD-NG tracks with a 100 m aperture).
* xsuite keeps no MAD-X kind; the backend reads each element's base kind from the
  sequence file declarations (``accelmo.backend.xtrack.sequence.madx_element_kinds``).
* A TPSA knob on a field outside ``_float_or_tpsa_fields`` (``tilt`` -> ``rot_s_rad``, AC-kicker
  ``volt``) raises ``NotImplementedError`` naming the knob, the field and the xtrack version.
  PSB cell grouping (quadrupoles and bends) and b2 errors are supported.
* Not supported: backward sequences (LHC beam 2), ``sdir = -1``, fitted ``pt``,
  LHC bend normalisation, tracking anchors (ACD/kicker markers), calibrated closed orbit, optics observables (closed orbit ``x, px, y, py`` only), a named
  range over more than one turn, and the momentum-reference table. Each raises
  ``NotImplementedError``.

Agreement with MAD-NG on PSB ring 3 (``tests/backend/test_xtrack_backend.py``,
``scratch_tmp/xt/compare_backends.py``):

* Knob names and observed BPMs: identical (48 quad knobs, 16 BPMs).
* Closed orbit from one corrector state: 5e-12 m vertical, 3e-13 m horizontal on ~1 mm; the
  corrector sign conventions agree.
* One-turn horizontal tracking: x 6e-10 m on 5 mm with MAD-NG's ``fshift`` off. The knob Jacobians
  differ by 3e-7 (quadrupole edge fringe, below).
* Vertical plane, off momentum (pt = 1e-3): 2.3e-9 m one-turn (MAD-NG 1.2.0 soft-edge term,
  below). The 3e-7 m one-turn y difference and 3e-4 relative d(y)/d(y0) difference
  once attributed to the MAD-NG 1.1.15 quadrupole map came from the xsuite zero-voltage
  cavities (0.943 m each, eight in PSB ring 3), whose drift is not exact; the model now
  replaces them by exact drifts. Not rerun with the 1.1.15 binary.
* Closed orbit with quad knobs at ±2e-3 and correctors on: 1e-4 relative. The knob enters
  MAD-NG as ``dknl[2]`` and xsuite as a thick ``k1`` change, which are different maps.


xtrack against MAD-NG 1.2.0
---------------------------

MAD-NG 1.2.0 models three effects that xtrack (0.119.3) does not. Each is a strict xfail in
``tests/backend/test_xtrack_missing_madng_physics.py`` at the bound the codes met before
1.2.0, so the suite fails when xtrack gains the effect and the workaround can go.

.. list-table::
   :header-rows: 1
   :widths: 18 30 28 24

   * - Effect
     - Size on PSB ring 3
     - Switch
     - Handling
   * - Orbit shift of the dipole soft edge (``fshift``, ``fshiftx``; release notes of 1.2.0,
       with finite ``fint`` and ``hgap``)
     - 2e-7 m after one turn on a 1 mm orbit; about 1e-4 m in the 200-turn tracking tests
     - ``Accelerator(dipole_fshift=False)``: ``MadInterface`` calls
       ``disable_dipole_fshift()`` (``fshift = fshiftx = 0`` on every bend, with a warning)
     - Comparisons with xtrack build their accelerators with ``dipole_fshift=False``.
       ``test_madng_fshift_not_in_xtrack``
   * - Soft-edge term of order k0\ :sup:`2` of the dipole fringe (generator
       ``c4 y^3 py``, ``c4 = (q k0)^2 / (6 (1 + delta)^2``)
     - dy 5.8e-11 m per turn at y = 1 mm; 2e-8 m after 200 turns, up to 4e-6 m with the
       ACD amplitude
     - None: only a hard edge (``fint = 0`` or ``hgap = 0`` in both codes) removes it
     - Per-plane tolerances (``SOFT_EDGE_TOL``) in the passing comparisons.
       ``test_madng_soft_edge_y3_not_in_xtrack``, ``test_madng_soft_edge_not_in_xtrack_plain``
   * - k1 derivative of the quadrupole edge fringe in the TPSA map
     - A single quadrupole (k1 = 0.8, 0.6 m): TPSA and central differences differ by 5e-9 in
       d(x, px, y, py)/d(k1), each edge keeps about half of its fringe derivative; 1e-12 with
       the fringe off. PSB ring 3: knob Jacobians off by 3e-7
     - ``Accelerator(quadrupole_fringe=False)`` removes the fringe in both codes
     - The tracked coordinates are correct; only the Jacobian of the xtrack backend is
       affected. ``test_xtrack_jacobian_matches_madng``, ``test_xtrack_derivatives_equal_its_differences``,
       ``test_quadrupole_tpsa_derivative_with_fringe``

The bend edge has the same defect for ``k0``: with ``edge="linear"`` or ``"full"`` the xtrack
closed-orbit Jacobian of a PSB bend ``dk0l`` knob differs from its own central differences by
4.3e-4 on 5.9 (1.7e-3 on 11.7 for a grouped cell knob), and by 3.8e-9 with the edges suppressed;
MAD-NG matches its differences to 5e-9 (``scratch_tmp/speed_audit/bend_jac_fd.py``,
``test_grouped_bend_orbit_jacobian_matches_madng``, strict xfail in
``tests/backend/test_xtrack_tpsa_knob_families.py``).

MAD-NG's own derivatives are exact with the quadrupole fringe on
(``test_madng_derivatives_equal_its_differences``), and the xtrack TPSA derivative without
the fringe is exact (``test_quadrupole_tpsa_derivative_without_fringe``).

The first and third rows come from the configuration, not the code: ``dipole_fshift`` and
``quadrupole_fringe`` are accelmo accelerator arguments (``quadrupole_fringe`` is true for PSB).
``MadInterface`` applies them to the MAD-NG sequence on creation; the xtrack model reads
``quadrupole_fringe`` to enable the quadrupole edges.


Static sequence (MAD-NG)
------------------------

Each MAD-NG engine calls ``make_sequence_static`` once the machine state and knobs are installed.
It replaces every deferred strength of the loaded sequence (``k1 := kqf``) by its current value,
so tracking reads numbers instead of evaluating expressions.

Kept deferred:

* values that follow a fitted knob;
* values that follow a variable named in ``live_variables``, the closed-orbit engine's list of
  everything later passed to ``set_vars`` (the POCO workers pass every name of their series'
  machine and reference states). Dependence is found by changing all of them at once and seeing
  which values move.

Consequences:

* Changing any other variable has no effect on the sequence. ``set_vars`` and ``scale_globals``
  raise ``ValueError`` for a name outside ``live_variables``. Code writing ``MADX`` variables
  directly (tune matching, for example) must run before the engine is built.
* The elements are shared with the ``MADX`` environment, so they are static there too.
* To change something else later, add it to ``live_variables`` and build a new engine.

The xtrack backend keeps its expressions: xtrack evaluates them when a variable is set, not while
tracking.


Speed-ups and their evidence
----------------------------

Each speed-up is exact (the result is unchanged up to float roundoff) or was removed. Measured on
cs-ccr-optics1, one thread, MAD-NG 1.2.0, PSB ring 3 and LHC beam 1
(``scratch_tmp/SPEED_AUDIT_REPORT.md``).

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Speed-up
     - Change when switched off
     - Gain
   * - Static sequence (MAD-NG, see below)
     - None (identical values and Jacobians)
     - LHC closed orbit 22 % (37 % loss-only), one pass 14 % (28 %) on cs-ccr-dev3; PSB less
   * - Loss-only plain tracking (``track_plain``)
     - None
     - PSB ACD 25 %; LHC one pass 2.4x
   * - Orbit-only closed orbit (``cofind`` and one parametric track, no ``twiss``)
     - 4e-15 in the Jacobian
     - PSB 4x, LHC 28x
   * - Malloc settings of the MAD-NG process (``MAD_MALLOC_ENV``)
     - None
     - Not measurable on the PSB ACD Hessian (8.2 s either way)
   * - ``mixed`` backend (xtrack for ``track_plain``)
     - Not exact: 2e-8 m in y after 50 turns on a 1e-2 m signal (MAD-NG soft-edge term)
     - 10-20x on the loss-only points

MAD-NG tracks every script, the Hessian included, with ``method = 6``
(``accelmo.backend.madng.scripts.TRACK_METHOD``): ``method = 4`` for the Hessian or for the LHC
sextupoles gave no measurable gain.
