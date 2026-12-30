"""xtrack TPSA tracking and closed-orbit engines (see :mod:`accelmo.backend.protocol`).

The knobs are parameters of a ``madng_tpsa`` descriptor (``KnobParameters``). Tracking runs
one ``ParticlesTpsa`` per particle; the closed orbit is ``twiss(method="4d")`` plus one
parametric turn and the fixed-point shift ``d(orbit_s)/dk = R_s (I - R)^-1 P + P_s``.
"""

from __future__ import annotations

import logging
from importlib.metadata import version
from typing import TYPE_CHECKING

import madng_tpsa
import numpy as np
import xtrack.tpsa as xtpsa
from xtrack.tpsa import KnobParameters

from accelmo.backend.protocol import ClosedSolution, TrackResult
from accelmo.backend.xtrack.acd import track_acd  # noqa: F401
from accelmo.backend.xtrack.closed_orbit import COORD_INDEX, COORDS, ClosedOrbitSolver
from accelmo.backend.xtrack.model import XtrackModel
from accelmo.backend.xtrack.sequence import range_indices
from accelmo.backend.xtrack.starts import ParticleStarts

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from accelmo.backend.protocol import TrackGeometry, TrackRequest
    from accelmo.fitting.worker import WorkerConfig
    from accelmo.machine.accelerators import Accelerator
    from accelmo.machine.machine_state import MachineState

LOGGER = logging.getLogger(__name__)
#: One Yoshida-6 slice; LHC orbit responses match 128 kicks to 2e-11 relative.
CLOSED_ORBIT_MULTIPOLE_KICKS = 7
#: See :attr:`accelmo.backend.protocol.Backend.SECOND_DERIVATIVES`.
SECOND_DERIVATIVES = False
#: Gain step of the corrector-gain differences; the orbit is linear in a kick to far below this.
GAIN_STEP = 0.1
#: Knob suffix -> the element field it drives, for the fields xtrack holds as plain doubles only
#: (not in the element's ``_float_or_tpsa_fields``): such a knob cannot be a TPSA parameter.
NON_TPSA_KNOBS = {".tilt": "rot_s_rad", ".volt": "ACDipole volt"}


#: Scalars a track changes (a lost particle keeps state 0); a reset restores them from a blank one.
TRACKED_STATE = ("s", "at_element", "at_turn", "state", "time_s", "t_sim", "reference_turns")


class _ReusableParticle:
    """One ``ParticlesTpsa`` reset in place per start, which is cheaper than building a new one."""

    def __init__(self, model: XtrackModel, descriptor) -> None:
        ref = model.particle_ref
        self._kwargs = {
            "truncation_order": 1,
            "descriptor": descriptor,
            "zeta": 0.0,
            "p0c": ref.p0c[0],
            "mass0": ref.mass0,
            "q0": ref.q0,
        }
        self._blank = xtpsa.ParticlesTpsa(x=0.0, px=0.0, y=0.0, py=0.0, ptau=0.0, **self._kwargs)
        self._beta0 = float(self._blank._xobject.beta0)
        self._state = {name: getattr(self._blank._xobject, name) for name in TRACKED_STATE}
        self._particle = xtpsa.ParticlesTpsa(x=0.0, px=0.0, y=0.0, py=0.0, ptau=0.0, **self._kwargs)

    def at(self, coords: np.ndarray, pt: float) -> xtpsa.ParticlesTpsa:
        """The particle at ``coords`` (x, px, y, py) and ``pt`` with identity derivatives."""
        particle = self._particle
        for series, blank in zip(particle.components, self._blank.components, strict=True):
            series.clear()
            series.copy_from(blank)
        for name, value in zip(("x", "px", "y", "py"), coords, strict=True):
            particle.named_components[name].const_part = float(value)
        particle.named_components["pzeta"].const_part = pt / self._beta0
        for name, series in self._blank._extra_coords.items():
            particle._extra_coords[name].copy_from(series)
        for name, value in self._state.items():
            setattr(particle._xobject, name, value)
        particle.delta  # noqa: B018  # reading a derived coordinate refreshes delta, rvv, rpp
        return particle


def _monomials(n_knobs: int) -> np.ndarray:
    """Recorded per coordinate: the constant, the four start-coordinate terms, one per knob."""
    monomials = np.zeros((5 + n_knobs, 6 + n_knobs), dtype=np.uint8)
    monomials[1 + np.arange(4), np.arange(4)] = 1
    monomials[5 + np.arange(n_knobs), 6 + np.arange(n_knobs)] = 1
    return monomials


def _model(
    config: WorkerConfig, init_knobs: Mapping[str, float], geometry: TrackGeometry | None = None
) -> XtrackModel:
    """The worker's model: ``geometry``'s segment, cycled; the whole ring, uncycled, without it."""
    if geometry is not None and geometry.anchor_mode is not None:
        raise NotImplementedError("xtrack backend: no marker-anchored tracking")
    model = XtrackModel(
        config.accelerator,
        magnet_range=config.magnet_range,
        bpm_range="$start/$end" if geometry is None else geometry.bpm_range,
        bad_bpms=config.bad_bpms,
        machine_state=config.machine_state,
        initial_model_values=init_knobs,
        b2_errors=config.b2_errors,
    )
    if geometry is not None:
        model.cycle_to_start(geometry.cycle_target)
        model.recount_bpms()
    return model


class _Parametric:
    """Knob parameters on a model's line; ``values`` holds the constant parts."""

    def __init__(self, model: XtrackModel, names: list[str]) -> None:
        for name in names:
            for suffix, field in NON_TPSA_KNOBS.items():
                if suffix in name:
                    raise NotImplementedError(
                        f"xtrack {version('xtrack')} TPSA backend: knob {name!r} drives {field}, "
                        "which xtrack cannot hold as a TPSA parameter"
                    )
        self.model = model
        self.names = names
        self.descriptor = madng_tpsa.Descriptor(
            var_names=xtpsa.COORDS, order=1, param_names=names, param_order=1
        )
        self.values = model.knob_values()
        self.knobs = KnobParameters(model.line, self.descriptor) if names else None
        self.applied = False

    def set(self, knobs: Mapping[str, float]) -> None:
        for i, name in enumerate(self.names):
            if name in knobs:
                self.values[i] = float(knobs[name])
        if self.applied and self.knobs is not None:
            self.knobs.apply(list(self.values))

    def apply(self) -> None:
        if self.knobs is not None:
            self.knobs.apply(list(self.values))
            self.applied = True

    def plain(self) -> None:
        if self.knobs is not None and self.applied:
            self.knobs.apply_doubles(list(self.values))
        else:
            self.model.set_knob_values(dict(zip(self.names, self.values)))
        self.applied = False


class TrackingEngine(ParticleStarts):
    """One parametric ``ParticlesTpsa`` track per particle."""

    def __init__(
        self,
        config: WorkerConfig,
        plan: TrackRequest,
        init_knobs: Mapping[str, float],
        *,
        worker_id: int,
        logfile: Path | None = None,
    ) -> None:
        del worker_id, logfile
        if plan.geometry.sdir != 1 or config.accelerator.has_ac_kickers:
            raise NotImplementedError(
                "xtrack backend: backward tracking and AC kickers are not supported"
            )
        self.plan = plan
        self.model = _model(config, init_knobs, plan.geometry)
        self.knob_names = list(self.model.knob_names)
        line = self.model.line
        names = line.element_names
        if plan.geometry.tracking_range is None:
            self.ele_start, self.ele_stop, observed = 0, None, self.model.all_bpms
            self.nbpms = len(observed)
        else:
            if plan.geometry.n_turns != 1:
                raise NotImplementedError("xtrack backend: a named range is tracked for one turn")
            start, stop = range_indices(names, plan.geometry.tracking_range)
            self.ele_start, self.ele_stop = start, stop + 1
            inside = {name.upper() for name in names[start : stop + 1]}
            observed = [name for name in self.model.all_bpms if name in inside]
            self.nbpms = self.model.nbpms
        self.observed = [name.lower() for name in observed]
        self.params = _Parametric(self.model, [] if plan.validation else self.knob_names)
        self.params.apply()
        self.reusable = _ReusableParticle(self.model, self.params.descriptor)
        self.monomials = _monomials(len(self.params.names))

    def set_knobs(self, knobs: Mapping[str, float]) -> None:
        """See :meth:`accelmo.backend.protocol.TrackingEngine.set_knobs`."""
        self.params.set(knobs)

    def _track_one(self, coords: np.ndarray, pt: float) -> np.ndarray | None:
        """``(turns * points, coords, 5 + K)`` coefficients, or ``None`` when lost."""
        line = self.model.line
        particle = self.reusable.at(coords[:4], pt)
        try:
            line.track(
                particle,
                ele_start=self.ele_start,
                ele_stop=self.ele_stop,
                num_turns=self.plan.geometry.n_turns,
                multi_element_monitor_at=self.observed,
                monitor_monomials=dict.fromkeys(COORDS, self.monomials),
            )
        except RuntimeError as exc:
            LOGGER.debug("xtrack backend: particle lost (%s)", exc)
            return None
        record = np.asarray(line.tracker.record_multi_element_last_track.coefficients)
        n = len(self.monomials)
        turns = record[: self.plan.geometry.n_turns]
        return turns.reshape(-1, len(COORDS), n)

    def preflight(self) -> dict[str, int | bool]:
        """See :meth:`accelmo.backend.protocol.TrackingEngine.preflight`."""
        record = self._track_one(self.coords[0][0], float(self.pts[0][0]))
        expected = self.nbpms * self.plan.geometry.n_turns
        if record is None:
            return {"observed": 0, "expected": expected, "lost": True}
        return {"observed": len(record), "expected": expected, "lost": False}

    def track(self, batch: int, *, start_derivatives: bool) -> TrackResult:
        """See :meth:`accelmo.backend.protocol.TrackingEngine.track`."""
        coords, pts = self.coords[batch], self.pts[batch]
        n_points = self.nbpms * self.plan.geometry.n_turns
        n_knobs = len(self.params.names)
        records = np.full((len(coords), n_points, len(COORDS), 5 + n_knobs), np.nan)
        n_lost = 0
        for i, (start, pt) in enumerate(zip(coords, pts)):
            record = self._track_one(start, float(pt))
            if record is None:
                n_lost += 1
            else:
                records[i] = record
        observables = self.plan.observables
        obs = {o: records[:, :, COORD_INDEX[o], 0] for o in observables}
        if self.plan.validation:
            return TrackResult(obs, n_total=len(coords), n_lost=n_lost)
        d_dk = {o: records[:, :, COORD_INDEX[o], 5:].transpose(0, 2, 1) for o in observables}
        d_dc0 = (
            {o: records[:, :, COORD_INDEX[o], 1:5].transpose(0, 2, 1) for o in observables}
            if start_derivatives
            else None
        )
        return TrackResult(obs, d_dk, d_dc0, n_lost, len(coords))

    def track_plain(self, batch: int) -> TrackResult:
        """The parametric track, no cheaper here; callers read the observables only."""
        return self.track(batch, start_derivatives=False)

    def begin_second_order(self) -> None:
        """Second derivatives need MAD-NG's order-2 TPSA."""
        raise NotImplementedError(
            "the xtrack backend has no second derivatives: set "
            "TrackingParameters(uncertainty_hessian='gauss_newton')"
        )

    def second_order(self, batch, weighted_residuals):
        """See :meth:`begin_second_order`."""
        self.begin_second_order()

    def close(self) -> None:
        """Release the line."""
        self.model.close()


class ClosedOrbitEngine:
    """Closed orbit at the BPMs with its knob Jacobian (orbit observables only)."""

    def __init__(
        self,
        config: WorkerConfig,
        init_knobs: Mapping[str, float],
        *,
        optics_names: Sequence[str],
        orbit_coords: Sequence[str],
        worker_id: int,
        logfile: Path | None = None,
        extra_knobs: Sequence[str] | None = None,
        observe: Sequence[str] = (),
        live_variables: Sequence[str] = (),
    ) -> None:
        del worker_id, logfile, live_variables  # expressions cost nothing when tracking
        if observe:
            raise NotImplementedError("xtrack backend: rows at BPMs only (observe)")
        if optics_names:
            raise NotImplementedError("xtrack backend: closed orbit only (no optics)")
        self.model = _model(config, init_knobs)
        for configure in (
            self.model.line.configure_sextupole_model,
            self.model.line.configure_octupole_model,
        ):
            configure(
                model="drift-kick-drift-exact",
                integrator="yoshida-6",
                num_multipole_kicks=CLOSED_ORBIT_MULTIPOLE_KICKS,
            )
        self.orbit_coords = list(orbit_coords)
        self.knob_names = list(self.model.knob_names)
        self.fit_pt = False
        self.params = _Parametric(self.model, self.knob_names)
        self.solver = ClosedOrbitSolver(self.model, self.params, _monomials(len(self.knob_names)))
        #: Corrector-gain knobs, the Jacobian columns after the magnet knobs.
        self.gain_knobs = list(extra_knobs or ())
        self.knob_names += self.gain_knobs  # as MAD-NG: the workers count their columns
        self.scaled: dict[str, tuple[str, float]] = {}  # gain knob -> (global, kick)

    def set_knobs(self, knobs: Mapping[str, float]) -> None:
        """See :meth:`accelmo.backend.protocol.ClosedOrbitEngine.set_knobs`."""
        self.params.set(knobs)

    def get_vars(self, names: Sequence[str]) -> dict[str, float]:
        """See :meth:`accelmo.backend.protocol.ClosedOrbitEngine.get_vars`."""
        return self.model.get_vars(names)

    def set_vars(self, values: Mapping[str, float]) -> None:
        """See :meth:`accelmo.backend.protocol.ClosedOrbitEngine.set_vars`."""
        self.model.set_vars(values)

    def set_pt(self, pt: float) -> None:
        """See :meth:`accelmo.backend.protocol.ClosedOrbitEngine.set_pt`."""
        self.solver.pt = float(pt)

    def set_warm_start(self, key: str) -> None:
        """See :meth:`accelmo.backend.protocol.ClosedOrbitEngine.set_warm_start`."""
        self.solver.key = key

    def solve(self, observables: Sequence[str], *, jacobian: bool = True) -> ClosedSolution | None:
        """See :meth:`accelmo.backend.protocol.ClosedOrbitEngine.solve`."""
        solution = self.solver.solve(observables, jacobian=jacobian)
        if solution is None or not jacobian or not self.gain_knobs:
            return solution
        # xsuite's thin correctors take no TPSA parameter, hence differences
        columns = np.zeros((*solution.jacobian.shape[:2], len(self.gain_knobs)))
        for i, knob in enumerate(self.gain_knobs):
            if knob not in self.scaled:
                continue
            name, kick = self.scaled[knob]
            value = self.model.get_vars([name])[name]
            orbits = []
            for sign in (1, -1):
                self.model.set_vars({name: value + sign * GAIN_STEP * kick})
                orbits.append(self.solver.solve(observables, jacobian=False))
            self.model.set_vars({name: value})
            if None in orbits:
                return None
            columns[:, :, i] = (orbits[0].values - orbits[1].values) / (2 * GAIN_STEP)
        return ClosedSolution(
            solution.names, solution.values, np.concatenate([solution.jacobian, columns], axis=2)
        )

    def scale_globals(self, scaled: Sequence[tuple[str, float, float, str]]) -> None:
        """Set each global ``name`` to ``kick * gain`` and note the gain knob that scales it."""
        self.model.set_vars({name: kick * gain for name, kick, gain, _ in scaled})
        self.scaled = {knob: (name, kick) for name, kick, _, knob in scaled}

    def close(self) -> None:
        """Release the line."""
        self.model.close()


def open_model(
    accelerator: Accelerator,
    *,
    magnet_range: str,
    machine_state: MachineState | None = None,
    b2_errors: Path | None = None,
    bad_bpms: list[str] | None = None,
    debug: bool = False,
    engine_logfile: Path | None = None,
    anchor_mode: str | None = None,
    anchor_markers: Sequence[str] = (),
) -> XtrackModel:
    """See :meth:`accelmo.backend.protocol.Backend.open_model`."""
    del debug, engine_logfile
    if b2_errors is not None or anchor_mode is not None or anchor_markers:
        raise NotImplementedError(
            "xtrack backend: b2 errors and tracking anchors are not supported"
        )
    return XtrackModel(
        accelerator, magnet_range=magnet_range, bad_bpms=bad_bpms, machine_state=machine_state
    )


def closed_orbit_table(accelerator, magnet_strengths, pt, machine_state, columns):
    """Not implemented for xtrack."""
    raise NotImplementedError("xtrack backend: the momentum reference table is not implemented")
