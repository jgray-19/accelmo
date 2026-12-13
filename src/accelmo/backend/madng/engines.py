"""MAD-NG tracking and closed-orbit engines (see :mod:`accelmo.backend.protocol`).

Each engine owns one MAD-NG process. Derivatives come from the knobs installed as TPSA
parameters on the sequence.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
from pymadng_utils.mad.ac_kickers import (
    bind_ac_kicker_volts,
    set_ac_kicker_freqs,
    shift_ac_kicker_phase,
)

from accelmo.backend.madng.machine_state import get_vars, set_vars
from accelmo.backend.madng.scripts import (
    CLOSED_ORBIT_SCRIPT,
    OPTIMISE_FOR_TRACKING,
    PARTICLE_MAPS,
    PYTHON_IN_MAD,
    SCALE_GLOBALS,
    SECOND_ORDER,
    SECOND_ORDER_REBUILD,
    TRACK_METHOD,
    TRACKING,
    TRACKING_OBSERVABLES,
)
from accelmo.backend.madng.session import MadInterface
from accelmo.backend.protocol import ClosedSolution, SecondOrderBlocks, TrackResult

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from pathlib import Path

    from pymadng import MAD

    from accelmo.backend.protocol import TrackRequest
    from accelmo.fitting.worker import WorkerConfig
    from accelmo.machine.accelerators import Accelerator
    from accelmo.machine.machine_state import MachineState

LOGGER = logging.getLogger(__name__)

#: Sequence end marker: its twiss row carries the full-turn phase advance, the tune.
END_MARKER = "$end"
#: MAD-NG turn counter at the first AC-kicker pass, forward and backward.
FIRST_AC_TURN = 1
#: See :attr:`accelmo.backend.protocol.Backend.SECOND_DERIVATIVES`.
SECOND_DERIVATIVES = True
#: LuaJIT limits raised from their defaults so more of MAD-NG's tracking loop compiles (maxmcode KB).
JIT_LIMITS = (
    "maxrecord=16000",
    "maxirconst=8000",
    "maxsnap=2000",
    "maxtrace=20000",
    "maxmcode=65536",
    "loopunroll=60",
)


def raise_jit_limits(mad: MAD) -> None:
    """Apply :data:`JIT_LIMITS` to a worker's MAD-NG process."""
    mad.send(f"jit.opt.start({', '.join(repr(limit) for limit in JIT_LIMITS)})")


def make_sequence_static(mad: MAD, live_variables: Sequence[str]) -> None:
    """Make numbers of deferred values following no knob or live variable; drop elements that never act."""
    mad["live_variables"] = list(live_variables)
    mad.send(OPTIMISE_FOR_TRACKING.read_text())


class TrackingEngine:
    """MAD-NG ``track`` of one batch of TPSA maps, one map per particle."""

    def __init__(
        self,
        config: WorkerConfig,
        plan: TrackRequest,
        init_knobs: Mapping[str, float],
        *,
        worker_id: int,
        logfile: Path | None = None,
    ) -> None:
        self.plan = plan
        self.worker_id = worker_id
        self.session = MadInterface.for_worker(config, init_knobs, logfile, plan.geometry)
        raise_jit_limits(self.session.mad)
        self.knob_names = self.session.knob_names
        self.nbpms = self.session.worker_nbpms
        mad = self.session.mad
        accelerator = config.accelerator
        mad["batch_size"] = plan.batch_size
        mad["num_batches"] = plan.num_batches
        mad["optimise_energy"] = accelerator.optimise_energy
        mad["tracking_range"] = (
            False if plan.geometry.tracking_range is None else plan.geometry.tracking_range
        )
        mad["track_method"] = TRACK_METHOD
        if set(plan.observables) - set(TRACKING_OBSERVABLES) or not plan.observables:
            raise ValueError(f"Unsupported tracking observables: {plan.observables}")
        mad["observables"] = list(plan.observables)
        mad["n_run_turns"] = plan.geometry.n_turns
        mad["closure_marker"] = (
            False if plan.geometry.closure_marker is None else plan.geometry.closure_marker
        )
        if accelerator.has_ac_kickers:
            freqs = accelerator.ac_kicker_freqs(plan.file_index)
            volt_knobs = accelerator.ac_kicker_volt_knobs(plan.file_index)
            if volt_knobs is not None:
                bind_ac_kicker_volts(mad, volt_knobs)
            # Backward MAD turn t acts as forward turn 2 FIRST_AC_TURN - t (phase reversed).
            sdir = plan.geometry.sdir
            set_ac_kicker_freqs(mad, (sdir * freqs[0], sdir * freqs[1]))
            self.set_turn_offset(plan.turn_offset)
        self._install_knob_parameters()
        make_sequence_static(mad, [])
        #: Knobs are plain numbers (after :meth:`track_plain`) until the next TPSA call.
        self._plain = False

    def set_turn_offset(self, turn_offset: int) -> None:
        """See :meth:`accelmo.backend.protocol.TrackingEngine.set_turn_offset`."""
        backward = self.plan.geometry.sdir < 0
        shift = -(turn_offset + 2 * FIRST_AC_TURN) if backward else turn_offset
        shift_ac_kicker_phase(self.session.mad, shift)

    def _install_knob_parameters(self) -> None:
        """Knobs as TPSA parameters; a validation engine tracks numbers only."""
        mad = self.session.mad
        mad["derivatives"] = not self.plan.validation
        if self.plan.validation:
            mad.send("da_x0_base = damap{nv=6, np=0, mo=1, po=1}")
            return
        self.session.fitted_knobs_without_pt()
        self.session.create_base_damap(knob_order=1)
        mad.send("knob_map = da_x0_base\nknobs_to_param()")

    def set_knobs(self, knobs: Mapping[str, float]) -> None:
        """See :meth:`accelmo.backend.protocol.TrackingEngine.set_knobs`."""
        self._ensure_tpsa()
        self.session.set_worker_knobs(knobs, plain=self.plan.validation)

    def _ensure_tpsa(self) -> None:
        if self._plain:
            self.session.mad.send("knobs_to_param()")
            self._plain = False

    def load_particles(
        self, init_coords: list[list[list[float]]], init_pts: list[list[float]]
    ) -> None:
        """One DA map per particle in each batch, at its start coordinates."""
        mad = self.session.mad
        mad.send("""
init_coords = python:recv()
init_pts = python:recv()
""")
        mad.send(init_coords).send(init_pts)
        mad.send(PARTICLE_MAPS.read_text())
        mad.send(TRACKING.read_text())

    def set_pts(self, pt: float, first_batch: int, last_batch: int) -> None:
        """See :meth:`accelmo.backend.protocol.TrackingEngine.set_pts`."""
        self.session.mad.send(f"""
local pt = python:recv()
for b = {first_batch + 1}, {last_batch + 1} do
    for i = 1, batch_size do
        da_x0_c[b][i].pt:set0(pt + init_pts[b][i])
    end
end
""").send(float(pt))

    def set_start_coords(
        self, x: np.ndarray, px: np.ndarray, y: np.ndarray, py: np.ndarray
    ) -> None:
        """Constant parts of x, px, y, py of every map; ``t``, ``pt`` and the DA coefficients stay."""
        mad = self.session.mad
        # N x 1 column matrices (binary protocol); a single MAD matrix index is linear.
        mad.send("""
new_x  = python:recv()
new_px = python:recv()
new_y  = python:recv()
new_py = python:recv()

local particle = 0
for batch=1,num_batches do
    for j=1,#da_x0_c[batch] do
        particle = particle + 1
        da_x0_c[batch][j].x:set0(new_x[particle])
        da_x0_c[batch][j].px:set0(new_px[particle])
        da_x0_c[batch][j].y:set0(new_y[particle])
        da_x0_c[batch][j].py:set0(new_py[particle])
    end
end
""")
        for values in (x, px, y, py):
            mad.send(np.asarray(values, dtype=np.float64).reshape(-1, 1))

    def preflight(self) -> dict[str, int | bool]:
        """See :meth:`accelmo.backend.protocol.TrackingEngine.preflight`."""
        self._ensure_tpsa()
        mad = self.session.mad
        mad.send("preflight()")
        return mad.recv()

    def track(self, batch: int, *, start_derivatives: bool) -> TrackResult:
        """See :meth:`accelmo.backend.protocol.TrackingEngine.track`."""
        self._ensure_tpsa()
        mad = self.session.mad
        observables = self.plan.observables
        mad.send(f"batch = {batch + 1}")
        if self.plan.validation:
            mad.send("track_validation()")
            return TrackResult(self._recv_observables())
        mad.send(f"track_derivatives({'true' if start_derivatives else 'false'})")
        loss_info: dict = mad.recv()
        obs = self._recv_observables()
        # MAD stores (points, knobs) rows; the result is (particles, knobs, points).
        d_dk = {o: np.stack(mad.recv(), axis=0).transpose(0, 2, 1) for o in observables}
        d_dc0 = (
            {o: np.stack(mad.recv(), axis=0) for o in observables} if start_derivatives else None
        )
        result = TrackResult(obs, d_dk, d_dc0, int(loss_info["n_lost"]), int(loss_info["n_total"]))
        if self.plan.geometry.closure_marker:
            result.closure = self._recv_closure()
            n = len(result.closure)
            result.closure_dk = np.asarray(mad.recv()).reshape(n, 2, 4, -1)
            result.closure_dc0 = np.asarray(mad.recv()).reshape(n, 2, 4, 4)
        return result

    def _recv_closure(self) -> np.ndarray:
        """``(particles, 2, 4)``: x, px, y, py at the closure marker's first pass, then at the end."""
        return np.asarray(self.session.mad.recv()).reshape(-1, 2, 4)

    def _recv_observables(self) -> dict[str, np.ndarray]:
        return {o: np.asarray(self.session.mad.recv()).squeeze(-1) for o in self.plan.observables}

    def track_plain(self, batch: int) -> TrackResult:
        """See :meth:`accelmo.backend.protocol.TrackingEngine.track_plain`."""
        mad = self.session.mad
        if not self._plain:
            mad.send("knobs_to_plain()")
            self._plain = True
        mad.send(f"batch = {batch + 1}")
        mad.send("track_plain()")
        loss_info: dict = mad.recv()
        obs = self._recv_observables()
        result = TrackResult(
            obs, n_lost=int(loss_info["n_lost"]), n_total=int(loss_info["n_total"])
        )
        if self.plan.geometry.closure_marker:
            result.closure = self._recv_closure()
        return result

    def begin_second_order(self) -> None:
        """See :meth:`accelmo.backend.protocol.TrackingEngine.begin_second_order`."""
        self._ensure_tpsa()
        self.session.mad.send(SECOND_ORDER_REBUILD.read_text())

    def second_order(
        self, batch: int, weighted_residuals: dict[str, np.ndarray]
    ) -> SecondOrderBlocks:
        """See :meth:`accelmo.backend.protocol.TrackingEngine.second_order`."""
        self._ensure_tpsa()
        mad = self.session.mad
        observables = self.plan.observables
        mad.send(f"batch = {batch + 1}")
        mad.send(SECOND_ORDER.read_text())
        for observable in observables:
            mad.send(np.ascontiguousarray(weighted_residuals[observable], dtype=np.float64))
        knob_knob = np.asarray(mad.recv())
        knob_start = np.asarray(mad.recv()).reshape(-1, len(knob_knob), 4)
        start_start = np.asarray(mad.recv()).reshape(-1, 4, 4)
        return SecondOrderBlocks(knob_knob, knob_start, start_start)

    def close(self) -> None:
        """Close the MAD-NG process."""
        self.session.silence()


def read_orbit_only(mad: MAD, n_coords: int, n_knobs: int):
    """BPM names, orbit values and Jacobian after ``compute_closed_orbit``."""
    mad.send("send_orbit_only()")
    names = list(mad.recv())
    values = np.empty((n_coords, len(names)))
    jacobian = np.empty((n_coords, len(names), n_knobs))
    columns = max(n_knobs, 1)  # MAD keeps one all-zero column when there are no knobs
    for i in range(n_coords):
        values[i] = np.asarray(mad.recv(), dtype=float).ravel()
        jacobian[i] = np.asarray(mad.recv(), dtype=float).reshape(len(names), columns)[:, :n_knobs]
    return names, values, jacobian


def _knob_monomial(index: int, n_knobs: int) -> str:
    """Parameter-monomial suffix selecting d/d(knob ``index``) in a trkopt name.

    ``gphys.nf_pk`` reads the ``_`` separator as the six phase-space slots, so only the
    parameter part belongs in the suffix.
    """
    return "0" * index + "1" + "0" * (n_knobs - index - 1)


class ClosedOrbitEngine:
    """Parametric closed orbit (``cofind`` + one ``track``) or closed twiss in MAD-NG.

    Optical functions and their knob derivatives come from twiss's ``trkopt`` columns; the
    orbit coordinates from the saved map (``mad_scripts/closed_orbit``). With ``extra_knobs``
    (calibration fits) those zero-valued knobs follow the magnet knobs and ``pt`` is never fitted.
    """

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
        observe_end: bool = False,
        live_variables: Sequence[str] = (),
    ) -> None:
        del worker_id
        self.session = MadInterface.for_worker(config, init_knobs, logfile)
        raise_jit_limits(self.session.mad)
        mad = self.session.mad
        if observe_end:
            self.session.observe_element(END_MARKER, unobserve_first=False)
        self.optics_names = list(optics_names)
        self.orbit_coords = list(orbit_coords)
        #: ``pt`` is fitted (as a parameter after the knobs) when MAD created it as a knob.
        self.fit_pt = "pt" in self.session.knob_names and extra_knobs is None
        if extra_knobs is not None:
            if extra_knobs:
                mad.send("\n".join(f"loaded_sequence['{knob}'] = 0" for knob in extra_knobs))
            mad["knob_names"] = [n for n in mad["knob_names"] if n != "pt"] + list(extra_knobs)
        #: Parametric knobs in Jacobian column order (magnet knobs, then extra knobs).
        self.knob_names = self.session.fitted_knobs_without_pt()
        self.n_knobs = len(self.knob_names)
        self._value_columns = [f"{name}_" for name in self.optics_names]
        self._derivative_columns = [
            f"{name}_{_knob_monomial(i, self.n_knobs)}"
            for name in self.optics_names
            for i in range(self.n_knobs)
        ]
        mad["optics_columns"] = self._value_columns + self._derivative_columns
        mad["orbit_coords"] = self.orbit_coords
        mad.send(CLOSED_ORBIT_SCRIPT)
        mad["orbit_method"] = config.accelerator.CLOSED_ORBIT_METHOD
        make_sequence_static(mad, live_variables)
        self._live = frozenset(live_variables)
        self._solver = "compute_closed_twiss()" if self.optics_names else "compute_closed_orbit()"
        #: Knobs are plain numbers (after a ``jacobian=False`` solve) until the next full solve.
        self._plain = False
        self._names: list[str] | None = None

    def set_knobs(self, knobs: Mapping[str, float]) -> None:
        """See :meth:`accelmo.backend.protocol.ClosedOrbitEngine.set_knobs`."""
        self.session.set_worker_knobs(knobs, plain=self._plain)

    def get_vars(self, names: Sequence[str]) -> dict[str, float]:
        """See :meth:`accelmo.backend.protocol.ClosedOrbitEngine.get_vars`."""
        return get_vars(self.session.mad, PYTHON_IN_MAD, list(names))

    def set_vars(self, values: Mapping[str, float]) -> None:
        """See :meth:`accelmo.backend.protocol.ClosedOrbitEngine.set_vars`."""
        self._require_live(values)
        set_vars(self.session.mad, values)

    def _require_live(self, names: Iterable[str]) -> None:
        static = sorted(set(names) - self._live)
        if static:
            raise ValueError(
                f"Not in live_variables, so static in the sequence: {', '.join(static[:10])}"
            )

    def set_pt(self, pt: float) -> None:
        """See :meth:`accelmo.backend.protocol.ClosedOrbitEngine.set_pt`."""
        self.session.mad.send("x0map.pt:set0(python:recv())").send(float(pt))

    def set_warm_start(self, key: str) -> None:
        """See :meth:`accelmo.backend.protocol.ClosedOrbitEngine.set_warm_start`."""
        self.session.mad.send(f"co_key = '{key}'")

    def _found(self, command: str, what: str) -> bool:
        mad = self.session.mad
        mad.send(command)
        try:
            found = mad.recv()
        except RuntimeError as exc:  # MAD raised: an unstable trial point
            LOGGER.warning("MAD error in the %s (%s)", what, exc)
            return False
        return bool(found)

    def _set_plain(self, *, plain: bool) -> None:
        """Switch the knobs between plain numbers and TPSA parameters (one MAD call per switch)."""
        if plain != self._plain:
            self.session.mad.send("knobs_to_plain()" if plain else "knobs_to_param()")
            self._plain = plain

    def solve(self, observables: Sequence[str], *, jacobian: bool = True) -> ClosedSolution | None:
        """See :meth:`accelmo.backend.protocol.ClosedOrbitEngine.solve`."""
        if not jacobian:
            return self._solve_plain(observables)
        self._set_plain(plain=False)
        if not self._found(self._solver, "closed-orbit solve"):
            return None
        mad = self.session.mad
        n_knobs = self.n_knobs
        if not self.optics_names:
            names, values, jac = read_orbit_only(mad, len(self.orbit_coords), n_knobs)
            rows = dict(zip(self.orbit_coords, zip(values, jac, strict=True), strict=True))
        else:
            columns = ["name", *self.orbit_coords, *self._value_columns, *self._derivative_columns]
            frame = mad.closed_tbl.to_df(columns=columns)
            names = list(frame["name"])
            n_bpms, n_optics = len(names), len(self.optics_names)
            optics_jacobian = (
                frame[self._derivative_columns]
                .to_numpy(dtype=float)
                .reshape(n_bpms, n_optics, n_knobs)
                .transpose(1, 0, 2)
            )
            rows = {
                name: (frame[column].to_numpy(dtype=float), optics_jacobian[i])
                for i, (name, column) in enumerate(zip(self.optics_names, self._value_columns))
            }
            if self.orbit_coords:
                mad.send("send_orbit_jacobian()")
                for coord in self.orbit_coords:
                    jac = np.asarray(mad.recv(), dtype=float).reshape(n_bpms, n_knobs)
                    rows[coord] = (frame[coord].to_numpy(dtype=float), jac)
        self._names = names
        return ClosedSolution(
            names,
            np.array([rows[name][0] for name in observables]),
            np.array([rows[name][1] for name in observables]),
        )

    def _solve_plain(self, observables: Sequence[str]) -> ClosedSolution | None:
        if self.optics_names:
            raise NotImplementedError("loss-only evaluation supports orbit observables only")
        if self._names is None:
            raise RuntimeError("loss-only orbit needs the BPM order from a prior full solve")
        self._set_plain(plain=True)
        if not self._found("compute_orbit_plain()", "loss-only orbit"):
            return None
        mad = self.session.mad
        rows = {coord: np.asarray(mad.recv(), dtype=float).ravel() for coord in self.orbit_coords}
        return ClosedSolution(self._names, np.array([rows[name] for name in observables]), None)

    def close(self) -> None:
        """Close the MAD-NG process."""
        self.session.silence()

    def scale_globals(self, scaled: Sequence[tuple[str, float, float, str]]) -> None:
        """Set each global ``name`` to the deferred ``kick * (gain + knob)``, so it follows the knob."""
        if not scaled:
            return
        self._require_live(name for name, _, _, _ in scaled)
        mad = self.session.mad
        mad["scale_names"] = [name for name, _, _, _ in scaled]
        mad["scale_knobs"] = [knob for _, _, _, knob in scaled]
        mad.send(SCALE_GLOBALS.read_text())
        mad.send(np.array([[kick, gain] for _, kick, gain, _ in scaled], dtype=np.float64))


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
) -> MadInterface:
    """Parent-side model: knob discovery and BPM lists."""
    return MadInterface(
        accelerator=accelerator,
        magnet_range=magnet_range,
        machine_state=machine_state,
        b2_errors=b2_errors,
        bad_bpms=bad_bpms,
        debug=debug,
        engine_logfile=engine_logfile,
        tracking_anchor_mode=anchor_mode,
        tracking_anchor_markers=list(anchor_markers),
        create_knobs=True,
    )


def closed_orbit_table(
    accelerator: Accelerator,
    magnet_strengths: Mapping[str, float] | None,
    pt: float,
    machine_state: MachineState | None,
    columns: Sequence[str],
):
    """Coupled twiss columns at every observed element, ``pt`` pinned on the initial condition."""
    iface = MadInterface(accelerator, machine_state=machine_state, create_knobs=True)
    try:
        if magnet_strengths:
            iface.update_knob_values(dict(magnet_strengths))
        iface.mad.send(
            f"local pt = {iface.py_name}:recv()\n"
            "moref = twiss{sequence=loaded_sequence, observe=1, X0={pt=pt}, coupling=true}"
        ).send(float(pt))
        frame = iface.mad.moref.to_df(columns=["name", *columns])
    finally:
        iface.close()
    return frame.set_index("name")[list(columns)]
