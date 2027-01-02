"""MAD-NG tracking and closed-orbit engines (see :mod:`accelmo.backend.protocol`).

Each engine owns one MAD-NG process. Derivatives come from the knobs installed as TPSA
parameters on the sequence.
"""

from __future__ import annotations

import logging
import re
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
    OPTICS_SCRIPT,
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
from accelmo.backend.protocol import END_MARKER, ClosedSolution, SecondOrderBlocks, TrackResult

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from pathlib import Path

    from pymadng import MAD

    from accelmo.backend.protocol import TrackRequest
    from accelmo.fitting.worker import WorkerConfig
    from accelmo.machine.accelerators import Accelerator
    from accelmo.machine.knobs import KnobMember
    from accelmo.machine.machine_state import MachineState

LOGGER = logging.getLogger(__name__)

#: A resonance driving term with the wanted part of its complex value, e.g. ``f1001i``.
RDT_PART = re.compile(r"f\d{4}[ri]")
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


def read_orbit_only(mad: MAD, n_coords: int, n_knobs: int, fit_pt: bool = False):
    """BPM names, orbit values and Jacobian (``pt`` column last) after ``compute_closed_orbit``."""
    mad.send("send_orbit_only()")
    names = list(mad.recv())
    values = np.empty((n_coords, len(names)))
    jacobian = np.empty((n_coords, len(names), n_knobs + fit_pt))
    columns = max(n_knobs, 1)  # MAD keeps one all-zero column when there are no knobs
    for i in range(n_coords):
        values[i] = np.asarray(mad.recv(), dtype=float).ravel()
        jac = np.asarray(mad.recv(), dtype=float).reshape(len(names), columns)
        jacobian[i, :, :n_knobs] = jac[:, :n_knobs]
        if fit_pt:
            jacobian[i, :, n_knobs] = np.asarray(mad.recv(), dtype=float).ravel()
    return names, values, jacobian


def _complex_part(name: str) -> tuple[str, str]:
    """MAD-NG function and array part of an optics name: ``f1001r`` is the real part of ``f1001``."""
    if RDT_PART.fullmatch(name):
        return name[:-1], "real" if name.endswith("r") else "imag"
    return name, "real"


def _knob_monomial(index: int, n_knobs: int) -> str:
    """Parameter-monomial suffix selecting d/d(knob ``index``) in a trkopt name.

    ``gphys.nf_pk`` reads the ``_`` separator as the six phase-space slots, so only the
    parameter part belongs in the suffix.
    """
    return "0" * index + "1" + "0" * (n_knobs - index - 1)


class _RingEngine:
    """A MAD-NG process holding the closed ring with its knobs as parameters of ``x0map``.

    With ``extra_knobs`` those zero-valued knobs follow the magnet knobs and ``pt`` is never fitted.
    """

    #: Order of the parametric map and the script solving it.
    MAP_ORDER: int
    SCRIPT: str

    def __init__(
        self,
        config: WorkerConfig,
        init_knobs: Mapping[str, float],
        logfile: Path | None,
        observe: Sequence[str],
    ) -> None:
        self.session = MadInterface.for_worker(config, init_knobs, logfile)
        raise_jit_limits(self.session.mad)
        for name in observe:
            self.session.observe_element(name, unobserve_first=False)
        #: Knobs are plain numbers (after a plain solve) until the next full solve.
        self._plain = False

    def _install(
        self,
        config: WorkerConfig,
        extra_knobs: Sequence[str] | None,
        live_variables: Sequence[str],
        columns: Sequence[str],
        orbit_coords: Sequence[str],
    ) -> None:
        """Make the knobs TPSA parameters and load :attr:`SCRIPT`."""
        mad = self.session.mad
        if extra_knobs is not None:
            if extra_knobs:
                mad.send("\n".join(f"loaded_sequence['{knob}'] = 0" for knob in extra_knobs))
            mad["knob_names"] = [n for n in mad["knob_names"] if n != "pt"] + list(extra_knobs)
        #: Parametric knobs in Jacobian column order (magnet knobs, then extra knobs).
        self.knob_names = self.session.fitted_knobs_without_pt()
        self.n_knobs = len(self.knob_names)
        mad["optics_columns"] = list(columns)
        mad["orbit_coords"] = list(orbit_coords)
        mad["map_order"] = self.MAP_ORDER
        mad["fit_pt"] = self.fit_pt
        mad.send(self.SCRIPT)
        mad["orbit_method"] = config.accelerator.CLOSED_ORBIT_METHOD
        make_sequence_static(mad, live_variables)
        self._live = frozenset(live_variables)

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


class ClosedOrbitEngine(_RingEngine):
    """Parametric closed orbit in MAD-NG: ``cofind`` and one parametric ``track``."""

    MAP_ORDER = 1
    SCRIPT = CLOSED_ORBIT_SCRIPT

    def __init__(
        self,
        config: WorkerConfig,
        init_knobs: Mapping[str, float],
        *,
        orbit_coords: Sequence[str],
        worker_id: int,
        logfile: Path | None = None,
        extra_knobs: Sequence[str] | None = None,
        live_variables: Sequence[str] = (),
    ) -> None:
        del worker_id
        super().__init__(config, init_knobs, logfile, ())
        self.orbit_coords = list(orbit_coords)
        #: ``pt`` is fitted (as a common shift of every measurement's momentum) when MAD created it as a knob.
        self.fit_pt = "pt" in self.session.knob_names
        self._install(config, extra_knobs, live_variables, (), self.orbit_coords)
        self._names: list[str] | None = None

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
        if not self._found("compute_closed_orbit()", "closed-orbit solve"):
            return None
        names, values, jac = read_orbit_only(
            self.session.mad, len(self.orbit_coords), self.n_knobs, self.fit_pt
        )
        rows = dict(zip(self.orbit_coords, zip(values, jac, strict=True), strict=True))
        self._names = names
        return ClosedSolution(
            names,
            np.array([rows[name][0] for name in observables]),
            np.array([rows[name][1] for name in observables]),
        )

    def _solve_plain(self, observables: Sequence[str]) -> ClosedSolution | None:
        if self._names is None:
            raise RuntimeError("loss-only orbit needs the BPM order from a prior full solve")
        self._set_plain(plain=True)
        if not self._found("compute_orbit_plain()", "loss-only orbit"):
            return None
        mad = self.session.mad
        rows = {coord: np.asarray(mad.recv(), dtype=float).ravel() for coord in self.orbit_coords}
        return ClosedSolution(self._names, np.array([rows[name] for name in observables]), None)


class OpticsEngine(_RingEngine):
    """MAD-NG's parametric closed ``twiss``: optics and closed orbit with their knob derivatives.

    ``optics_names`` are MAD-NG optical functions (``f1001r``, ``f1001i``: the parts of a driving
    term), read with their derivatives from twiss's ``trkopt`` columns. ``observe`` adds rows at
    elements that are not BPMs; at the sequence end ``$end`` the phase advance is the tune.
    """

    MAP_ORDER = 2
    SCRIPT = OPTICS_SCRIPT

    def __init__(
        self,
        config: WorkerConfig,
        init_knobs: Mapping[str, float],
        *,
        optics_names: Sequence[str],
        orbit_coords: Sequence[str] = (),
        logfile: Path | None = None,
        extra_knobs: Sequence[str] | None = None,
        observe: Sequence[str] = (),
        live_variables: Sequence[str] = (),
    ) -> None:
        super().__init__(config, init_knobs, logfile, observe)
        self.optics_names = list(optics_names)
        #: MAD-NG function and part (``.real`` or ``.imag``) of each optics name.
        self._parts = [_complex_part(name) for name in self.optics_names]
        functions = list(dict.fromkeys(function for function, _ in self._parts))
        self.orbit_coords = list(orbit_coords)
        self.fit_pt = False
        if "pt" in self.session.knob_names:
            raise ValueError("Optics have no pt derivative: pt cannot be fitted")
        n_knobs = len(extra_knobs or ()) + len(self.session.knob_names)
        #: ``trkopt`` columns of each function: its value, then its knob derivatives.
        self._columns = {
            f: [f"{f}_", *(f"{f}_{_knob_monomial(i, n_knobs)}" for i in range(n_knobs))]
            for f in functions
        }
        columns = [column for group in self._columns.values() for column in group]
        self._install(config, extra_knobs, live_variables, columns, self.orbit_coords)

    def solve(self, observables: Sequence[str]) -> ClosedSolution | None:
        """``observables`` (optics and orbit coordinates) at every row; ``None`` if the orbit is lost."""
        if not self._found("compute_closed_twiss()", "closed twiss"):
            return None
        mad = self.session.mad
        columns = [column for group in self._columns.values() for column in group]
        frame = mad.closed_tbl.to_df(columns=["name", *self.orbit_coords, *columns])
        names = list(frame["name"])
        tables = {f: frame[group].to_numpy() for f, group in self._columns.items()}
        rows = {}
        for name, (function, part) in zip(self.optics_names, self._parts, strict=True):
            table = getattr(tables[function], part).astype(float)
            rows[name] = (table[:, 0], table[:, 1:])
        if self.orbit_coords:
            mad.send("send_orbit_jacobian()")
            # The orbit hook is not called at the sequence end: no orbit slopes there.
            tracked = [i for i, name in enumerate(names) if name != END_MARKER]
            for coord in self.orbit_coords:
                jac = np.full((len(names), self.n_knobs), np.nan)
                jac[tracked] = np.asarray(mad.recv(), dtype=float).reshape(-1, self.n_knobs)
                rows[coord] = (frame[coord].to_numpy(dtype=float), jac)
        return ClosedSolution(
            names,
            np.array([rows[name][0] for name in observables]),
            np.array([rows[name][1] for name in observables]),
        )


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


#: Largest distance of a stable one-turn matrix's eigenvalues from the unit circle.
UNIT_CIRCLE_TOLERANCE = 1e-6
#: Fitted knobs carried as parameters at a time by the tune derivative.
SECTOR_KNOBS = 6
SECTOR_SCRIPT = r"""
local cofind, damap, track in MAD
local _C in MAD
local COORDS = {'x', 'px', 'y', 'py'}
-- One turn about the closed orbit, cut at the exits of the elements in ``last``. Every sector restarts from the
-- identity on the orbit with its own knobs (``knobs[sector]``) as parameters: rows (sector, output, c), c = 0
-- without a coordinate; columns 1, z1..z4, parameters.
function parametric_sector_maps(last, knobs, n_slots)
  local _, co = cofind { sequence=loaded_sequence, X0={pt=sector_pt}, method=6, cotol=1e-12, save=false }
  if co[1].status ~= 'stable' then py:send(false) return end
  local slots = {}
  for i = 1, n_slots do slots[i] = 'slot' .. i end
  local base = damap { nv=6, np=n_slots, mo=2, po=1, pn=slots }
  local X = base:copy()
  X:set0(co[1]:get0())
  local at, sector = {}, 1
  local function load_knobs()
    for i, k in ipairs(knobs[sector]) do at[k] = loaded_sequence[k] ; loaded_sequence[k] = at[k] + base[slots[i]] end
  end
  local function unload_knobs()
    for k, v in pairs(at) do loaded_sequence[k] = v end
    at = {}
  end
  local out = MAD.matrix(20 * #knobs, 5 + n_slots)
  local function store(m)
    for r, o in ipairs(COORDS) do for c = 0, 4 do
      local row = 20 * (sector - 1) + 5 * (r - 1) + c + 1
      local function get(j)
        local mono = {0, 0, 0, 0, 0, 0}
        if c > 0 then mono[c] = 1 end
        if j then for i = #mono + 1, j do mono[i] = 0 end mono[j] = mono[j] + 1 end
        return m[o]:get(mono) * (j == c and 2 or 1)
      end
      out:set(row, 1, get())
      for j = 1, 4 do out:set(row, 1 + j, get(j)) end
      for k = 1, #knobs[sector] do out:set(row, 5 + k, get(6 + k)) end
    end end
  end
  local function cut(elm, mflw, _, slc)
    if slc ~= -2 or elm.name ~= last[sector] then return end  -- -2: after the tilt and misalignment frames
    local m = mflw[1]
    store(m)
    unload_knobs()
    for _, o in ipairs{'x', 'px', 'y', 'py', 't', 'pt'} do
      local orbit = m[o]:get0()
      _C.mad_tpsa_copy(base[o], m[o])
      m[o]:set0(orbit)
    end
    sector = sector + 1
    load_knobs()
  end
  load_knobs()
  local ok, tbl, mflw = pcall(track, { sequence=loaded_sequence, X0=X, method=6, nturn=1, save=false, atexit=cut })
  unload_knobs()
  if not ok then error(tbl) end
  if sector ~= #knobs then error('tune sectors: cut ' .. sector .. ' of ' .. #knobs) end
  store(mflw[1])
  py:send(out)
end
"""


def _knob_sectors(
    members: Sequence[KnobMember], names: Sequence[str]
) -> tuple[list[str], list[list[str]]]:
    """Cut the ring so that every sector's elements carry at most :data:`SECTOR_KNOBS` of ``names``.

    Returns the last element of every sector but the final one, and each sector's knobs. A knob
    shared between magnets is in every sector that has one of them.
    """
    wanted = set(names)
    by_element: dict[str, list[str]] = {}
    for member in members:
        if member.knob in wanted:
            by_element.setdefault(member.element, []).append(member.knob)
    last, sectors, previous = [], [[]], None
    for element, knobs in by_element.items():
        new = [k for k in dict.fromkeys(knobs) if k not in sectors[-1]]
        if sectors[-1] and len(sectors[-1]) + len(new) > SECTOR_KNOBS:
            last.append(previous)
            sectors.append(list(dict.fromkeys(knobs)))
        else:
            sectors[-1] += new
        previous = element
    return last, sectors


def _join_sectors(
    sectors: np.ndarray, knobs: Sequence[Sequence[str]], names: Sequence[str]
) -> np.ndarray:
    """The turn's ``(4, 1 + 4, 1 + 4 + n)`` derivatives in (1, z, knobs) from those of its sectors in series."""
    column = {name: i for i, name in enumerate(names)}
    before = [np.eye(4)]
    for sector in sectors:
        before.append(sector[:, 1:, 0] @ before[-1])
    turn = np.zeros((4, 5, 5 + len(names)))
    turn[:, 0, 0] = sectors[-1][:, 0, 0]
    # first and second derivatives, in its start, of the ring after the sector
    after, curve = np.eye(4), np.zeros((4, 4, 4))
    for sector, own, start in zip(sectors[::-1], knobs[::-1], before[-2::-1], strict=True):
        matrix, second = sector[:, 1:, 0], sector[:, 1:, 1:5]
        columns = [5 + column[k] for k in own]
        shift, slope = sector[:, 0, 5 : 5 + len(own)], sector[:, 1:, 5 : 5 + len(own)]
        turn[:, 0, columns] += after @ shift
        turn[:, 1:, columns] += np.einsum("il,lck,cd->idk", after, slope, start) + np.einsum(
            "icl,cd,lk->idk", curve, matrix @ start, shift
        )
        curve = np.einsum("il,lcd->icd", after, second) + np.einsum(
            "ilm,lc,md->icd", curve, matrix, matrix
        )
        after = after @ matrix
    turn[:, 1:, 0], turn[:, 0, 1:5], turn[:, 1:, 1:5] = after, after, curve
    return turn


class RingTunes:
    """Fractional natural tunes on the closed orbit of the machine state, at its momentum."""

    def __init__(
        self,
        accelerator: Accelerator,
        machine_state: Mapping[str, float],
        names: Sequence[str],
        b2_errors: Path | None = None,
        pt: float = 0.0,
    ) -> None:
        """``names`` are the free knobs, ``pt`` the momentum the tunes were measured at."""
        self.iface = MadInterface(
            accelerator, machine_state=dict(machine_state), b2_errors=b2_errors, create_knobs=True
        )
        self.names = list(names)
        if unknown := set(self.names) - set(self.iface.knob_names):
            raise ValueError(f"Not knobs of the optics model: {sorted(unknown)}")
        self._last, self._sectors = _knob_sectors(self.iface.knob_plan.members, self.names)
        raise_jit_limits(self.iface.mad)
        self.iface.mad.send(SECTOR_SCRIPT)
        self.iface.mad["sector_pt"] = pt

    def __call__(self, values: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        """Tunes ``(2,)`` (x, y) and their derivatives ``(2, n)``; NaN without a stable closed orbit."""
        mad = self.iface.mad
        self.iface.update_knob_values(dict(zip(self.names, map(float, values), strict=True)))
        mad["sector_last"], mad["sector_knobs"] = self._last, self._sectors
        n_slots = max(map(len, self._sectors))
        mad.send(f"parametric_sector_maps(sector_last, sector_knobs, {n_slots})")
        maps = mad.recv()
        if np.ndim(maps) == 0:  # MAD sent false
            return np.full(2, np.nan), np.full((2, len(self.names)), np.nan)
        maps = np.asarray(maps, dtype=float).reshape(len(self._sectors), 4, 5, -1)
        return _tunes(_on_closed_orbit(_join_sectors(maps, self._sectors, self.names)))


def _on_closed_orbit(turn: np.ndarray) -> np.ndarray:
    """``(4, 4, 1 + n)`` one-turn matrix and its knob derivatives, the closed orbit moving with the knobs.

    ``turn`` ``(4, 1 + 4, 1 + 4 + n)`` holds the map's derivatives in (1, z) and (1, z, knobs).
    """
    matrix = turn[:, 1:, 0]
    orbit = np.linalg.solve(np.eye(4) - matrix, turn[:, 0, 5:])
    slopes = turn[:, 1:, 5:] + np.einsum("ijl,lk->ijk", turn[:, 1:, 1:5], orbit)
    return np.concatenate([matrix[..., None], slopes], axis=2)


def _tunes(ring: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tunes of a ``(4, 4, 1 + n)`` one-turn map and their derivatives; NaN if it is unstable."""
    values, vectors = np.linalg.eig(ring[..., 0])
    if np.any(values.imag == 0) or np.any(np.abs(np.abs(values) - 1) > UNIT_CIRCLE_TOLERANCE):
        return np.full(2, np.nan), np.full((2, ring.shape[2] - 1), np.nan)
    left = np.linalg.inv(vectors)
    in_x = (np.abs(vectors[:2]) ** 2).sum(0)
    tunes, slopes = [], []
    for plane, mode in ((0, int(np.argmax(in_x))), (2, int(np.argmin(in_x)))):
        # the eigenvalue of positive frequency for a plane with beta > 0
        sign = np.sign(ring[plane, plane + 1, 0]) * np.sign(values[mode].imag)
        change = np.einsum("i,ijk,j->k", left[mode], ring[..., 1:], vectors[:, mode])
        tunes.append(sign * np.angle(values[mode]) / (2 * np.pi) % 1)
        slopes.append(sign * (change / values[mode]).imag / (2 * np.pi))
    return np.array(tunes), np.array(slopes)
