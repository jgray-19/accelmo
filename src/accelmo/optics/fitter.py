"""Levenberg-Marquardt fit of magnet knobs to measured optics at one or more momenta.

One MAD-NG process (:class:`~accelmo.backend.protocol.OpticsEngine`) gives the optics, the closed
orbit and their knob derivatives at every momentum ``pt``. With ``orbit_sigma`` the closed orbit of
the initial model (bumps included) is stored per momentum and the fit holds the orbit there.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from accelmo.analysis.scoring import score_result
from accelmo.backend import get_backend
from accelmo.backend.protocol import END_MARKER
from accelmo.fitting.config import SequenceConfig
from accelmo.fitting.lifecycle import run_with_workers
from accelmo.fitting.lm_loop import FitInterrupted, LMPoint, LMProblem, run_levenberg_marquardt
from accelmo.fitting.objective import FitObjective
from accelmo.fitting.priors import Priors, knob_sigma_array, ridge_prior
from accelmo.fitting.results import FitResult
from accelmo.fitting.setup import MachineSetup
from accelmo.fitting.uncertainty import covariance, standard_deviations, warn_if_singular
from accelmo.fitting.worker import WorkerConfig
from accelmo.machine.machine_state import resolve_machine_state
from accelmo.optimisers.levenberg_marquardt import LevenbergMarquardtConfig

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from pathlib import Path

    from accelmo.fitting.config import OutputConfig
    from accelmo.machine.accelerators import Accelerator

logger = logging.getLogger(__name__)

#: Families fitted when the caller names none and the frames have them.
DEFAULT_OBSERVABLES: tuple[str, ...] = ("mu1", "mu2", "betx", "bety", "dx", "dy")
#: Optical function whose value at the sequence end is the tune.
TUNE_PHASE = {"q1": "mu1", "q2": "mu2"}
#: Frame columns (value, error) of every family fitted BPM by BPM, or once for the tunes.
COLUMNS: dict[str, tuple[str, str]] = {
    name: (name.upper(), f"ERR{name.upper()}")
    for name in ("betx", "bety", "alfx", "alfy", "dx", "dy", "dpx", "dpy", "q1", "q2")
    + ("f1001r", "f1001i", "f1010r", "f1010i")
}
#: Phase advance families and their plane.
PHASE_PLANES = {"mu1": "X", "mu2": "Y"}
ORBIT_PLANES = ("x", "y")


@dataclass(frozen=True)
class _Block:
    """One family at one momentum: its points as rows of the solve, targets and weights."""

    function: str
    #: Element (row of the solve) of each point.
    at: np.ndarray
    target: np.ndarray
    #: ``1 / sigma``.
    weight: np.ndarray
    #: Phase advances: the element each point starts from, and whether it passes the sequence end.
    start: np.ndarray | None = None
    wraps: np.ndarray | None = None
    #: The residual is in turns, taken to the nearest one.
    periodic: bool = False

    def residual(
        self, values: np.ndarray, jacobian: np.ndarray, end: int | None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Whitened ``model - measured`` and its Jacobian from one function's values and slopes."""
        model, slopes = values[self.at], jacobian[self.at]
        if self.start is not None:
            model, slopes = model - values[self.start], slopes - jacobian[self.start]
            model[self.wraps] += values[end]
            slopes[self.wraps] += jacobian[end]
        residual = model - self.target
        if self.periodic:
            residual -= np.round(residual)
        return residual * self.weight, slopes * self.weight[:, None]


def _weights(errors: np.ndarray, family: str, pt: float) -> np.ndarray:
    """``1 / error``, 0 where the error is unusable."""
    usable = np.isfinite(errors) & (errors > 0)
    if not usable.any():
        raise ValueError(f"{family!r} (pt={pt:g}) has no usable measurement errors")
    if not usable.all():
        logger.warning(
            "%s (pt=%g): %d/%d points have no usable error and carry zero weight",
            family,
            pt,
            int((~usable).sum()),
            usable.size,
        )
    return np.where(usable, 1.0 / np.where(usable, errors, 1.0), 0.0)


def _block(family: str, frame: pd.DataFrame, position: dict[str, int], pt: float) -> _Block:
    """The points of ``family`` in ``frame``; ``position`` is each BPM's row in the solve."""
    if family in PHASE_PLANES:
        plane = PHASE_PLANES[family]
        columns = [f"PHASE{plane}", f"ERRPHASE{plane}", f"NAME2{plane}"]
    else:
        columns = list(COLUMNS[family])
    if missing := [c for c in columns if c not in frame]:
        raise ValueError(f"{family!r} (pt={pt:g}) needs the columns {missing}")
    rows = frame[frame.index.isin(position) & frame[columns[0]].notna()]
    if family in PHASE_PLANES:
        rows = rows[rows[columns[2]].isin(position)]
    elif family in TUNE_PHASE:
        rows = rows.iloc[:1]
    if rows.empty:
        raise ValueError(f"No model BPM has a measured {family!r} (pt={pt:g})")
    target = rows[columns[0]].to_numpy(float)
    weight = _weights(rows[columns[1]].to_numpy(float), family, pt)
    at = np.array([position[name] for name in rows.index])
    if family in PHASE_PLANES:
        second = np.array([position[name] for name in rows[columns[2]]])
        return _Block(family, second, target, weight, at, second <= at, periodic=True)
    if family in TUNE_PHASE:
        at = np.array([position[END_MARKER]])
        return _Block(TUNE_PHASE[family], at, target, weight, periodic=True)
    return _Block(family, at, target, weight)


class _OpticsProblem(LMProblem):
    """Chi² of every momentum's optics and held orbit, plus ``priors``, over the knobs."""

    def __init__(self, fitter: OpticsFitter, priors: Priors) -> None:
        self.fitter, self.priors = fitter, priors

    def evaluate(self, params: np.ndarray, iteration: int) -> LMPoint:
        fitter, n = self.fitter, len(params)
        solved = fitter.residuals(dict(zip(fitter.knob_names, params.tolist(), strict=True)))
        if solved is None:
            return LMPoint(float("nan"), np.zeros(n), np.zeros((n, n)), failed=True)
        residual, jacobian = solved
        normal = jacobian.T @ jacobian
        if iteration == 0:
            warn_if_singular(normal, fitter.knob_names)  # before the prior is added
        loss, grad, hessian = self.priors.terms(params)
        return LMPoint(
            float(residual @ residual) + loss,
            2.0 * jacobian.T @ residual + grad,
            2.0 * normal + hessian,
        )

    def on_accept(self, params: np.ndarray, point: LMPoint) -> None:
        knobs = dict(zip(self.fitter.knob_names, params.tolist(), strict=True))
        self.fitter.history.append((knobs, float(point.loss)))


class OpticsFitter:
    """Fit the knobs of ``accelerator`` to measured optics at one machine state.

    Args:
        datasets: Measured optics frame (:mod:`accelmo.optics.data`) per momentum ``pt``.
        observables: Families to fit; by default each frame's own selection (:func:`from_twiss`),
            else those of :data:`DEFAULT_OBSERVABLES` it has. Also ``alfx``, ``alfy``, ``dpx``,
            ``dpy``, the tunes ``q1``, ``q2`` and ``f1001r``, ``f1001i``, ``f1010r``, ``f1010i``.
        orbit_sigma: 1-sigma (m) of x and y to hold the initial model's closed orbit at each
            momentum; off by default. Holding biases a fit whose errors move the true orbit
            (e.g. through bumps).
        knob_sigmas: Gaussian prior widths; see :func:`~accelmo.fitting.priors.knob_sigma_array`.
    """

    def __init__(
        self,
        accelerator: Accelerator,
        datasets: Mapping[float, pd.DataFrame],
        *,
        observables: tuple[str, ...] | None = None,
        machine_state: Path | Mapping[str, float] | None = None,
        knob_sigmas: Mapping[str, float] | None = None,
        orbit_sigma: tuple[float, float] | None = None,
        sequence_config: SequenceConfig | None = None,
        initial_knob_strengths: dict[str, float] | None = None,
        lm_config: LevenbergMarquardtConfig | None = None,
        output_config: OutputConfig | None = None,
        b2_errors: Path | None = None,
        debug: bool = False,
    ) -> None:
        if not datasets:
            raise ValueError("datasets must contain at least one momentum")
        if accelerator.optimise_energy:
            raise ValueError("OpticsFitter does not fit the energy; momenta are fixed pt inputs")
        self.families = {
            float(pt): tuple(
                observables
                or frame.attrs.get("observables")
                or [name for name in DEFAULT_OBSERVABLES if self._has(frame, name)]
            )
            for pt, frame in datasets.items()
        }
        used = [name for names in self.families.values() for name in names]
        if unknown := sorted(set(used) - set(COLUMNS) - set(PHASE_PLANES)):
            raise ValueError(f"Unknown observables {unknown}")
        if not all(self.families.values()):
            raise ValueError("A dataset has none of the families to fit")
        functions = list(dict.fromkeys(TUNE_PHASE.get(name, name) for name in used))
        self.orbit_sigma = orbit_sigma
        self.lm_config = lm_config or LevenbergMarquardtConfig()
        #: ``(knobs, loss)`` of every accepted iteration, in order
        self.history: list[tuple[dict[str, float], float]] = []
        #: Posterior inverse covariance (data + prior) at the best point of the last run, in knob order.
        self.posterior_normal: np.ndarray | None = None
        sequence_config = sequence_config or SequenceConfig()
        self.machine_state = None if machine_state is None else resolve_machine_state(machine_state)
        self.b2_errors = b2_errors
        self.machine = MachineSetup(
            accelerator,
            sequence_config,
            output_config=output_config,
            initial_knob_strengths=initial_knob_strengths,
            machine_state=self.machine_state,
            b2_errors=b2_errors,
            debug=debug,
        )
        config = WorkerConfig(
            accelerator=accelerator,
            magnet_range=sequence_config.magnet_range,
            machine_state=self.machine_state,
            b2_errors=b2_errors,
            bad_bpms=list(sequence_config.bad_bpms or []),
            debug=debug,
            engine_logfile=self.machine.output_config.engine_logfile,
        )
        self._rows = functions + (list(ORBIT_PLANES) if orbit_sigma else [])
        self.engine = get_backend(accelerator.backend).OpticsEngine(
            config,
            self.machine.worker_start_knobs,
            optics_names=functions,
            orbit_coords=ORBIT_PLANES if orbit_sigma else (),
            observe=(END_MARKER,),
        )
        self.knob_names = list(self.engine.knob_names)
        self.knob_sigma = knob_sigma_array(self.knob_names, knob_sigmas or {})
        self.initial = np.array([float(self.machine.initial_knobs[n]) for n in self.knob_names])
        self._blocks = {float(pt): self._prepare(float(pt), datasets[pt]) for pt in datasets}

    @staticmethod
    def _has(frame: pd.DataFrame, family: str) -> bool:
        plane = PHASE_PLANES.get(family)
        return (f"PHASE{plane}" if plane else COLUMNS[family][0]) in frame

    def _solve(self, pt: float):
        self.engine.set_pt(pt)
        return self.engine.solve(self._rows)

    def _prepare(self, pt: float, frame: pd.DataFrame) -> list[_Block]:
        """The blocks of one momentum, the held orbit from the initial model's twiss included."""
        self.engine.set_knobs(dict(zip(self.knob_names, self.initial.tolist(), strict=True)))
        solution = self._solve(pt)
        if solution is None:
            raise RuntimeError(f"The initial model has no closed optics at pt={pt:g}")
        position = {name: i for i, name in enumerate(solution.names)}
        blocks = [_block(family, frame, position, pt) for family in self.families[pt]]
        if self.orbit_sigma:
            bpms = np.array([i for name, i in position.items() if name != END_MARKER])
            for plane, sigma in zip(ORBIT_PLANES, self.orbit_sigma, strict=True):
                stored = solution.values[self._rows.index(plane), bpms]
                weight = np.full(len(bpms), 1.0 / sigma)
                blocks.append(_Block(plane, bpms, stored.copy(), weight))
        return blocks

    def residuals(self, knobs: Mapping[str, float]) -> tuple[np.ndarray, np.ndarray] | None:
        """Whitened residuals and Jacobian of every momentum at ``knobs``; ``None`` without optics."""
        self.engine.set_knobs(knobs)
        parts = []
        for pt, blocks in self._blocks.items():
            solution = self._solve(pt)
            if solution is None or not np.all(np.isfinite(solution.values)):
                return None
            end = solution.names.index(END_MARKER)
            for block in blocks:
                row = self._rows.index(block.function)
                parts.append(block.residual(solution.values[row], solution.jacobian[row], end))
        residual, jacobian = zip(*parts, strict=True)
        return np.concatenate(residual), np.concatenate(jacobian)

    def run(self) -> FitResult:
        """Fit and return the knobs with their uncertainties."""
        names, output = self.knob_names, self.machine.output_config
        run_log = self.machine.make_run_log("optics_opt")
        priors = Priors([ridge_prior("knob", self.knob_sigma)], len(names))

        def body():
            optimiser, diagnostics = run_levenberg_marquardt(
                self.initial,
                _OpticsProblem(self, priors),
                self.lm_config,
                run_log=run_log,
                param_names=names,
            )
            return optimiser.best.value, optimiser.best_hessian, diagnostics

        def fallback(interrupt: KeyboardInterrupt):
            best = interrupt.best if isinstance(interrupt, FitInterrupted) else None
            return (self.initial if best is None else best), None, None

        best, hessian, diagnostics = run_with_workers(
            body, fallback=fallback, stop_workers=lambda: None, run_log=run_log
        )
        self.posterior_normal = None if hessian is None else 0.5 * hessian
        knobs = dict(zip(names, best.tolist(), strict=True))
        sigmas, posterior = np.full(len(names), np.nan), None
        if not output.include_uncertainty:
            sigmas = np.zeros(len(names))
        elif hessian is not None:
            # Half the chi² Hessian (prior included) is the posterior inverse covariance.
            matrix = covariance(self.posterior_normal)
            sigmas = standard_deviations(matrix)
            posterior = pd.DataFrame(matrix, names, names)
        accelerator = self.machine.accelerator
        result = FitResult(
            knobs=accelerator.format_result_knobs(knobs),
            uncertainties=accelerator.format_result_uncertainties(
                dict(zip(names, sigmas.tolist(), strict=True))
            ),
            diagnostics=diagnostics,
            fit_knobs=knobs,
            covariance=posterior,
        )
        score_result(
            accelerator,
            output,
            knobs,
            posterior,
            name="optics_opt",
            machine_state=self.machine_state,
            b2_errors=self.b2_errors,
        )
        return result

    @contextmanager
    def joint_objective(self) -> Iterator[FitObjective]:
        """This fit's part of a joint fit (:class:`~accelmo.joint.JointFitter`)."""
        yield FitObjective(
            _OpticsProblem(self, Priors([], len(self.knob_names))),
            list(self.knob_names),
            self.initial.copy(),
            self.knob_sigma,
        )

    def close(self) -> None:
        """Shut down the MAD-NG processes."""
        self.engine.close()
        self.machine.close()
