"""The match: Levenberg-Marquardt on the circuits, with exact derivatives at every step."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import tfs

from accelmo.analysis.optics_comparison import MAGNET_RANGE, FittedModel, solve_closed_twiss
from accelmo.backend import get_backend
from accelmo.correction.goals import deviation
from accelmo.fitting.lm_loop import LMPoint, LMProblem, run_levenberg_marquardt
from accelmo.fitting.priors import Priors, ridge_prior
from accelmo.fitting.worker import WorkerConfig
from accelmo.machine.accelerators.base import without_kickers
from accelmo.optics import TUNE_PHASE
from accelmo.optimisers.levenberg_marquardt import LevenbergMarquardtConfig

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from accelmo.correction.correctors import Corrector
    from accelmo.correction.goals import OpticsGoals
    from accelmo.fitting.results import FitDiagnostics
    from accelmo.machine.accelerators.base import Accelerator

logger = logging.getLogger(__name__)

#: Stops when a step improves the loss by less than the tolerance. The floor makes the first rejected
#: steps count: the full one can put the tunes on the coupling resonance.
MATCH_CONFIG = LevenbergMarquardtConfig(
    max_iterations=20, loss_relative_tolerance=1e-4, lambda_floor=1e-3
)
#: Default of ``min_gain``: uses about 30 of 160 LHC circuits at 1.2 m.
MIN_GAIN = 300.0
TRIM_KNOB = "trim_"


class CircuitOptics:
    """A model at fixed errors whose circuits are the knobs: optics and exact derivatives per trim."""

    def __init__(
        self,
        accelerator: Accelerator,
        model: FittedModel,
        goals: OpticsGoals,
        circuits: Sequence[str],
    ) -> None:
        fitted = {} if model.knobs is None else model.knobs.to_dict()
        fixed = accelerator.format_result_knobs({k: v for k, v in fitted.items() if k != "pt"})
        bare = without_kickers(accelerator).copy_with(
            errors={}, misalignments={}, optimise_energy=False, custom_knobs_to_optimise=None
        )
        self.goals = goals
        self.circuits = list(circuits)
        self.engine = get_backend(accelerator.backend).OpticsEngine(
            WorkerConfig(
                accelerator=bare,
                magnet_range=MAGNET_RANGE,
                machine_state=dict(model.machine_state),
                b2_errors=model.b2_errors,
            ),
            fixed,
            optics_names=goals.twiss_functions,
            extra_knobs=[f"{TRIM_KNOB}{i}" for i in range(len(circuits))],
            observe=goals.observed,
            live_variables=self.circuits,
        )
        self.engine.set_pt(0.0)
        #: Strengths of the circuits in the model's machine state.
        self.present = pd.Series(self.engine.get_vars(self.circuits), dtype=float)

    def __call__(self, trims: np.ndarray) -> tuple[pd.Series, np.ndarray] | None:
        """The goals' values and Jacobian with ``trims`` added to the circuits; ``None`` if unstable."""
        strengths = self.present.to_numpy() + trims
        self.engine.scale_globals(
            [
                (name, 1.0, float(strength), f"{TRIM_KNOB}{i}")
                for i, (name, strength) in enumerate(zip(self.circuits, strengths, strict=True))
            ]
        )
        solution = self.engine.solve(self.goals.twiss_functions)
        if solution is None or not np.all(np.isfinite(solution.values)):
            return None
        return self.goals.select(solution.names, solution.values, solution.jacobian)

    def close(self) -> None:
        """Release the model."""
        self.engine.close()


class MatchProblem(LMProblem):
    """Chi² of the deviations from the design over their widths, plus the cost of the trims.

    A trim ``t`` of a circuit of size ``s`` costs ``(t/s)² + min_gain |t|/s``. The parameters are the
    upward and downward parts of every trim, both >= 0, so that zero is a bound and holds exactly.
    """

    def __init__(
        self,
        optics: CircuitOptics,
        design: pd.Series,
        width: np.ndarray,
        sizes: np.ndarray,
        limits: tuple[np.ndarray, np.ndarray],
        min_gain: float,
    ) -> None:
        self.optics, self.design, self.width = optics, design, width
        low, high = limits
        each = np.eye(len(sizes))
        #: Trims per parameter: +1 for the upward and -1 for the downward part of a circuit.
        self.parts = np.hstack([each[:, high > 0], -each[:, low < 0]])
        #: Largest value of every parameter.
        self.room = np.concatenate([high[high > 0], -low[low < 0]])
        part_sizes = np.abs(self.parts).T @ sizes
        self.priors = Priors([ridge_prior("trim", part_sizes)], len(part_sizes))
        self.cost = min_gain / part_sizes
        #: Goals before the match and at the last accepted point.
        self.before: pd.Series | None = None
        self.after: pd.Series | None = None

    def solve(self, config: LevenbergMarquardtConfig) -> tuple[np.ndarray, FitDiagnostics]:
        """The best trims."""
        start = np.zeros(len(self.room))
        optimiser, diagnostics = run_levenberg_marquardt(
            start, self, config, bounds=(start, self.room)
        )
        if self.before is None:
            raise RuntimeError("The effective model has no closed optics")
        return self.parts @ optimiser.best.value, diagnostics

    def evaluate(self, params: np.ndarray, iteration: int) -> LMPoint:
        """See :meth:`LMProblem.evaluate`."""
        solved = self.optics(self.parts @ params)
        if solved is None:
            n = len(params)
            return LMPoint(float("nan"), np.zeros(n), np.zeros((n, n)), failed=True)
        value, jacobian = solved
        difference, slope = deviation(value, self.design)
        residual = difference / self.width
        jacobian = (jacobian * (slope / self.width)[:, None]) @ self.parts
        if iteration == 0:
            moved = np.abs(self.parts) @ np.abs(jacobian).sum(axis=0)
            dead = [n for n, m in zip(self.optics.circuits, moved, strict=True) if m == 0]
            if dead:
                logger.warning("%d circuits do not move the optics: %s", len(dead), dead[:10])
        loss, grad, hessian = self.priors.terms(params)
        return LMPoint(
            float(residual @ residual + self.cost @ params) + loss,
            2.0 * jacobian.T @ residual + self.cost + grad,
            2.0 * jacobian.T @ jacobian + hessian,
            extra=value,
        )

    def on_accept(self, params: np.ndarray, point: LMPoint) -> None:
        """See :meth:`LMProblem.on_accept`."""
        self.after = point.extra
        if self.before is None:
            self.before = point.extra


@dataclass(frozen=True)
class Correction:
    """What to add to the circuits of the machine, and what it does to the effective model."""

    #: Trim per circuit, to be added to its present strength.
    trims: pd.Series
    #: Strength per circuit in the machine state of the effective model.
    present: pd.Series
    #: Per goal, by (function, place): ``design``, ``before`` and ``after`` the correction, the
    #: ``sigma`` of the effective model and the ``width`` it was matched with (beta: both relative).
    optics: pd.DataFrame
    diagnostics: FitDiagnostics

    def deviations(self) -> pd.DataFrame:
        """Deviation from the design before and after, relative for beta."""
        design = self.optics["design"]
        return pd.DataFrame(
            {name: deviation(self.optics[name], design)[0] for name in ("before", "after")},
            index=self.optics.index,
        )

    def summary(self) -> pd.DataFrame:
        """RMS deviation of every function before and after."""
        squares = self.deviations() ** 2
        return np.sqrt(squares.groupby(level="function", sort=False).mean())

    def write(self, output_dir: Path, stem: str = "changeparameters") -> None:
        """Write the trims as omc3 does, with its functions.

        ``<stem>_correct.madx`` and ``<stem>.tfs`` hold the trims to apply to the machine,
        ``<stem>.madx`` the opposite: added to the design model it gives the uncorrected machine.
        """
        from omc3.correction.handler import write_knob, writeparams
        from omc3.optics_measurements.constants import DELTA

        output_dir.mkdir(parents=True, exist_ok=True)
        model_change = -self.trims.to_frame(DELTA)
        writeparams(
            output_dir / f"{stem}.madx", model_change, "Values to match model to measurement."
        )
        writeparams(
            output_dir / f"{stem}_correct.madx",
            -model_change,
            "Values to correct the measurement.",
        )
        write_knob(output_dir / f"{stem}.tfs", tfs.TfsDataFrame(model_change))


def model_sigma(accelerator: Accelerator, model: FittedModel, goals: OpticsGoals) -> pd.Series:
    """1-sigma of every goal from the covariance of the fitted knobs (absolute, also for beta)."""
    names, values, jacobian, _, covariance = solve_closed_twiss(
        accelerator, model, goals.twiss_functions, MAGNET_RANGE, observe=goals.observed
    )
    value, slopes = goals.select(names, values, jacobian)
    if covariance is None:
        raise ValueError(f"{model.name}: no covariance of the fitted knobs")
    variance = np.einsum("ik,ik->i", slopes @ covariance, slopes)
    return pd.Series(np.sqrt(variance), index=value.index)


def design_goals(accelerator: Accelerator, design: FittedModel, goals: OpticsGoals) -> pd.Series:
    """The goals' values in the ``design`` model."""
    optics = CircuitOptics(accelerator, design, goals, [])
    try:
        solved = optics(np.zeros(0))
    finally:
        optics.close()
    if solved is None:
        raise RuntimeError("The design model has no closed optics")
    return solved[0]


def match_optics(
    accelerator: Accelerator,
    model: FittedModel,
    correctors: Sequence[Corrector],
    goals: OpticsGoals,
    *,
    design: FittedModel | None = None,
    min_gain: float = MIN_GAIN,
    lm_config: LevenbergMarquardtConfig = MATCH_CONFIG,
) -> Correction:
    """The trims of ``correctors`` that bring the effective ``model`` to the ``design`` optics.

    Each deviation counts over ``sqrt(tolerance² + sigma²)``, with ``sigma`` what the covariance of
    the fitted knobs makes of that goal: the correction does not chase optics the fit does not know.
    The tunes, and every goal without a covariance, count over the tolerance alone.

    Args:
        accelerator: The machine as it was fitted (the knobs of ``model`` are its own).
        model: The effective model. Its machine state holds the present strengths of the circuits.
        min_gain: Leaves a circuit at zero unless trimming it by its size lowers chi² by more than
            this. Larger values give smaller trims of fewer circuits and a poorer correction.
        design: The model whose optics are wanted (default: the sequence as it is, without errors).
    """
    names = [corrector.name for corrector in correctors]
    target = design_goals(accelerator, design or FittedModel("Design", None, {}), goals)
    tolerance = goals.tolerances(target.index)
    known = model.covariance is not None or model.sigma is not None
    sigma = np.zeros(len(target))
    if known:
        fitted = model_sigma(accelerator, model, goals)
        sigma = fitted.to_numpy() * np.abs(deviation(target, target)[1])
    else:
        logger.warning("%s has no covariance: every place counts the same", model.name)
    # Trims move the tunes by a known amount, however badly the fit knows the tunes themselves.
    tunes = target.index.get_level_values("function").isin(TUNE_PHASE)
    width = np.where(tunes, tolerance, np.hypot(tolerance, sigma))

    optics = CircuitOptics(accelerator, model, goals, names)
    try:
        present = optics.present
        low = np.array([c.minimum for c in correctors]) - present.to_numpy()
        high = np.array([c.maximum for c in correctors]) - present.to_numpy()
        beyond = [n for n, a, b in zip(names, low, high, strict=True) if not a <= 0 <= b]
        if beyond:
            raise ValueError(f"Present strengths outside the limits: {beyond[:10]}")
        sizes = np.array([c.size for c in correctors])
        problem = MatchProblem(optics, target, width, sizes, (low, high), min_gain)
        trims, diagnostics = problem.solve(lm_config)
    finally:
        optics.close()
    table = pd.DataFrame(
        {
            "design": target,
            "before": problem.before,
            "after": problem.after,
            "sigma": sigma,
            "width": width,
        }
    )
    correction = Correction(pd.Series(trims, index=names), present, table, diagnostics)
    logger.info(
        "Correction of %s with %d of %d circuits:\n%s",
        model.name,
        np.count_nonzero(trims),
        len(trims),
        correction.summary(),
    )
    return correction
