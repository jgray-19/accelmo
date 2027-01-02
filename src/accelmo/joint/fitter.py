"""One Levenberg-Marquardt fit of any number of fits (closed-orbit, tracking) at once.

Each member keeps its own workers, model and data; their chi² add. A member exposes this
through ``joint_objective()`` (see :class:`~accelmo.fitting.objective.FitObjective`), so
this module knows nothing about the kind of fit.

Linking, by parameter name:

* a name matching a ``link`` pattern is one parameter over every member that has it;
* any other name is one parameter per ``working_point``;
* a member's private parameters (particle starts, per-file kicks) are its own.

Priors apply once per linked parameter: where members give different widths or the same
constraint, the first member's wins. A prior on the lattice itself (natural tunes) applies once
per ``working_point``.
"""

from __future__ import annotations

import logging
from contextlib import ExitStack
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from accelmo.analysis.scoring import score_result
from accelmo.fitting.lm_loop import LMPoint, LMProblem, run_levenberg_marquardt
from accelmo.fitting.priors import Priors, ridge_prior
from accelmo.fitting.uncertainty import covariance

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from accelmo.fitting.objective import FitObjective, JointCapable
    from accelmo.fitting.priors import Prior
    from accelmo.fitting.results import FitDiagnostics
    from accelmo.optimisers.levenberg_marquardt import LevenbergMarquardtConfig
    from accelmo.runlog import RunLog

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class JointMember:
    """One fit of a joint fit and the working point whose unlinked parameters it shares."""

    fitter: JointCapable
    working_point: str


class _MappedPrior:
    """A member's prior, acting on its slots of the joint parameter vector."""

    def __init__(self, prior: Prior, name: str, slot: np.ndarray, n_params: int) -> None:
        self.prior, self.name, self.slot, self.n_params = prior, name, slot, n_params
        self.per_working_point = prior.per_working_point

    def residual(self, params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r, jac = self.prior.residual(params[self.slot])
        full = np.zeros((len(r), self.n_params))
        full[:, self.slot] = jac
        return r, full


class _JointProblem(LMProblem):
    """Sum of the members' chi² over the linked parameters, plus their priors."""

    def __init__(
        self,
        objectives: Mapping[str, FitObjective],
        working_points: Mapping[str, str],
        link: Sequence[str],
    ) -> None:
        self.objectives, self.working_points = objectives, working_points

        def joint_name(label: str, name: str) -> str:
            if name in objectives[label].private:
                return f"{label}:{name}"
            if any(fnmatchcase(name, pattern) for pattern in link):
                return name
            return f"{working_points[label]}:{name}"

        #: ``{member: {member's name: joint name}}``
        self.members = {
            label: {name: joint_name(label, name) for name in objective.names}
            for label, objective in objectives.items()
        }
        self.names = list(dict.fromkeys(n for m in self.members.values() for n in m.values()))
        linked = {n for m in self.members.values() for n in m.values()}
        if unused := [p for p in link if not any(fnmatchcase(n, p) for n in linked)]:
            raise ValueError(f"link patterns matching no linkable parameter: {unused}")
        index = {name: i for i, name in enumerate(self.names)}
        self.slots = {
            label: np.array([index[n] for n in member.values()], dtype=int)
            for label, member in self.members.items()
        }
        self.priors = self._merge_priors()
        self.loss_only_trials = all(o.problem.loss_only_trials for o in objectives.values())
        #: Each member's chi² Hessian at the best point, on the joint names.
        self.best_hessians: dict[str, np.ndarray] = {}

    def _merge_priors(self) -> Priors:
        n = len(self.names)
        widths, params = np.zeros(n), self.initial()
        others: list[tuple[str, set[int], Prior]] = []
        for label, objective in self.objectives.items():
            slot = self.slots[label][: len(objective.widths)]
            new = (widths[slot] == 0) & (objective.widths > 0)
            widths[slot[new]] = objective.widths[new]
            for prior in objective.priors:
                name = prior.name
                if prior.per_working_point:
                    name = f"{self.working_points[label]}:{name}"
                mapped = _MappedPrior(prior, name, slot, n)
                support = set(np.flatnonzero(mapped.residual(params)[1].any(axis=0)).tolist())
                if not any(other == name and support & used for other, used, _ in others):
                    others.append((name, support, mapped))
        width = [ridge_prior("width", widths)] if widths.any() else []
        return Priors(width + [prior for *_, prior in others], n)

    def initial(self) -> np.ndarray:
        """The first member's start for a linked parameter."""
        params = np.zeros(len(self.names))
        for label, objective in reversed(self.objectives.items()):
            params[self.slots[label]] = objective.initial
        return params

    def trial_loss(self, params: np.ndarray) -> float | None:
        total = self.priors.loss(params)
        for label, objective in self.objectives.items():
            loss = objective.problem.trial_loss(params[self.slots[label]])
            if loss is None:
                return None
            total += loss
        return total

    def evaluate(self, params: np.ndarray, iteration: int) -> LMPoint:
        n = len(self.names)
        loss, grad, hessian = self.priors.terms(params)
        hessians, points = {}, {}
        for label, objective in self.objectives.items():
            slot = self.slots[label]
            point = objective.problem.evaluate(params[slot], iteration)
            if point.failed:
                return LMPoint(float("nan"), np.zeros(n), np.zeros((n, n)), failed=True)
            loss += point.loss
            grad[slot] += point.grad
            full = np.zeros((n, n))
            full[np.ix_(slot, slot)] = point.hessian
            hessian += full
            hessians[label], points[label] = full, point
        pending = sum(point.pending for point in points.values())
        return LMPoint(loss, grad, hessian, extra=(hessians, points), pending=pending)

    def on_accept(self, params: np.ndarray, point: LMPoint) -> None:
        self.best_hessians, points = point.extra
        for label, objective in self.objectives.items():
            objective.problem.on_accept(params[self.slots[label]], points[label])
        point.loss = self.priors.loss(params) + sum(p.loss for p in points.values())
        logger.info(
            "Joint chi2 %.6e (%s)",
            point.loss,
            ", ".join(f"{label} {p.loss:.6e}" for label, p in points.items()),
        )

    def held_out(self, params: np.ndarray, point: LMPoint) -> dict[str, float]:
        return {
            f"{label}:{key}": value
            for label, objective in self.objectives.items()
            for key, value in objective.problem.held_out(
                params[self.slots[label]], point.extra[1][label]
            ).items()
        }


@dataclass
class JointResult:
    """The joint fit's parameters and its information split by source.

    ``members`` maps each member's own parameter names to the joint names, which index
    everything else. ``normals`` holds each member's data-only inverse-covariance
    contribution (half its chi² Hessian) and ``"prior"`` the priors' share; their sum is the
    posterior inverse covariance, ``covariance`` its inverse.
    """

    params: dict[str, float]
    members: dict[str, dict[str, str]]
    covariance: pd.DataFrame
    normals: dict[str, pd.DataFrame]
    diagnostics: FitDiagnostics

    def values(self, member: str) -> dict[str, float]:
        """The fitted parameters of ``member`` under its own names."""
        return {own: self.params[joint] for own, joint in self.members[member].items()}

    def uncertainties(self, member: str) -> dict[str, float]:
        """1-sigma posterior uncertainties of ``member`` under its own names."""
        sigma = pd.Series(np.sqrt(np.diag(self.covariance)), self.covariance.index)
        return {own: float(sigma[joint]) for own, joint in self.members[member].items()}


class JointFitter:
    """Levenberg-Marquardt over several fits at once, with linked parameters.

    ``members`` are labelled fits, e.g. ``{"p17_poco": JointMember(fitter, "p17"), ...}``.
    Members of one ``working_point`` share every parameter of the same name; across working
    points only the names matching a ``link`` pattern (:mod:`fnmatch`, e.g. ``"bpmgain.*"``)
    are shared. The fitters are only used for their models, data and workers.
    """

    def __init__(
        self,
        members: Mapping[str, JointMember],
        lm_config: LevenbergMarquardtConfig,
        link: Sequence[str] = (),
    ) -> None:
        if "prior" in members:
            raise ValueError("'prior' is not a member label")
        self.members, self.lm_config, self.link = dict(members), lm_config, tuple(link)

    def run(self, run_log: RunLog | None = None) -> JointResult:
        """Start every member's workers, fit, and return the joint parameters and information."""
        with ExitStack() as stack:
            problem = _JointProblem(
                {
                    label: stack.enter_context(member.fitter.joint_objective())
                    for label, member in self.members.items()
                },
                {label: member.working_point for label, member in self.members.items()},
                self.link,
            )
            n_own = sum(len(names) for names in problem.members.values())
            logger.info(
                "Joint fit of %s: %d parameters, %d merged by linking",
                ", ".join(self.members),
                len(problem.names),
                n_own - len(problem.names),
            )
            optimiser, diagnostics = run_levenberg_marquardt(
                problem.initial(),
                problem,
                self.lm_config,
                run_log=run_log,
                param_names=problem.names,
            )
        best, names = optimiser.best.value, problem.names
        normals = {
            label: pd.DataFrame(0.5 * h, names, names) for label, h in problem.best_hessians.items()
        }
        normals["prior"] = pd.DataFrame(0.5 * problem.priors.terms(best)[2], names, names)
        result = JointResult(
            params=dict(zip(names, best.tolist(), strict=True)),
            members=problem.members,
            covariance=pd.DataFrame(covariance(0.5 * optimiser.best_hessian), names, names),
            normals=normals,
            diagnostics=diagnostics,
        )
        for label, member in self.members.items():
            self._score(label, member.fitter, result)
        return result

    def _score(self, label: str, fitter, result: JointResult) -> None:
        own = [name for name in result.members[label] if name in fitter.machine.knob_names]
        joint = [result.members[label][name] for name in own]
        covariance = result.covariance.loc[joint, joint].set_axis(own).set_axis(own, axis=1)
        if hasattr(fitter, "details"):
            machine_state = next((d.machine_state for d in fitter.details if d.machine_state), None)
            b2_errors = next((d.b2_errors for d in fitter.details if d.b2_errors), None)
        else:
            machine_state, b2_errors = fitter.machine_state, fitter.b2_errors
        score_result(
            fitter.machine.accelerator,
            fitter.machine.output_config,
            {name: result.params[result.members[label][name]] for name in own},
            covariance,
            name=label,
            machine_state=machine_state,
            b2_errors=b2_errors,
        )
