"""Gaussian priors shared by the tracking and closed-orbit LM fits."""

from __future__ import annotations

import re
from collections import Counter
from typing import TYPE_CHECKING, Protocol

import numpy as np

from accelmo.fitting.bpm_readout import zero_mean_gain_groups, zero_mean_roll_group

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from accelmo.machine.knobs import KnobMember

#: Width of the prior that holds a zero-mean gain group's mean at 0 (a near-exact constraint).
ZERO_MEAN_SIGMA = 1e-5
#: Width holding a mean magnet error at 0: dk0l in rad, so the total is exact to ~1e-7 rad.
KNOB_MEAN_SIGMA = 1e-10


def knob_sigma_array(knob_names: Sequence[str], knob_sigmas: Mapping[str, float]) -> np.ndarray:
    """Prior width of each of ``knob_names`` (0 = free), by name, else by terminal attribute.

    ``knob_sigmas`` keys are case-insensitive: a knob name or a terminal attribute such as
    ``dk1l`` that applies to every knob ending in it.
    """
    sigmas = {name.lower(): float(sigma) for name, sigma in knob_sigmas.items()}
    if any(sigma <= 0 for sigma in sigmas.values()):
        raise ValueError("knob_sigmas must be > 0")
    names = [name.lower() for name in knob_names]
    attributes = [name.rpartition(".")[2] for name in names]
    if unknown := sorted(set(sigmas) - set(names) - set(attributes)):
        raise ValueError(f"knob_sigmas names knobs that are not optimised: {unknown[:5]}")
    return np.array(
        [sigmas.get(n, sigmas.get(a, 0.0)) for n, a in zip(names, attributes, strict=True)]
    )


def inverse_variances(sigmas: np.ndarray) -> np.ndarray:
    """``1/σ²`` of each prior width; 0 where ``σ`` is 0 (no prior)."""
    sigmas = np.asarray(sigmas, dtype=float)
    return np.divide(1.0, sigmas**2, out=np.zeros_like(sigmas), where=sigmas > 0)


class Prior(Protocol):
    """A Gaussian prior ``f(p) ~ N(target, σ²)``, given as its whitened residual."""

    name: str
    #: Constrains the lattice of one working point: a joint fit keeps one for each.
    per_working_point: bool

    def residual(self, params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``r = (f(p) - target) / σ`` and ``dr/dp`` ``(len(r), len(p))``."""
        ...


class LinearPrior:
    """``rows @ p ~ N(target, σ²)``, one row per constrained combination of the parameters."""

    per_working_point = False

    def __init__(self, name: str, rows: np.ndarray, target: np.ndarray, sigma: np.ndarray) -> None:
        sigma = np.asarray(sigma, dtype=float)
        self.name = name
        self.rows = np.asarray(rows, dtype=float) / sigma[:, None]
        self.target = np.asarray(target, dtype=float) / sigma

    def residual(self, params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """See :meth:`Prior.residual`."""
        return self.rows @ params - self.target, self.rows


class RidgePrior:
    """``p_i ~ N(centre_i, σ_i²)`` for every ``σ_i > 0`` (``σ_i = 0`` leaves ``p_i`` free).

    A :class:`LinearPrior` with diagonal rows, kept as vectors: :class:`Priors` adds it
    without forming them.
    """

    per_working_point = False

    def __init__(self, name: str, sigma: np.ndarray, centre: np.ndarray | None = None) -> None:
        sigma = np.asarray(sigma, dtype=float)
        self.name = name
        self.n_params = len(sigma)
        self.held = np.flatnonzero(sigma > 0)
        centre = np.zeros(len(sigma)) if centre is None else np.asarray(centre, dtype=float)
        self.weight = 1.0 / sigma[self.held]
        self.target = centre[self.held] / sigma[self.held]

    def whitened(self, params: np.ndarray) -> np.ndarray:
        """``r = (p - centre) / σ`` of the held parameters."""
        return self.weight * params[self.held] - self.target

    def residual(self, params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """See :meth:`Prior.residual`."""
        jacobian = np.zeros((len(self.held), self.n_params))
        jacobian[np.arange(len(self.held)), self.held] = self.weight
        return self.whitened(params), jacobian


def ridge_prior(name: str, sigma: np.ndarray, centre: np.ndarray | None = None) -> RidgePrior:
    """See :class:`RidgePrior`."""
    return RidgePrior(name, sigma, centre)


def mean_prior(
    name: str, indices: np.ndarray, n_params: int, sigma: float, weights: np.ndarray | None = None
) -> LinearPrior:
    """Weighted ``mean(p[indices]) ~ N(0, σ²)``; equal weights by default."""
    weights = np.ones(len(indices)) if weights is None else np.asarray(weights, dtype=float)
    row = np.zeros((1, n_params))
    row[0, indices] = weights / weights.sum()
    return LinearPrior(name, row, np.zeros(1), np.array([sigma]))


def knob_mean_prior(
    pattern: str, param_names: Sequence[str], members: Sequence[KnobMember]
) -> LinearPrior:
    """Zero mean over the magnets of the knobs matching ``pattern``: each knob counts per element."""
    indices = np.array(
        [i for i, name in enumerate(param_names) if re.fullmatch(pattern, name)], dtype=int
    )
    if not len(indices):
        raise ValueError(f"zero_mean_knob_pattern {pattern!r} matches no knob")
    counts = Counter()
    for member in members:
        counts[member.knob] += member.weight
    weights = np.array([counts[param_names[i]] for i in indices])
    return mean_prior("knob mean", indices, len(param_names), KNOB_MEAN_SIGMA, weights)


def readout_mean_priors(
    names: list[str], planes: tuple[str, ...], sigma: float, *, roll: bool = False
) -> list[LinearPrior]:
    """Zero-mean priors of the BPM gains of each of ``planes`` and, with ``roll``, of the rolls.

    ``names`` are the parameters the priors act on.
    """
    groups = zero_mean_gain_groups(names, planes)
    priors = [
        mean_prior(f"BPM {plane} gain mean", group, len(names), sigma)
        for plane, group in zip(planes, groups, strict=True)
    ]
    if roll:
        priors.append(mean_prior("BPM roll mean", zero_mean_roll_group(names), len(names), sigma))
    return priors


class Priors:
    """A sum of Gaussian priors: loss ``Σ r·r``, gradient ``2 Jᵀr``, Gauss-Newton Hessian ``2 JᵀJ``.

    Half the Hessian is the priors' share of the posterior inverse covariance.
    """

    def __init__(self, priors: Sequence[Prior], n_params: int) -> None:
        self.priors = list(priors)
        self.n_params = n_params

    @staticmethod
    def _whitened(prior: Prior, params: np.ndarray) -> np.ndarray:
        if isinstance(prior, RidgePrior):
            return prior.whitened(params)
        return prior.residual(params)[0]

    def loss(self, params: np.ndarray) -> float:
        """The prior loss."""
        return float(sum(r @ r for r in (self._whitened(p, params) for p in self.priors)))

    def terms(self, params: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Loss, gradient and Gauss-Newton Hessian."""
        loss, grad, hessian = 0.0, np.zeros(self.n_params), np.zeros((self.n_params,) * 2)
        for prior in self.priors:
            if isinstance(prior, RidgePrior):
                r = prior.whitened(params)
                grad[prior.held] += 2.0 * prior.weight * r
                hessian[prior.held, prior.held] += 2.0 * prior.weight**2
            else:
                r, jac = prior.residual(params)
                grad += 2.0 * jac.T @ r
                hessian += 2.0 * jac.T @ jac
            loss += float(r @ r)
        return loss, grad, hessian

    def precision(self, params: np.ndarray) -> np.ndarray:
        """The priors' share of the inverse covariance at ``params``."""
        return self.terms(params)[2] / 2.0

    def pulls(self, params: np.ndarray) -> dict[str, np.ndarray]:
        """Each prior's whitened residual ``(f(p) - target) / σ`` at ``params``."""
        return {prior.name: self._whitened(prior, params) for prior in self.priors}
