"""Loss-only trials of the closed-orbit fit: a rejected Levenberg-Marquardt step costs plain orbits.

On both backends, with one reference orbit shared by every series (a reference worker) and
solved by each series itself.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from accelmo.fitting.pool import WorkerPool
from accelmo.fitting.priors import Priors, ridge_prior
from accelmo.fitting.protocol import Start
from accelmo.poco.fitter import _KnobProblem
from accelmo.poco.workers.closed_orbit import ClosedOrbitWorker
from tests.support.loss_only import SEED, _fitter

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.serial

BACKENDS = ("madng", "xtrack")
KNOB_SPREAD = 2e-3  # integrated dk1l [1/m]
TOL_LOSS = 1e-9  # relative
TOL_FIT = 1e-8  # relative


def _knobs(names: list[str], scale: float) -> dict[str, float]:
    rng = np.random.default_rng(SEED + 1)
    return {name: float(scale * rng.uniform(-KNOB_SPREAD, KNOB_SPREAD)) for name in names}


@pytest.mark.parametrize("shared_reference", [True, False])
@pytest.mark.parametrize("backend", BACKENDS)
def test_trial_loss_equals_the_full_evaluation_loss(
    seq_psb: Path, backend: str, shared_reference: bool
) -> None:
    fitter = _fitter(seq_psb, backend, shared_reference=shared_reference, loss_only_trials=True)
    names = list(fitter.machine.knob_names)
    pool = WorkerPool()
    try:
        for worker_id, (config, data) in enumerate(fitter.worker_payloads):
            pool.spawn(ClosedOrbitWorker, worker_id, data, config, fitter.runtime)
        pool.channels.send_all(Start(dict.fromkeys(names, 0.0)))
        problem = _KnobProblem(
            names,
            lambda knobs, **kwargs: fitter._evaluate_workers(pool.channels, knobs, **kwargs),
            Priors([ridge_prior("knob", fitter.knob_sigma)], len(names)),
            [],
            loss_only_trials=True,
        )
        problem.evaluate(np.zeros(len(names)), iteration=0)  # a full evaluation aligns the series
        for scale in (0.0, 1.0, 1.0 + 1e-6, 0.3, 2.0):
            params = np.array(list(_knobs(names, scale).values()))
            trial = problem.trial_loss(params)
            full = problem.evaluate(params, iteration=1).loss
            assert trial == pytest.approx(full, rel=TOL_LOSS), (backend, shared_reference, scale)
    finally:
        pool.stop()
        fitter.close()


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_fit_is_the_same_with_and_without_loss_only_trials(seq_psb: Path, backend: str) -> None:
    results = {}
    for loss_only_trials in (True, False):
        fitter = _fitter(seq_psb, backend, shared_reference=True, loss_only_trials=loss_only_trials)
        try:
            result = fitter.run()
        finally:
            fitter.close()
        results[loss_only_trials] = result
    on, off = results[True], results[False]
    assert on.diagnostics.iterations > on.diagnostics.accepted_evaluations  # steps were rejected
    assert on.diagnostics.iterations == off.diagnostics.iterations
    assert on.diagnostics.best_loss == pytest.approx(off.diagnostics.best_loss, rel=TOL_FIT)
    fitted_on = np.array([on.knobs[name] for name in sorted(on.knobs)])
    fitted_off = np.array([off.knobs[name] for name in sorted(off.knobs)])
    scale = np.abs(fitted_off).max()
    assert np.abs(fitted_on - fitted_off).max() / scale < TOL_FIT
