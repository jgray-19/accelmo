"""Quadrupole BBA through ``ClosedOrbitFitter``: measurements at different machine states.

A quadrupole offset ``dx`` kicks the beam by ``k1 * L * dx``, so changing the quadrupole
strengths between measurements, and the corrector settings with them, makes the offsets
observable from the closed orbit. Each ``ClosedOrbitSeries`` carries the ``machine_state``
(MAD-X globals) it was measured at; the fit sums the series' residual blocks.

``test_absolute_orbits_at_several_states_recover_quad_offsets``
    Absolute orbits at several quadrupole states are fitted jointly: each fit is the
    Gaussian posterior mean under the ``dx``/``dy`` prior (the width the truth is drawn from),
    and five states shrink the posterior variance and the offset error of one state. The
    gain is small: the PSB only exposes two quadrupole globals, kbrqf and kbrqd, so every QF
    scales together and the prior still sets most directions.

``test_reference_subtracted_orbits_at_a_state``
    Orbit changes from the fitter's reference state to each series' state (quadrupole
    strengths and a corrector trim), in the relative mode of the same fitter: the posterior
    mean, reproducing the measured changes within the MAP chi² bound.

``test_mixed_absolute_and_relative_series``
    One absolute and one relative series, at different states, in one fit.

``test_machine_state_does_not_leak_between_series``
    More series than workers: a batch worker restores every global after each series.

``test_fitter_default_and_knobs_file_equal_per_series_state``
    The fitter-level ``machine_state`` (a dict or a knobs file) is the default every series
    inherits, and gives the same fit as spelling the state out on each series.

``test_series_state_is_the_change_from_the_fitter_state``
    A relative series is the change from the fitter's state, which may already stand away from
    the model's own; the fitter records its history.

``test_trim_is_added_to_the_models_own_value``
    A ``trim`` is added to the value the MAD environment holds for the global, with no state naming it,
    and fits like the explicit state of that sum.

``test_shared_reference_matches_per_series_references``
    Series at different states share the one reference solve (the fitter's state) and give the same fit.

``test_series_equal_to_the_reference_state_is_refused``
    A relative series whose state is the reference state measures nothing and is reported.

``test_machine_state_validation``
    An unknown MAD-X name is reported by the worker.
"""

from __future__ import annotations

import time
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from pymadng_utils.io.utils import save_knobs

from accelmo.config import WorkerRuntime
from accelmo.fitting.config import OutputConfig, SequenceConfig
from accelmo.machine.accelerators import PSB
from accelmo.poco import (
    ClosedOrbitFitter,
    ClosedOrbitMeasurement,
    ClosedOrbitSeries,
    LevenbergMarquardtConfig,
)
from accelmo.poco.closed_orbit import difference_orbit
from tests.support.closed_orbit import (
    BPM_RESOLUTION,
    KWARGS,
    STATES,
    TRIM,
    TRUTH_HALF_WIDTH,
    _absolute_series,
    _fitted,
    _orbit,
    _quad_globals,
    _truth,
)
from tests.support.closed_twiss import assert_map_of_noise_free_data
from tests.support.in_flight import evaluations_in_flight

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.serial, pytest.mark.slow]

CORRECTOR = "kbr3dhz2l4"
#: The fitter's own state, which relative series are measured against.
REFERENCE = {CORRECTOR: 0.0}


def _fit(seq_psb: Path, series: list[ClosedOrbitSeries], **kwargs) -> dict[str, float]:
    return _fitted(seq_psb, series, **kwargs)[0]


def _orbit_chi2(measured: pd.DataFrame, refit: pd.DataFrame, variance: float) -> float:
    return float((((refit[["X", "Y"]] - measured[["X", "Y"]]) ** 2) / variance).to_numpy().sum())


def _knob_error(fitted: dict[str, float], truth: dict[str, float]) -> float:
    names = list(truth)
    difference = np.array([fitted[n] - truth[n] for n in names])
    return float(np.linalg.norm(difference) / np.linalg.norm([truth[n] for n in names]))


def _relative_series(seq_psb: Path, truth: dict[str, float], label: str) -> ClosedOrbitSeries:
    """Orbit change from the reference state to the quadrupole state ``label`` with a corrector trim."""
    machine_state = {**_quad_globals(seq_psb, STATES[label]), CORRECTOR: TRIM}
    return ClosedOrbitSeries(
        measurements=(
            ClosedOrbitMeasurement(
                _orbit(seq_psb, truth, machine_state), reference=_orbit(seq_psb, truth, REFERENCE)
            ),
        ),
        machine_state=machine_state,
        label=label,
    )


def test_absolute_orbits_at_several_states_recover_quad_offsets(seq_psb: Path) -> None:
    truth = _truth(seq_psb)
    series = [_absolute_series(seq_psb, truth, label) for label in STATES]

    fits = {n: _fitted(seq_psb, series[:n]) for n in (1, len(series))}
    for n, (fitted, fitter) in fits.items():
        chi2 = sum(
            _orbit_chi2(
                item.measurements[0].orbit,
                _absolute_series(seq_psb, fitted, item.label).measurements[0].orbit,
                BPM_RESOLUTION**2,
            )
            for item in series[:n]
        )
        assert_map_of_noise_free_data(fitter, fitted, truth, chi2)

    (single, one), (joint, five) = fits.values()
    variance_one = np.trace(np.linalg.inv(one.posterior_normal))
    variance_five = np.trace(np.linalg.inv(five.posterior_normal))
    print(f"knob error {_knob_error(single, truth):.3f} -> {_knob_error(joint, truth):.3f}")
    print(f"posterior variance {variance_one:.4e} -> {variance_five:.4e}")
    assert variance_five < variance_one
    assert _knob_error(joint, truth) < _knob_error(single, truth)


def test_reference_subtracted_orbits_at_a_state(seq_psb: Path) -> None:
    truth = _truth(seq_psb, seed=1)
    series = [_relative_series(seq_psb, truth, label) for label in ("nominal", "both", "opposite")]

    fitted, fitter = _fitted(seq_psb, series, machine_state=REFERENCE)

    # A difference of two orbits has twice the BPM variance.
    chi2 = 0.0
    for item in series:
        measurement = item.measurements[0]
        refit = _relative_series(seq_psb, fitted, item.label).measurements[0]
        chi2 += _orbit_chi2(
            measurement.orbit[["X", "Y"]] - measurement.reference[["X", "Y"]],
            refit.orbit[["X", "Y"]] - refit.reference[["X", "Y"]],
            2 * BPM_RESOLUTION**2,
        )
    assert_map_of_noise_free_data(fitter, fitted, truth, chi2)


def test_mixed_absolute_and_relative_series(seq_psb: Path) -> None:
    truth = _truth(seq_psb, seed=2)
    series = [
        _absolute_series(seq_psb, truth, "focusing-up"),
        _relative_series(seq_psb, truth, "defocusing-down"),
    ]

    fitted = _fit(seq_psb, series, machine_state=REFERENCE)

    absolute = _absolute_series(seq_psb, fitted, "focusing-up").measurements[0].orbit
    measured = series[0].measurements[0].orbit
    scale = float(np.abs(measured[["X", "Y"]]).to_numpy().max())
    assert (
        float(np.abs(absolute[["X", "Y"]] - measured[["X", "Y"]]).to_numpy().max()) < 0.05 * scale
    )


def test_machine_state_does_not_leak_between_series(seq_psb: Path) -> None:
    """Five series on one worker give the fit of five series on five workers."""
    truth = _truth(seq_psb, seed=3)
    series = [_absolute_series(seq_psb, truth, label) for label in STATES]

    batched = _fit(seq_psb, series, runtime=WorkerRuntime(1))
    parallel = _fit(seq_psb, series, runtime=WorkerRuntime(len(series)))

    assert max(abs(batched[name] - parallel[name]) for name in truth) < 1e-9


def test_fitter_default_and_knobs_file_equal_per_series_state(
    seq_psb: Path, tmp_path: Path
) -> None:
    truth = _truth(seq_psb, seed=4)
    state = _quad_globals(seq_psb, STATES["both"])
    orbit = (ClosedOrbitMeasurement(_orbit(seq_psb, truth, state)),)
    explicit = _fit(
        seq_psb, [ClosedOrbitSeries(orbit, machine_state=state, absolute_planes=("x", "y"))]
    )

    bare = ClosedOrbitSeries(orbit, absolute_planes=("x", "y"))
    knobs_file = tmp_path / "state.txt"
    save_knobs(state, knobs_file)
    from_dict = _fit(seq_psb, [bare], machine_state=state)
    from_file = _fit(seq_psb, [bare], machine_state=knobs_file)

    for fitted in (from_dict, from_file):
        assert max(abs(fitted[name] - explicit[name]) for name in truth) < 1e-9


def test_series_state_is_the_change_from_the_fitter_state(seq_psb: Path) -> None:
    """With the fitter standing at a corrector kick of 1e-4, a series trimmed to 1e-4 + TRIM is measured against that kick, not zero."""
    truth = _truth(seq_psb, seed=5)
    standing = {**_quad_globals(seq_psb, STATES["both"]), CORRECTOR: 1e-4}
    trimmed = {CORRECTOR: 1e-4 + TRIM}
    signal = _orbit(seq_psb, truth, {**standing, **trimmed})
    reference = _orbit(seq_psb, truth, standing)
    change = signal[["X", "Y"]] - reference[["X", "Y"]]
    series = ClosedOrbitSeries(
        (ClosedOrbitMeasurement(signal, reference=reference),), machine_state=trimmed
    )

    fitter = ClosedOrbitFitter(
        accelerator=PSB(ring=3, sequence_file=seq_psb, **KWARGS),
        sequence_config=SequenceConfig(magnet_range="$start/$end"),
        series=[series],
        lm_config=LevenbergMarquardtConfig(max_iterations=40),
        knob_sigmas=dict.fromkeys(("dx", "dy"), TRUTH_HALF_WIDTH / np.sqrt(3)),
        machine_state=standing,
    )
    try:
        fitted = fitter.run().knobs
    finally:
        fitter.close()

    assert fitter.history, "accepted iterations are recorded"
    losses = [loss for _, loss in fitter.history]
    assert losses == sorted(losses, reverse=True)
    # Tail check: the reproduced orbit change matches the measured one at the standing kick.
    refit = _orbit(seq_psb, fitted, {**standing, **trimmed})
    base = _orbit(seq_psb, fitted, standing)
    residual = (refit[["X", "Y"]] - base[["X", "Y"]]) - change
    assert float(np.abs(residual).to_numpy().max()) < 0.05 * float(np.abs(change).to_numpy().max())


def test_shared_reference_matches_per_series_references(seq_psb: Path) -> None:
    """Series at different states share the single reference solve and fit as if each solved its own."""
    truth = _truth(seq_psb, seed=6)
    state = _quad_globals(seq_psb, STATES["both"])
    reference = _orbit(seq_psb, truth, state)
    series = []
    for corrector in (CORRECTOR, "kbr3dhz8l1"):
        trimmed = _orbit(seq_psb, truth, {**state, corrector: TRIM})
        series.append(
            ClosedOrbitSeries(
                (ClosedOrbitMeasurement(trimmed, reference=reference),),
                machine_state={corrector: TRIM},
            )
        )

    shared = _fit(seq_psb, series, machine_state=state, shared_reference=True)
    own = _fit(seq_psb, series, machine_state=state, shared_reference=False)

    assert max(abs(shared[name] - own[name]) for name in truth) < 1e-9


def test_series_equal_to_the_reference_state_is_refused(seq_psb: Path) -> None:
    truth = _truth(seq_psb)
    orbit = _orbit(seq_psb, truth, {})
    measurement = (ClosedOrbitMeasurement(orbit, reference=orbit),)

    with pytest.raises(ValueError, match="differs from the reference"):
        _fit(seq_psb, [ClosedOrbitSeries(measurement)])


def test_machine_state_validation(seq_psb: Path) -> None:
    truth = _truth(seq_psb)
    measurement = (ClosedOrbitMeasurement(_orbit(seq_psb, truth, {})),)

    with pytest.raises(RuntimeError, match="neither a MAD-X variable nor an element attribute"):
        _fit(
            seq_psb,
            [
                ClosedOrbitSeries(
                    measurement, machine_state={"no_such_global": 1.0}, absolute_planes=("x", "y")
                )
            ],
        )


def test_a_relative_plane_needs_a_reference_orbit(seq_psb: Path) -> None:
    truth = _truth(seq_psb)
    measurement = (ClosedOrbitMeasurement(_orbit(seq_psb, truth, {CORRECTOR: TRIM})),)

    with pytest.raises(ValueError, match="no reference orbit"):
        _fit(seq_psb, [ClosedOrbitSeries(measurement, machine_state={CORRECTOR: TRIM})])


def test_difference_orbit_subtracts_values_and_combines_errors_in_quadrature() -> None:
    index = pd.Index(["a", "b"], name="NAME")
    orbit = pd.DataFrame(
        {"X": [3.0, 5.0], "ERRX": [3.0, 3.0], "Y": [1.0, 2.0], "ERRY": [1.0, 1.0]}, index=index
    )
    reference = pd.DataFrame(
        {"X": [1.0, 2.0], "ERRX": [4.0, 4.0], "Y": [0.5, 0.5], "ERRY": [1.0, 1.0]}, index=index
    )

    delta = difference_orbit(orbit, reference, ("x",))

    np.testing.assert_allclose(delta["X"], [2.0, 3.0])
    np.testing.assert_allclose(delta["ERRX"], 5.0)
    pd.testing.assert_series_equal(delta["Y"], orbit["Y"])
    assert difference_orbit(orbit, None, ()) is orbit


def test_series_with_different_bpms_fit_the_same_in_one_worker(seq_psb: Path) -> None:
    """Two series each miss a different BPM: sharing a worker or a reference must not change the fit."""
    truth = _truth(seq_psb)
    series = []
    for label, drop in (("focusing-up", 2), ("defocusing-down", 5)):
        item = _relative_series(seq_psb, truth, label)
        measurement = item.measurements[0]
        missing = measurement.orbit.index[drop]
        series.append(
            replace(
                item,
                measurements=(
                    ClosedOrbitMeasurement(
                        measurement.orbit.drop(missing),
                        reference=measurement.reference.drop(missing),
                    ),
                ),
            )
        )

    fits = [
        _fit(seq_psb, series, runtime=WorkerRuntime(num_workers=n), shared_reference=shared)
        for n, shared in ((2, False), (1, False), (2, True))
    ]
    for other in fits[1:]:
        np.testing.assert_allclose(
            [other[name] for name in truth],
            [fits[0][name] for name in truth],
            rtol=0,
            atol=1e-12,
        )


@pytest.mark.parametrize("shared_reference", [False, True])
def test_workers_beyond_num_workers_do_not_compute_at_once(
    seq_psb: Path, monkeypatch: pytest.MonkeyPatch, shared_reference: bool
) -> None:
    """Two BPM sets need two workers, a shared reference one more; with ``num_workers=1`` they take turns."""
    truth = _truth(seq_psb)
    series = []
    for label, drop in (("focusing-up", 2), ("defocusing-down", 5)):
        if shared_reference:
            series.append(_relative_series(seq_psb, truth, label))
            continue
        item = _absolute_series(seq_psb, truth, label)
        orbit = item.measurements[0].orbit
        missing = orbit.drop(orbit.index[drop])
        series.append(replace(item, measurements=(ClosedOrbitMeasurement(missing),)))
    peaks = evaluations_in_flight(monkeypatch)
    _fit(seq_psb, series, runtime=WorkerRuntime(num_workers=1), shared_reference=shared_reference)

    assert peaks and max(peaks) == 1


def test_every_run_of_a_fitter_logs_its_workers_in_its_own_run_log(
    seq_psb: Path, tmp_path: Path
) -> None:
    truth = _truth(seq_psb)
    _, fitter = _fitted(
        seq_psb,
        [_absolute_series(seq_psb, truth, "nominal")],
        output_config=OutputConfig(run_log_root=tmp_path / "runs"),
    )
    time.sleep(1.1)  # run log directories are named to the second
    try:
        fitter.run()
    finally:
        fitter.close()

    runs = sorted((tmp_path / "runs").iterdir())
    assert len(runs) == 2
    assert all(list((run / "workers").glob("python*.log")) for run in runs)
