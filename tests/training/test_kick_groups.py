"""The shared kick amplitude: the map from fit parameters to kick knobs and its derivatives."""

from __future__ import annotations

import numpy as np
import pytest

from accelmo.config import TrackingParameters
from accelmo.tracking.kick_groups import KickGroups

N_FILES = 4
GROUPS = [[0, 2], [1]]
NAMES = [
    "BR.QFO11.dk1l",
    *(f"{p}ackicker_{q}.volt_f{f}" for f in range(N_FILES) for p in "hv" for q in "ab"),
    "bpmgain.x.BR3.BPM1L3",
]


def _knobs(amplitude: dict[tuple[str, int], float], rng: np.random.Generator) -> dict[str, float]:
    knobs = dict.fromkeys(NAMES, 0.0)
    knobs[NAMES[0]], knobs[NAMES[-1]] = 1e-3, 0.02
    for (plane, file), radius in amplitude.items():
        phase = rng.uniform(-np.pi, np.pi)
        knobs[f"{plane}ackicker_a.volt_f{file}"] = radius * np.cos(phase)
        knobs[f"{plane}ackicker_b.volt_f{file}"] = radius * np.sin(phase)
    return knobs


def _amplitudes() -> dict[tuple[str, int], float]:
    """Files 0 and 2 share, file 1 is its own group, file 3 is in none; planes differ."""
    shared = {0: 2e-6, 1: 3e-6, 2: 2e-6, 3: 5e-6}
    return {(p, f): v * scale for f, v in shared.items() for p, scale in (("h", 1.0), ("v", 0.6))}


def test_parameters_reproduce_knobs_that_respect_the_groups() -> None:
    knobs = _knobs(_amplitudes(), np.random.default_rng(0))
    kicks = KickGroups(NAMES, GROUPS, n_trailing=1)

    params = kicks.params(knobs)

    np.testing.assert_allclose(kicks.knobs(params), [knobs[n] for n in NAMES], rtol=1e-14)
    fitted = dict(zip(kicks.names, params, strict=True))
    assert fitted["hackicker.amp_g0"] == pytest.approx(2e-6, rel=1e-14)
    assert fitted["vackicker.amp_g1"] == pytest.approx(1.8e-6, rel=1e-14)
    assert "hackicker_a.volt_f3" in fitted
    assert "hackicker_b.volt_f0" not in fitted
    # 3 grouped files x 2 planes lose one parameter each, and 4 amplitudes are added.
    assert len(kicks.names) == len(NAMES) - 6 + 4
    assert kicks.names[-1] == NAMES[-1]


def test_files_of_a_group_always_get_the_same_amplitude() -> None:
    rng = np.random.default_rng(1)
    kicks = KickGroups(NAMES, GROUPS, n_trailing=1)

    values = dict(zip(NAMES, kicks.knobs(rng.uniform(0.5, 2.0, len(kicks.names))), strict=True))

    for plane in "hv":
        radius = [
            np.hypot(values[f"{plane}ackicker_a.volt_f{f}"], values[f"{plane}ackicker_b.volt_f{f}"])
            for f in range(N_FILES)
        ]
        assert radius[0] == pytest.approx(radius[2], rel=1e-15)
        assert radius[0] != pytest.approx(radius[1], rel=1e-3)


def test_jacobian_matches_finite_differences() -> None:
    rng = np.random.default_rng(2)
    kicks = KickGroups(NAMES, GROUPS, n_trailing=1)
    params = rng.uniform(0.5, 2.0, len(kicks.names))
    step = 1e-6
    finite = np.column_stack(
        [
            (kicks.knobs(params + step * e) - kicks.knobs(params - step * e)) / (2 * step)
            for e in np.eye(len(params))
        ]
    )

    np.testing.assert_allclose(kicks.jacobian(params), finite, atol=1e-9)


def test_zero_start_kicks_and_unknown_files_are_refused() -> None:
    with pytest.raises(ValueError, match="nonzero start kicks"):
        KickGroups(NAMES, GROUPS).params(dict.fromkeys(NAMES, 0.0))
    with pytest.raises(ValueError, match="of every file"):
        KickGroups(NAMES, [[0, N_FILES]])


@pytest.mark.parametrize("groups", [[], [[]], [[0, 1], [1]]])
def test_config_refuses_empty_or_overlapping_groups(groups) -> None:
    with pytest.raises(ValueError, match="distinct file indices"):
        TrackingParameters(kick_groups=groups)
