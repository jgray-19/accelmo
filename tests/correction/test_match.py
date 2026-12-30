"""The match on real lattices: the corrected machine, not the correction code, is the judge."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
import tfs

from accelmo.analysis.optics_comparison import FittedModel
from accelmo.backend.madng import MadInterface
from accelmo.correction import (
    BETA,
    COUPLING,
    PHASE,
    TUNE,
    Corrector,
    OpticsGoals,
    load_correctors,
    match_optics,
)
from accelmo.correction.goals import deviation
from accelmo.correction.match import CircuitOptics, design_goals, model_sigma
from accelmo.machine.accelerators import LHC, PSB
from tests.support.closed_twiss import _knob_names

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.serial

QUADS = {"errors": {"quad": {"k1"}}}
#: Trims cost nothing at this size.
FREE = 1.0
RING_TRIMS = ("kbrqf", "kbrqd")


def _twiss(
    accelerator: PSB | LHC, knobs: dict[str, float], trims: dict[str, float]
) -> pd.DataFrame:
    """Optics of a separate MAD-NG machine with ``knobs`` and ``trims`` added to its circuits."""
    machine = MadInterface(accelerator, create_knobs=True)
    machine.update_knob_values(knobs)
    for name, trim in trims.items():
        machine.mad.send(f"MADX['{name}'] = MADX['{name}'] + ({trim!r})")
    twiss = machine.run_twiss(coupling=True, method=6)
    del machine
    return twiss


def _beta_beat(twiss: pd.DataFrame, design: pd.DataFrame) -> float:
    beats = [(twiss[b] / design[b] - 1).to_numpy() for b in ("beta11", "beta22")]
    return float(np.sqrt(np.mean(np.square(beats))))


def _quad_errors(sequence: Path, sigma: float, seed: int) -> pd.Series:
    """Random errors around a common one, which moves both tunes."""
    names = _knob_names(sequence, QUADS)
    values = np.random.default_rng(seed).normal(sigma, sigma, len(names))
    return pd.Series(values, index=names)


def _covariance(knobs: pd.Series, sigma: float | np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        np.diag(np.broadcast_to(sigma, len(knobs)) ** 2), index=knobs.index, columns=knobs.index
    )


def test_circuit_offsets_are_undone_exactly(seq_psb: Path) -> None:
    """The optics errors come from the correctors themselves: the trims are minus the offsets."""
    accelerator = PSB(ring=3, sequence_file=seq_psb)
    probe = MadInterface(accelerator)
    offsets = pd.Series({"kbrqf": 2e-3, "kbrqd": -3e-3})
    state = {n: float(probe.mad[f"MADX.{n}"]) + v for n, v in offsets.items()}
    del probe
    correction = match_optics(
        accelerator,
        FittedModel("Offset", None, state),
        [Corrector(name, FREE) for name in offsets.index],
        OpticsGoals(PHASE | TUNE | BETA),
        min_gain=0.0,
    )
    np.testing.assert_allclose(correction.trims, -offsets, rtol=1e-6)
    summary = correction.summary()
    assert (summary["before"][["q1", "q2"]] > 1e-3).all()
    assert (summary["after"] < 1e-6 * summary["before"]).all()


def test_written_file_corrects_the_true_machine(seq_psb: Path, tmp_path: Path) -> None:
    """The lines of ``_correct.madx``, executed on a separate machine with the errors, bring its tunes back.

    ``changeparameters.madx`` holds the opposite and doubles the tune error, as in omc3.
    """
    accelerator = PSB(ring=3, sequence_file=seq_psb, **QUADS)
    errors = _quad_errors(seq_psb, 1e-3, seed=3)
    correction = match_optics(
        accelerator,
        FittedModel("Errors", None, {}, errors, covariance=_covariance(errors, 1e-7)),
        [Corrector(name, FREE) for name in RING_TRIMS],
        OpticsGoals(TUNE),
        min_gain=0.0,
    )
    correction.write(tmp_path)
    written = {}
    for file in ("changeparameters_correct.madx", "changeparameters.madx"):
        lines = re.findall(r"(?m)^\s*(\S+) = \1 ([+-]\S+);", (tmp_path / file).read_text())
        assert {name for name, _ in lines} == set(RING_TRIMS)
        written[file] = {name: float(value) for name, value in lines}

    def tune_error(trims: dict[str, float]) -> np.ndarray:
        q1, q2 = (_twiss(accelerator, errors.to_dict(), trims).headers[q] for q in ("q1", "q2"))
        return np.array([q1 - design.headers["q1"], q2 - design.headers["q2"]])

    design = _twiss(accelerator, {}, {})
    before = tune_error({})
    assert np.abs(before).max() > 1e-3
    after = tune_error(written["changeparameters_correct.madx"])
    assert np.abs(after).max() < 1e-4 * np.abs(before).max()
    opposite = tune_error(written["changeparameters.madx"])
    np.testing.assert_allclose(opposite, 2 * before, rtol=0.1)

    table = tfs.read(tmp_path / "changeparameters.tfs", index="NAME")["DELTA"]
    np.testing.assert_allclose(table[correction.trims.index], correction.trims, rtol=1e-6)


def test_limits_hold_and_the_others_take_over(seq_psb: Path) -> None:
    """One circuit at its limit: it stops there and the free one is at the best point left to it."""
    accelerator = PSB(ring=3, sequence_file=seq_psb, **QUADS)
    errors = _quad_errors(seq_psb, 1e-3, seed=3)
    model = FittedModel("Errors", None, {}, errors)
    goals = OpticsGoals(TUNE)
    free = match_optics(
        accelerator, model, [Corrector(n, FREE) for n in RING_TRIMS], goals, min_gain=0.0
    )
    half = 0.5 * free.trims["kbrqf"]
    limit = float(free.present["kbrqf"] + half)
    low, high = sorted((float(free.present["kbrqf"]), limit))
    held = match_optics(
        accelerator,
        model,
        [Corrector("kbrqf", FREE, low, high), Corrector("kbrqd", FREE)],
        goals,
        min_gain=0.0,
    )
    assert held.trims["kbrqf"] == pytest.approx(half, rel=1e-9)
    alone = match_optics(
        accelerator,
        FittedModel("Held", None, {"kbrqf": limit}, errors),
        [Corrector("kbrqd", FREE)],
        goals,
        min_gain=0.0,
    )
    assert held.trims["kbrqd"] == pytest.approx(alone.trims["kbrqd"], rel=1e-4)


def test_present_strength_beyond_the_limits_is_refused(seq_psb: Path) -> None:
    with pytest.raises(ValueError, match="outside the limits.*kbrqf"):
        match_optics(
            PSB(ring=3, sequence_file=seq_psb),
            FittedModel("Design", None, {}),
            [Corrector("kbrqf", FREE, -0.1, 0.1)],
            OpticsGoals(TUNE),
            min_gain=0.0,
        )


def test_optics_known_only_by_guess_are_not_chased(seq_psb: Path) -> None:
    """The same fitted errors, well and badly known: badly known beta is left alone, the tunes never."""
    accelerator = PSB(ring=3, sequence_file=seq_psb, **QUADS)
    errors = _quad_errors(seq_psb, 1e-3, seed=3)
    correctors = [Corrector(n, 1e-3) for n in RING_TRIMS]
    trims, tunes = {}, {}
    for sigma in (1e-7, 1e-1):
        model = FittedModel("Errors", None, {}, errors, covariance=_covariance(errors, sigma))
        beta = match_optics(accelerator, model, correctors, OpticsGoals(BETA), min_gain=0.0)
        trims[sigma] = float(np.linalg.norm(beta.trims))
        with_tunes = match_optics(
            accelerator,
            model,
            [Corrector(n, FREE) for n in RING_TRIMS],
            OpticsGoals(BETA | TUNE),
            min_gain=0.0,
        )
        tunes[sigma] = with_tunes.summary().loc[["q1", "q2"]]
    assert trims[1e-1] < 0.05 * trims[1e-7]
    assert (tunes[1e-1]["after"] < 1e-3 * tunes[1e-1]["before"]).all()


def test_sigma_of_a_place_is_the_optics_change_there(seq_psb: Path) -> None:
    """One uncertain quadrupole: sigma at every BPM is how far its 1-sigma error moves beta there."""
    accelerator = PSB(ring=3, sequence_file=seq_psb, **QUADS)
    knobs = pd.Series(0.0, index=_knob_names(seq_psb, QUADS))
    quad, sigma = knobs.index[5], 1e-6
    covariance = _covariance(knobs, 0.0)
    covariance.loc[quad, quad] = sigma**2
    model = FittedModel("One", None, {}, knobs, covariance=covariance)
    found = model_sigma(accelerator, model, OpticsGoals(BETA)).unstack(0)
    design = _twiss(accelerator, {}, {}).loc[found.index]
    moved = _twiss(accelerator, {quad: sigma}, {}).loc[found.index]
    for name, column in (("betx", "beta11"), ("bety", "beta22")):
        change = (moved[column] - design[column]).abs()
        assert change.max() > 5 * change.min()
        np.testing.assert_allclose(found[name], change, atol=2e-3 * change.max())


@pytest.mark.slow
def test_min_gain_leaves_insensitive_circuits_at_zero(seq_b1: Path) -> None:
    """Every trimmed circuit repays ``min_gain`` at the optimum and no untouched one would."""
    accelerator = LHC(beam=1, sequence_file=seq_b1, errors={"quad": {"k1"}, "other_quad": {"k1"}})
    probe = MadInterface(accelerator, create_knobs=True)
    names = [n for n in probe.knob_names if n != "pt"]
    del probe
    errors = pd.Series(np.random.default_rng(5).normal(0, 1e-5, len(names)), index=names)
    model = FittedModel("Errors", None, {}, errors)
    size, goals = 5e-5, OpticsGoals(PHASE | TUNE | BETA)
    correctors = load_correctors(
        accelerator.corrector_files(), ["MQM", "MQT", "MQTL", "MQY"], default_size=size
    )
    everything, few = (
        match_optics(accelerator, model, correctors, goals, min_gain=gain) for gain in (0.0, 100.0)
    )
    used = few.trims != 0
    assert 0 < used.sum() < 0.6 * (everything.trims != 0).sum()
    assert np.linalg.norm(few.trims) < np.linalg.norm(everything.trims)

    design = design_goals(accelerator, FittedModel("Design", None, {}), goals)
    optics = CircuitOptics(accelerator, model, goals, list(few.trims.index))
    value, jacobian = optics(few.trims.to_numpy())
    optics.close()
    difference, slope = deviation(value, design)
    width = goals.tolerances(design.index)
    gain = -size * 2 * (jacobian * (slope / width)[:, None]).T @ (difference / width)
    gain -= 2 * few.trims.to_numpy() / size
    np.testing.assert_allclose(gain[used], 100.0 * np.sign(few.trims[used]), rtol=0.05)
    assert np.abs(gain[~used]).max() < 105.0


@pytest.mark.slow
def test_lhc_beta_beat_and_coupling_of_the_true_machine_shrink(seq_b1: Path) -> None:
    """Gradient errors of all quadrupoles and a skew circuit, corrected by trims that hold few of them."""
    accelerator = LHC(beam=1, sequence_file=seq_b1, errors={"quad": {"k1"}, "other_quad": {"k1"}})
    probe = MadInterface(accelerator, create_knobs=True)
    names = [n for n in probe.knob_names if n != "pt"]
    skew = float(probe.mad["MADX['kqs.a23b1']"]) + 3e-4
    del probe
    errors = pd.Series(np.random.default_rng(5).normal(0, 3e-5, len(names)), index=names)
    correctors = load_correctors(
        accelerator.corrector_files(), ["MQM", "MQT", "MQTL", "MQY", "MQSORG"], default_size=5e-5
    )
    correction = match_optics(
        accelerator,
        FittedModel(
            "Errors", None, {"kqs.a23b1": skew}, errors, covariance=_covariance(errors, 1e-7)
        ),
        correctors,
        OpticsGoals(PHASE | TUNE | BETA | COUPLING),
    )
    design = _twiss(accelerator, {}, {})
    before = _twiss(accelerator, errors.to_dict(), {"kqs.a23b1": 3e-4})
    trims = correction.trims.copy()
    trims["kqs.a23b1"] += 3e-4
    after = _twiss(accelerator, errors.to_dict(), trims.to_dict())
    assert _beta_beat(after, design) < 0.5 * _beta_beat(before, design)

    def coupling(twiss: pd.DataFrame) -> float:
        f = twiss["f1001"].to_numpy(complex) - design["f1001"].to_numpy(complex)
        return float(np.sqrt(np.mean(np.abs(f) ** 2)))

    assert coupling(after) < 0.2 * coupling(before)
