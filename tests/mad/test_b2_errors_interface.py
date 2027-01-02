"""LHC b2 dipole errors applied through ``MadInterface(b2_errors=...)``."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import tfs

from accelmo.backend.madng.session import MadInterface
from accelmo.machine.accelerators import LHC

if TYPE_CHECKING:
    from pathlib import Path


def _get_bend_sample(
    interface: MadInterface, limit: int = 20
) -> tuple[list[str], dict[str, float]]:
    """Return the names and lengths of the first ``limit`` beam-2 arc MB bends."""
    interface.mad.send(
        f"""
local names = {{}}
local lengths = {{}}

for _, e in loaded_sequence:iter() do
    if e.kind == "sbend"
        and e.l ~= nil
        and e.l > 0
        and string.match(e.name, "^MB%.[ABC]?%d+[LR][1-8]%.B2$") then
        table.insert(names, e.name)
        lengths[e.name] = e.l
        if #names >= {limit} then
            break
        end
    end
end

{interface.py_name}:send(names, true)
{interface.py_name}:send(lengths, true)
"""
    )
    names = interface.mad.recv()
    lengths = interface.mad.recv()
    return names, lengths


def _write_b2_error_table(
    path: Path, names: list[str], lengths: dict[str, float]
) -> dict[str, float]:
    k1l_values = {name: 2e-4 * float(lengths[name]) for name in names}
    df = tfs.TfsDataFrame({"K1L": [k1l_values[name] for name in names]}, index=names)
    df.index.name = "NAME"
    tfs.write(path, df, save_index="NAME")
    return k1l_values


def _get_bend_k1l(interface: MadInterface, name: str) -> float:
    """Return the thin quadrupole kick knl[2] of a bend (0 when it has no knl)."""
    interface.mad.send(
        f"""
local element = loaded_sequence['{name}']
{interface.py_name}:send(element.knl and element.knl[2] or 0)
"""
    )
    return float(interface.mad.recv())


def _find_untouched_bend(interface: MadInterface, excluded_names: list[str]) -> str:
    interface.mad.send(
        f"""
local excluded = {interface.py_name}:recv()

for _, e in loaded_sequence:iter() do
    if e.kind == "sbend"
        and e.l ~= nil
        and e.l > 0
        and string.match(e.name, "^MB%.[ABC]?%d+[LR][1-8]%.B2$")
        and not excluded[e.name] then
        {interface.py_name}:send(e.name)
        return
    end
end

error("Could not find untouched LHC bend")
"""
    )
    interface.mad.send(dict.fromkeys(excluded_names, True))
    return str(interface.mad.recv())


@pytest.mark.slow
def test_lhc_b2_errors_require_a_machine_state(seq_b2: Path, tmp_path: Path) -> None:
    """b2 errors shift the tunes, so the MAD interface must receive a machine state holding the tune knobs."""
    error_file = tmp_path / "b2.errors"
    _write_b2_error_table(error_file, ["MB.A12L1.B2"], {"MB.A12L1.B2": 14.3})

    with pytest.raises(ValueError, match="designed to compensate"):
        MadInterface(
            accelerator=LHC(beam=2, energy=6800.0, sequence_file=seq_b2, seq_dir=1),
            b2_errors=error_file,
        )


@pytest.mark.slow
def test_lhc_b2_errors_add_to_knl2_and_keep_twiss_stable(seq_b2: Path, tmp_path: Path) -> None:
    clean = MadInterface(accelerator=LHC(beam=2, energy=6800.0, sequence_file=seq_b2, seq_dir=1))
    names, lengths = _get_bend_sample(clean)
    assert names, "Expected to find at least one LHC bend"
    untouched_name = _find_untouched_bend(clean, names)
    nominal = clean.run_twiss(observe=0)
    nominal_k1l = {name: _get_bend_k1l(clean, name) for name in [*names, untouched_name]}
    del clean

    error_file = tmp_path / "b2.errors"
    k1l_values = _write_b2_error_table(error_file, names, lengths)
    # Beam-2 trims that cancel the tune shift of these errors
    compensation = tmp_path / "b2_tune_knobs.txt"
    compensation.write_text("dqx.b2\t-0.426540\ndqy.b2\t0.376529\n")

    with_errors = MadInterface(
        accelerator=LHC(beam=2, energy=6800.0, sequence_file=seq_b2, seq_dir=1),
        b2_errors=error_file,
        machine_state=compensation,
    )
    # Each errored bend's knl[2] grows by its K1L; other bends are unchanged.
    for name in names:
        delta = _get_bend_k1l(with_errors, name) - nominal_k1l[name]
        assert delta == pytest.approx(k1l_values[name], rel=1e-9, abs=1e-15), name
    assert _get_bend_k1l(with_errors, untouched_name) == nominal_k1l[untouched_name]
    # The compensated lattice is stable at the nominal tunes.
    errored = with_errors.run_twiss(observe=0)
    assert errored.q1 == pytest.approx(nominal.q1, abs=1e-4)
    assert errored.q2 == pytest.approx(nominal.q2, abs=1e-4)


SEXTUPOLE = "MS.20R1.B2"


@pytest.mark.slow
def test_a_skew_gradient_in_the_table_couples_the_model(seq_b2: Path, tmp_path: Path) -> None:
    """K1SL of a sextupole gives the coupling RDT of a thin skew quadrupole there, and no tune shift to first order."""
    k1sl = 2e-4
    error_file = tmp_path / "skew.errors"
    tfs.write(error_file, tfs.TfsDataFrame({"NAME": [SEXTUPOLE], "K1L": [0.0], "K1SL": [k1sl]}))
    accelerator = LHC(beam=2, energy=6800.0, sequence_file=seq_b2, seq_dir=1)
    clean = MadInterface(accelerator=accelerator).run_twiss(observe=0, coupling=True)
    model = MadInterface(accelerator=accelerator, machine_state={}, b2_errors=error_file)
    skew = model.run_twiss(observe=0, coupling=True)
    exit_row = int(np.flatnonzero(clean.index == SEXTUPOLE)[0])
    at = clean.iloc[exit_row - 1 : exit_row + 1][["beta11", "beta22"]].mean()  # its centre
    split = np.pi * (clean.headers["q1"] - clean.headers["q2"])
    expected = k1sl * np.sqrt(at["beta11"] * at["beta22"]) / (8 * abs(np.sin(split)))
    change = np.abs((skew["f1001"] - clean["f1001"]).to_numpy(complex))
    np.testing.assert_allclose(np.median(change), expected, rtol=1e-2)
