"""Corrector lists: omc3's files and the same format with sizes and limits."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from accelmo.correction import Corrector, load_correctors
from accelmo.machine.accelerators import LHC

if TYPE_CHECKING:
    from pathlib import Path


def test_omc3_lists_of_the_beam_are_read(seq_b1: Path) -> None:
    files = LHC(beam=1, sequence_file=seq_b1).corrector_files()
    correctors = load_correctors(files, ["MQT", "MQY"], default_size=3e-5)
    names = [c.name for c in correctors]
    assert "kqtf.a12b1" in names
    assert "kq4.l2b1" in names
    assert len(names) == len(set(names))
    assert not any(name.endswith("b2") for name in names)
    assert {c.size for c in correctors} == {3e-5}


def test_sizes_and_limits_come_from_the_file(tmp_path: Path) -> None:
    file = tmp_path / "correctors.json"
    file.write_text(json.dumps({"A": {"KQ1": {"size": 1e-5, "min": 0, "max": 2e-3}, "kq2": {}}}))
    assert load_correctors(file, ["A"], default_size=4e-5) == [
        Corrector("kq1", 1e-5, 0.0, 2e-3),
        Corrector("kq2", 4e-5),
    ]
    with pytest.raises(ValueError, match="No trim size"):
        load_correctors(file, ["A"])
    with pytest.raises(ValueError, match="No corrector categories"):
        load_correctors(file, ["B"], default_size=1e-5)


def test_misspelt_setting_is_refused(tmp_path: Path) -> None:
    file = tmp_path / "correctors.json"
    file.write_text(json.dumps({"A": {"kq1": {"size": 1e-5, "maximum": 2e-3}}}))
    with pytest.raises(ValueError, match="maximum"):
        load_correctors(file, ["A"])
