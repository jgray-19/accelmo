"""Fixtures shared by the closed-orbit fit tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path


#: Corrector variables of the PSB sequence, renamed ``k_<corrector>`` in the copy.
RENAMED = {"kbr3dhz2l4": "k_dhz2l4", "kbr3dhz8l1": "k_dhz8l1"}


#: Vertical correctors renamed the same way, for the BPM y gain tests.
RENAMED_VERTICAL = {"kbr3dvt2l4": "k_dvt2l4", "kbr3dvt8l1": "k_dvt8l1"}


@pytest.fixture(scope="module")
def seq_k(seq_psb: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    text = seq_psb.read_text()
    for old, new in RENAMED.items():
        assert old in text
        text = text.replace(old, new)
    path = tmp_path_factory.mktemp("psb_k") / seq_psb.name
    path.write_text(text)
    return path


@pytest.fixture(scope="module")
def seq_kv(seq_psb: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    text = seq_psb.read_text()
    for old, new in RENAMED_VERTICAL.items():
        assert old in text
        text = text.replace(old, new)
    path = tmp_path_factory.mktemp("psb_kv") / seq_psb.name
    path.write_text(text)
    return path
