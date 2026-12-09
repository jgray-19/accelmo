"""The MAD-NG child process starts with the malloc settings that stop heap grow/trim churn."""

from __future__ import annotations

from pathlib import Path

import pytest

from accelmo.backend.madng.interface import MAD_MALLOC_ENV, MadInterface
from accelmo.machine.accelerators import PSB

pytestmark = pytest.mark.serial


def _child_environ(pid: int) -> dict[str, str]:
    raw = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    return dict(item.decode().split("=", 1) for item in raw if b"=" in item)


def test_mad_child_gets_malloc_env(seq_psb: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in MAD_MALLOC_ENV:
        monkeypatch.delenv(name, raising=False)
    iface = MadInterface(accelerator=PSB(ring=3, sequence_file=seq_psb), discard_mad_output=True)
    try:
        env = _child_environ(iface.mad._MAD__process.process.pid)
    finally:
        iface.close()
    assert {name: env.get(name) for name in MAD_MALLOC_ENV} == MAD_MALLOC_ENV


def test_user_malloc_env_wins(seq_psb: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MALLOC_TOP_PAD_", "1048576")
    iface = MadInterface(accelerator=PSB(ring=3, sequence_file=seq_psb), discard_mad_output=True)
    try:
        env = _child_environ(iface.mad._MAD__process.process.pid)
    finally:
        iface.close()
    assert env["MALLOC_TOP_PAD_"] == "1048576"
