"""The JSON cache of a sequence is read by all workers at once, not one after another."""

from __future__ import annotations

import fcntl
from typing import TYPE_CHECKING

import pytest

pytest.importorskip("xtrack")

from accelmo.backend.xtrack import sequence

if TYPE_CHECKING:
    from pathlib import Path


def test_cached_environment_is_read_without_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second worker can take the lock while the first one reads the cache."""
    sequence_file = tmp_path / "ring.seq"
    sequence_file.write_text("! unused: the cache is newer\n")
    sequence_file.with_suffix(".json").write_text("{}")

    def read(cache: Path) -> Path:
        with sequence_file.with_suffix(".json.lock").open("w") as other:
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)  # raises while the lock is held
        return cache

    monkeypatch.setattr(sequence.xt.Environment, "from_json", read)

    assert sequence.load_environment(sequence_file) == sequence_file.with_suffix(".json")
