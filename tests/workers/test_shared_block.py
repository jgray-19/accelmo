"""A shared block outlives its readers and is deleted by its creator."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from accelmo.fitting.shared_block import SharedBlock

READER = """
import sys
import numpy as np
from accelmo.fitting.shared_block import SharedBlock
block = SharedBlock.attach(sys.argv[1])
values = np.frombuffer(block.buf, dtype=np.float64, count=4)
print(values.sum())
values = np.ndarray(4, dtype=np.float64, buffer=block.buf)
values[0] = 10.0
del values
block.close()
"""


def _read(name: str) -> str:
    result = subprocess.run(
        [sys.executable, "-c", READER, name], capture_output=True, text=True, check=True
    )
    assert result.stderr == ""  # no resource-tracker "leaked" warning
    return result.stdout.strip()


def test_only_the_creator_deletes_the_block() -> None:
    block = SharedBlock.create(4 * 8)
    values = np.ndarray(4, dtype=np.float64, buffer=block.buf)
    values[:] = [1.0, 2.0, 3.0, 4.0]
    name = block.name
    assert _read(name) == "10.0"
    assert _read(name) == "19.0"  # still there after a reader closed it, with that reader's write
    del values
    block.close()
    with pytest.raises(FileNotFoundError):
        SharedBlock.attach(name)
