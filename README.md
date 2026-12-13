# accelmo

[![Coverage Status](https://github.com/jgray-19/accelmo/actions/workflows/coverage.yml/badge.svg)](https://github.com/jgray-19/accelmo/actions/workflows/coverage.yml)
[![codecov](https://codecov.io/github/jgray-19/accelmo/graph/badge.svg?token=Y1KZACDFPL)](https://codecov.io/github/jgray-19/accelmo)

Estimation of accelerator magnet errors (strengths, misalignments and tilts) from
beam measurements, using gradient-based optimisation of MAD-NG models.

Two families of fit are provided:

| Fit | Data | Entry points |
|---|---|---|
| Tracking | Turn-by-turn BPM data, tracked through the model | `TrackingFitter` with a tracking plan |
| Closed orbit | Closed orbit and phase advance, at one or more machine states | `ClosedOrbitFitter`, `CalibratedClosedOrbitFitter` |
| Closed twiss | Closed orbit, phase advance, beta and dispersion | `ClosedOrbitFitter` with `closed_twiss_series` |

Supported machines: LHC, PSB, SPS and FCC.

Full documentation: <https://jgray-19.github.io/accelmo/>

## Installation

Requires Python 3.11 or later.

```bash
git clone https://github.com/jgray-19/accelmo.git
cd accelmo
uv sync
```

Optional dependency groups:

| Extra | Contents |
|---|---|
| `tracking` | omc3, cpymad, pyarrow, psutil (required by the tracking workflows) |
| `monitor` | Panel, for the live fit monitor (`python -m accelmo.monitor`) |
| `test` | pytest, pytest-cov, pytest-xdist |
| `docs` | Sphinx and theme |
| `dev` | ruff, pre-commit |

```bash
uv sync --extra test --extra docs --extra tracking
```

### Companion packages

Companion packages:

| Package | Purpose |
|---|---|
| [pymadng-utils](https://pypi.org/project/pymadng-utils/) | Shared accelerator abstractions, dp/p and pt conversion, knob-file I/O |
| [xtrack_tools](https://github.com/jgray-19/xtrack_tools) | Tracking helpers and dataframe conversion (tests) |

`pymadng-utils` is a normal dependency. `xtrack_tools` is pinned in the `dev` dependency
group, so `uv sync` installs it.

## Usage

```python
from pathlib import Path

from accelmo.config import OptimiserConfig, TrackingDataConfig, WorkerRuntime
from accelmo.fitting.config import OutputConfig, SequenceConfig
from accelmo.machine.accelerators import LHC
from accelmo.tracking import (
    ArcByArcTrackingPlan,
    FitterOptions,
    MeasurementConfig,
    MeasurementDetails,
    TrackingFitter,
)

accelerator = LHC(beam=1, sequence_file="lhcb1.seq", errors={"quad": {"k1"}})

fitter = TrackingFitter(
    ArcByArcTrackingPlan(["BPM.12R1.B1"], ["BPM.20R1.B1"]),
    accelerator=accelerator,
    solver=OptimiserConfig(
        max_epochs=200,
        warmup_epochs=10,
        warmup_lr_start=1e-6,
        max_lr=1e-4,
        min_lr=1e-6,
    ),
    runtime=WorkerRuntime(num_workers=8),
    tracking_data=TrackingDataConfig(num_batches=4),
    sequence_config=SequenceConfig(magnet_range="$start/$end"),
    measurement_config=MeasurementConfig({Path("measurement.parquet"): MeasurementDetails()}),
    options=FitterOptions(output_config=OutputConfig(write_run_log=False)),
)
result = fitter.run()
print(result.knobs, result.uncertainties, result.diagnostics.reason)
```

See the [user guide](https://jgray-19.github.io/accelmo/user_guide.html) for the other fitters.
`tests/training/` holds end-to-end examples.

## Tests

```bash
uv run pytest -m "not slow"          # fast suite
uv run pytest -m slow                # convergence and end-to-end tests
uv run pytest --cov=accelmo
```

Markers are listed in `pyproject.toml` and `tests/README.md`.

## Documentation

```bash
uv sync --extra docs
cd docs && uv run make html
```

The output is written to `docs/_build/html/index.html`.

## Related repositories

The measurement and campaign workflows built on this package are maintained
separately: `lhc_measurements`, `psb_md`, `psb_loco`, `lhc_loco` and `fcc_loco`.
