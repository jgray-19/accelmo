"""Fitted models against measured optics: BPM-to-BPM phase advance and beta beating, with propagated uncertainties.

A fit gives knob values and 1-sigma knob uncertainties. One parametric closed twiss
(:class:`accelmo.backend.protocol.ClosedOrbitEngine`) gives the optics at every BPM and its
derivative with respect to every knob, so an observable and its uncertainty follow from
``sigma^2 = J C J^T`` with ``C`` the knob covariance (diagonal when only per-knob sigmas are
known, the full matrix when one is given).

Each model is compared with an omc3 optics folder (``phase_[xy].tfs``, ``beta_amplitude_[xy].tfs``
or ``beta_phase_[xy].tfs``), read with omc3's own readers. The folder is per model: measure it from
turn-by-turn data with that model's BPM readout already inverted. Each point is
``model - measured``; its error bar is the knob uncertainty and the measured error in quadrature
(the measured one alone for a model without knob uncertainties). The legend headline is the RMS of
the relative difference in percent, per plane.

    python -m accelmo.analysis.optics_comparison --accelerator PSB \\
        --options '{"ring": 3, "sequence_file": "psb3.seq", "errors": {"quad": ["k1"]}}' \\
        --model "Base model" optics_base nominal_state.txt \\
        --model "POCO" optics_poco poco_state.txt poco_knobs.csv \\
        --beta-source amplitude --output-dir plots --stem p17_p23

``--accelerator`` is a class of :mod:`accelmo.machine.accelerators` and ``--options`` the JSON of its
constructor arguments (lists under ``errors`` / ``misalignments`` become sets, ``sequence_file`` a
path). ``--model NAME OPTICS_DIR STATE [KNOBS [COVARIANCE]]``: STATE is a machine-state knobs file,
KNOBS a CSV with columns ``parameter,value[,uncertainty]`` of the accelerator's own knobs,
COVARIANCE a square CSV whose header and index are knob names. A model without KNOBS is the base
model. Writes ``phase_beating_<stem>.png``, ``beta_beating_<source>_<stem>.png`` and ``tune_<stem>.png``
(the model tunes come from the phase at ``$end`` of the same parametric twiss; the omc3 tune has no error).
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from accelmo.backend import get_backend
from accelmo.fitting.worker import WorkerConfig
from accelmo.machine.machine_state import resolve_machine_state

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from accelmo.machine.accelerators.base import Accelerator

logger = logging.getLogger(__name__)

BACKEND = "madng"
MAGNET_RANGE = "$start/$end"
PLANES = ("x", "y")
#: Closed-twiss observables per plane (x, y).
PHASE_OBSERVABLES = ("mu1", "mu2")
BETA_OBSERVABLES = ("betx", "bety")
DISPERSION_OBSERVABLES = ("dx", "dy")
COUPLING_OBSERVABLES = ("f1001",)
BETA_SOURCES = ("amplitude", "phase")
DEFAULT_COLOURS = {"Base model": "0.4", "ACD multi-turn": "C0", "Kicker": "C1", "POCO": "C2"}
#: Horizontal spacing of neighbouring models' points on the plot.
DODGE = 0.12
#: Phase differences are plotted in units of 10^-3 of a turn; beta beating in percent.
PHASE_SCALE = 1e3
BETA_SCALE = 1e2
TUNE_SCALE = 1e3


@dataclass(frozen=True)
class FittedModel:
    """A model: its measured optics folder, machine state and fitted knobs (none for the base)."""

    name: str
    optics_dir: Path
    machine_state: Mapping[str, float]
    knobs: pd.Series | None = None
    sigma: pd.Series | None = None
    covariance: pd.DataFrame | None = None


@dataclass(frozen=True)
class Prediction:
    """Model optics per point, ``(2, n_points)`` (x then y), with the knob sigma if known."""

    points: list[tuple[str, ...]]
    value: np.ndarray
    sigma: np.ndarray | None


@dataclass(frozen=True)
class Comparison:
    """``model - measured`` for one model, with its sigma and the measured value."""

    points: list[tuple[str, ...]]
    difference: np.ndarray
    sigma: np.ndarray
    measured: np.ndarray

    @property
    def relative(self) -> np.ndarray:
        """Difference over the measured value."""
        return self.difference / self.measured

    @property
    def relative_sigma(self) -> np.ndarray:
        """Sigma over the measured value."""
        return self.sigma / self.measured


def read_knobs_csv(path: Path) -> tuple[pd.Series, pd.Series | None]:
    """Fitted values and, when the file has an ``uncertainty`` column, their 1-sigma."""
    table = pd.read_csv(path).set_index("parameter")
    sigma = table["uncertainty"].astype(float) if "uncertainty" in table else None
    return table["value"].astype(float), sigma


def read_covariance_csv(path: Path) -> pd.DataFrame:
    """Square knob covariance; header and index are knob names."""
    return pd.read_csv(path, index_col=0)


def _knob_covariance(model: FittedModel, knob_names: Sequence[str]) -> np.ndarray | None:
    """Covariance in the engine's knob order; zero for knobs the covariance does not list."""
    index = pd.Index(knob_names)
    if model.covariance is not None:
        # Parameters that are not accelerator knobs (gains) do not move the model: drop them.
        return model.covariance.reindex(index=index, columns=index, fill_value=0.0).to_numpy(float)
    if model.sigma is None:
        return None
    return np.diag(model.sigma.reindex(index, fill_value=0.0).to_numpy(float) ** 2)


def _solve_closed_twiss(
    accelerator: Accelerator,
    model: FittedModel,
    observables: Sequence[str],
    magnet_range: str,
    *,
    observe_end: bool = False,
    complex_values: bool = False,
):
    """Names, values ``(n_obs, n_bpms)``, Jacobian ``(n_obs, n_bpms, n_knobs)`` and the covariance.

    ``complex_values`` keeps the imaginary part of complex observables (RDTs), which the engine's
    float solution drops.
    """
    backend = get_backend(BACKEND)
    probe = backend.open_model(accelerator, magnet_range=magnet_range)
    knob_names = list(probe.knob_names)
    probe.close()
    fitted = model.knobs if model.knobs is not None else pd.Series(dtype=float)
    unknown = sorted(set(fitted.index) - set(knob_names))
    if unknown:
        raise ValueError(f"{model.name}: knobs the accelerator does not have: {unknown}")
    values = {name: float(fitted.get(name, 0.0)) for name in knob_names}
    config = WorkerConfig(
        accelerator=accelerator, magnet_range=magnet_range, machine_state=dict(model.machine_state)
    )
    engine = backend.ClosedOrbitEngine(
        config,
        values,
        optics_names=list(observables),
        orbit_coords=[],
        worker_id=0,
        observe_end=observe_end,
    )
    try:
        engine.set_pt(0.0)
        engine.set_knobs(values)
        solution = engine.solve(tuple(observables))
        engine_knobs = list(engine.knob_names)
        if solution is not None and complex_values:
            columns = [*engine._value_columns, *engine._derivative_columns]
            frame = engine.session.mad.closed_tbl.to_df(columns=["name", *columns])
            n_bpms, n_obs, n_knobs = len(frame), len(observables), len(engine_knobs)
            values = frame[engine._value_columns].to_numpy(complex).T
            jacobian = (
                frame[engine._derivative_columns]
                .to_numpy(complex)
                .reshape(n_bpms, n_obs, n_knobs)
                .transpose(1, 0, 2)
            )
    finally:
        engine.close()
    if solution is None:
        raise RuntimeError(f"{model.name}: the closed orbit is lost")
    if not complex_values:
        values, jacobian = solution.values, solution.jacobian[:, :, : len(engine_knobs)]
    return list(solution.names), values, jacobian, _knob_covariance(model, engine_knobs)


def _propagate(jacobian: np.ndarray, covariance: np.ndarray | None) -> np.ndarray | None:
    if covariance is None:
        return None
    return np.sqrt(np.einsum("pik,kl,pil->pi", jacobian, covariance, jacobian))


def model_phase_advance(
    accelerator: Accelerator, model: FittedModel, *, magnet_range: str = MAGNET_RANGE
) -> Prediction:
    """Advance between neighbouring BPMs (turns, x then y) with its propagated knob uncertainty."""
    names, values, jacobian, covariance = _solve_closed_twiss(
        accelerator, model, PHASE_OBSERVABLES, magnet_range
    )
    advance = np.diff(values, axis=1)
    advance -= np.round(advance)
    sigma = _propagate(np.diff(jacobian, axis=1), covariance)
    return Prediction(list(itertools.pairwise(names)), advance, sigma)


def model_beta(
    accelerator: Accelerator, model: FittedModel, *, magnet_range: str = MAGNET_RANGE
) -> Prediction:
    """Beta function at every BPM (x then y) with its propagated knob uncertainty."""
    names, values, jacobian, covariance = _solve_closed_twiss(
        accelerator, model, BETA_OBSERVABLES, magnet_range
    )
    return Prediction([(name,) for name in names], values, _propagate(jacobian, covariance))


def model_dispersion(
    accelerator: Accelerator, model: FittedModel, *, magnet_range: str = MAGNET_RANGE
) -> Prediction:
    """Dispersion ``d(orbit)/d(pt)`` at every BPM (x then y, m) with its propagated knob uncertainty."""
    names, values, jacobian, covariance = _solve_closed_twiss(
        accelerator, model, DISPERSION_OBSERVABLES, magnet_range
    )
    return Prediction([(name,) for name in names], values, _propagate(jacobian, covariance))


def model_coupling(
    accelerator: Accelerator, model: FittedModel, *, magnet_range: str = MAGNET_RANGE
) -> Prediction:
    """``|f1001|`` at every BPM (one row) with its propagated knob uncertainty.

    ``d|f| = Re(conj(f) df) / |f|``, so the Jacobian of the modulus follows from the complex one.
    """
    names, values, jacobian, covariance = _solve_closed_twiss(
        accelerator, model, COUPLING_OBSERVABLES, magnet_range, complex_values=True
    )
    modulus = np.abs(values)
    modulus_jacobian = np.real(np.conj(values)[:, :, None] * jacobian) / modulus[:, :, None]
    return Prediction(
        [(name,) for name in names], modulus, _propagate(modulus_jacobian, covariance)
    )


def model_tune(
    accelerator: Accelerator, model: FittedModel, *, magnet_range: str = MAGNET_RANGE
) -> Prediction:
    """Fractional tunes (x then y) with their propagated knob uncertainty: the phase at ``$end``."""
    _, values, jacobian, covariance = _solve_closed_twiss(
        accelerator, model, PHASE_OBSERVABLES, magnet_range, observe_end=True
    )
    sigma = _propagate(jacobian[:, -1:], covariance)
    return Prediction([("Q",)], values[:, -1:], sigma)


def read_measured_tune(optics_dir: Path) -> dict[str, pd.DataFrame]:
    """Measured fractional tunes from the ``Q1``/``Q2`` headers of ``phase_x.tfs`` (no error)."""
    from omc3.correction.handler import read_measurement_file

    headers = read_measurement_file(Path(optics_dir), "phase_x.tfs").headers
    return {
        plane: pd.DataFrame(
            {"value": [float(headers[f"Q{number}"])], "error": [0.0]},
            index=pd.MultiIndex.from_tuples([("Q",)]),
        )
        for number, plane in enumerate(PLANES, start=1)
    }


def read_measured_phase(optics_dir: Path) -> dict[str, pd.DataFrame]:
    """Measured advance and error per neighbouring BPM pair (omc3 reader), one table per plane."""
    from omc3.correction.handler import get_measurement_data

    keys = [f"PHASE{plane.upper()}" for plane in PLANES]
    _, tables = get_measurement_data(keys, Path(optics_dir), "")
    return {
        plane: pd.DataFrame(
            {
                "value": tables[key][key].to_numpy(float),
                "error": tables[key][f"ERR{key}"].to_numpy(float),
            },
            index=pd.MultiIndex.from_arrays([tables[key].index, tables[key]["NAME2"]]),
        )
        for plane, key in zip(PLANES, keys, strict=True)
    }


def read_measured_beta(optics_dir: Path, source: str) -> dict[str, pd.DataFrame]:
    """Measured beta and error per BPM (omc3 reader) from the ``amplitude`` or ``phase`` method."""
    from omc3.correction.handler import get_measurement_data

    if source not in BETA_SOURCES:
        raise ValueError(f"beta source must be one of {BETA_SOURCES}, got {source!r}")
    keys = [f"BET{plane.upper()}" for plane in PLANES]
    _, tables = get_measurement_data(keys, Path(optics_dir), f"beta_{source}")
    return {
        plane: pd.DataFrame(
            {
                "value": tables[key][key].to_numpy(float),
                "error": tables[key][f"ERR{key}"].to_numpy(float),
            },
            index=pd.MultiIndex.from_arrays([tables[key].index]),
        )
        for plane, key in zip(PLANES, keys, strict=True)
    }


def read_measured_coupling(optics_dir: Path) -> dict[str, pd.DataFrame]:
    """Measured ``|f1001|`` and ``ERRAMP`` per BPM from omc3's ``f1001.tfs`` (one table keyed ``f1001``)."""
    import tfs

    table = tfs.read(Path(optics_dir) / "f1001.tfs", index="NAME")
    frame = pd.DataFrame(
        {"value": table["AMP"].to_numpy(float), "error": table["ERRAMP"].to_numpy(float)},
        index=pd.MultiIndex.from_arrays([table.index]),
    )
    return {"f1001": frame}


def compare(prediction: Prediction, measured: Mapping[str, pd.DataFrame]) -> dict[str, Comparison]:
    """Per measured table (one per prediction row), ``model - measured`` on the shared points."""
    result = {}
    for row, plane in enumerate(measured):
        table = measured[plane]
        points = [point for point in prediction.points if point in table.index]
        columns = [prediction.points.index(point) for point in points]
        reference = table.loc[points]
        value = reference["value"].to_numpy(float)
        difference = prediction.value[row, columns] - value
        model_sigma = 0.0 if prediction.sigma is None else prediction.sigma[row, columns]
        sigma = np.hypot(model_sigma, reference["error"].to_numpy(float))
        result[plane] = Comparison(points, difference, sigma, value)
    return result


def rms_percent(comparison: Comparison) -> float:
    """RMS over points of the relative difference, in percent."""
    return 100 * float(np.sqrt(np.mean(comparison.relative**2)))


def plot_comparison(
    comparisons: Mapping[str, Mapping[str, Comparison]],
    path: Path,
    *,
    title: str,
    ylabel: str,
    scale: float,
    relative: bool,
    point_label,
    colours: Mapping[str, str] | None = None,
) -> None:
    """Per point in each plane: absolute or relative ``model - measured``; legend: RMS of relative (%)."""
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    colours = {**DEFAULT_COLOURS, **(colours or {})}
    common = {
        plane: [
            point
            for point in next(iter(comparisons.values()))[plane].points
            if all(point in c[plane].points for c in comparisons.values())
        ]
        for plane in PLANES
    }
    fig, axes = plt.subplots(2, 1, figsize=(13, 7))
    for ax, plane in zip(axes, PLANES, strict=True):
        points = common[plane]
        x = np.arange(len(points))
        ax.axhline(0, color="k", lw=0.8)
        for number, (name, planes) in enumerate(comparisons.items()):
            comparison = planes[plane]
            keep = [comparison.points.index(point) for point in points]
            offset = (number - (len(comparisons) - 1) / 2) * DODGE
            plotted = comparison.relative if relative else comparison.difference
            error = comparison.relative_sigma if relative else comparison.sigma
            ax.errorbar(
                x + offset,
                plotted[keep] * scale,
                yerr=error[keep] * scale,
                fmt="o",
                ms=4,
                capsize=2,
                lw=1,
                color=colours.get(name, f"C{number}"),
                label=f"{name}: {rms_percent(comparison):.1f}",
            )
        ax.set(ylabel=f"{plane}: {ylabel}")
        ax.set_xticks(x, [point_label(point) for point in points], rotation=60, fontsize=7)
        ax.grid(alpha=0.3)
        ax.legend(
            title="RMS of model $-$ measured (%)",
            fontsize=8,
            title_fontsize=9,
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
        )
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_tune_comparison(
    comparisons: Mapping[str, Mapping[str, Comparison]],
    path: Path,
    *,
    title: str,
    colours: Mapping[str, str] | None = None,
) -> None:
    """Model tune minus measured tune per plane: bars with the knob uncertainty as error bars."""
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    colours = {**DEFAULT_COLOURS, **(colours or {})}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, plane in zip(axes, PLANES, strict=True):
        names = list(comparisons)
        difference = (
            np.array([comparisons[name][plane].difference[0] for name in names]) * TUNE_SCALE
        )
        sigma = np.array([comparisons[name][plane].sigma[0] for name in names]) * TUNE_SCALE
        ax.bar(
            names,
            difference,
            yerr=sigma,
            capsize=4,
            color=[colours.get(name, f"C{i}") for i, name in enumerate(names)],
            edgecolor="k",
            lw=0.5,
        )
        ax.axhline(0, color="k", lw=0.8)
        ax.margins(y=0.25)
        for x, (value, error) in enumerate(zip(difference, sigma, strict=True)):
            above = value >= 0
            ax.annotate(
                rf"${value:+.2f}\pm{error:.2f}$" if error else rf"${value:+.2f}$",
                (x, value + (error if above else -error)),
                xytext=(0, 4 if above else -4),
                textcoords="offset points",
                ha="center",
                va="bottom" if above else "top",
                fontsize=9,
            )
        ax.set(ylabel=rf"model $-$ measured $Q_{plane}$ ($\times10^{{-3}}$)")
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _short(name: str) -> str:
    return name.split(".")[-1]


def _build_accelerator(name: str, options: str) -> Accelerator:
    """The accelerator class *name* built from the JSON constructor arguments *options*."""
    from accelmo.machine import accelerators

    kwargs = json.loads(options)
    for key in ("errors", "misalignments"):
        if key in kwargs:
            kwargs[key] = {family: set(attributes) for family, attributes in kwargs[key].items()}
    if "sequence_file" in kwargs:
        kwargs["sequence_file"] = Path(kwargs["sequence_file"])
    return getattr(accelerators, name)(**kwargs)


def _build_model(spec: Sequence[str]) -> FittedModel:
    name, optics_dir, state, *rest = spec
    knobs = sigma = covariance = None
    if rest:
        knobs, sigma = read_knobs_csv(Path(rest[0]))
    if len(rest) > 1:
        covariance = read_covariance_csv(Path(rest[1]))
    return FittedModel(
        name, Path(optics_dir), resolve_machine_state(Path(state)), knobs, sigma, covariance
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Write the phase-advance and beta-beating comparison plots from the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--accelerator", required=True, help="Class name, e.g. PSB, LHC, SPS.")
    parser.add_argument("--options", default="{}", help="JSON constructor arguments.")
    parser.add_argument(
        "--model",
        nargs="+",
        action="append",
        required=True,
        metavar="NAME OPTICS_DIR STATE [KNOBS [COV]]",
    )
    parser.add_argument("--beta-source", choices=BETA_SOURCES, default="amplitude")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stem", required=True, help="Output file name suffix, e.g. p17_p23.")
    parser.add_argument("--title", required=True)
    args = parser.parse_args(argv)

    accelerator = _build_accelerator(args.accelerator, args.options)
    models = [_build_model(spec) for spec in args.model]
    for model in models:
        if model.knobs is not None and model.sigma is None and model.covariance is None:
            logger.warning(
                "%s: no knob uncertainties, its error bars are the measured ones", model.name
            )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    phase = {
        model.name: compare(
            model_phase_advance(accelerator, model), read_measured_phase(model.optics_dir)
        )
        for model in models
    }
    phase_path = args.output_dir / f"phase_beating_{args.stem}.png"
    plot_comparison(
        phase,
        phase_path,
        title=f"{args.title}: BPM-to-BPM phase advance, model $-$ measured",
        ylabel=r"model $-$ measured ($\times10^{-3}\cdot2\pi$)",
        scale=PHASE_SCALE,
        relative=False,
        point_label=lambda pair: f"{_short(pair[0])}→{_short(pair[1])}",
    )
    beta = {
        model.name: compare(
            model_beta(accelerator, model), read_measured_beta(model.optics_dir, args.beta_source)
        )
        for model in models
    }
    beta_path = args.output_dir / f"beta_beating_{args.beta_source}_{args.stem}.png"
    plot_comparison(
        beta,
        beta_path,
        title=f"{args.title}: beta beating from {args.beta_source}, model $-$ measured",
        ylabel=r"$\Delta\beta/\beta$ (%)",
        scale=BETA_SCALE,
        relative=True,
        point_label=lambda point: _short(point[0]),
    )
    tune = {
        model.name: compare(model_tune(accelerator, model), read_measured_tune(model.optics_dir))
        for model in models
    }
    tune_path = args.output_dir / f"tune_{args.stem}.png"
    plot_tune_comparison(tune, tune_path, title=f"{args.title}: tune, model $-$ measured")
    print(phase_path.resolve())
    print(beta_path.resolve())
    print(tune_path.resolve())


if __name__ == "__main__":
    main()
