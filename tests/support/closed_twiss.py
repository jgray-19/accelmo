"""Optics and orbit measurements and the fits of both."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from accelmo.backend.madng import MadInterface
from accelmo.fitting.config import SequenceConfig
from accelmo.joint import JointFitter, JointMember
from accelmo.machine.accelerators import PSB
from accelmo.optics import OpticsFitter
from accelmo.poco import (
    ClosedOrbitFitter,
    ClosedOrbitMeasurement,
    ClosedOrbitSeries,
    LevenbergMarquardtConfig,
)

if TYPE_CHECKING:
    from pathlib import Path

    from accelmo.poco.fitter import LMFitter


ORBIT_OBSERVABLES = ("x", "y")
#: 1-sigma of one BPM-to-BPM phase advance (turns).
PHASE_ERROR = 1e-4


DELTAS = (-3e-3, 0.0, 3e-3)


#: Relative deviation of a noise-free MAP fit from the linear-model posterior mean.
MAP_LINEARITY_RTOL = 1e-2


#: Model columns to copy into a fake measurement, as measurement column -> twiss column.
MEASURED_FROM_TWISS = {
    "X": "x",
    "Y": "y",
    "BETX": "betx",
    "BETY": "bety",
    "ALFX": "alfx",
    "ALFY": "alfy",
    "DX": "dx",
    "DY": "dy",
    "MUX": "mu1",
    "MUY": "mu2",
}


def _fake_measurement(
    seq_psb: Path,
    knob_values: dict[str, float],
    delta: float,
    accelerator_kwargs: dict,
) -> pd.DataFrame:
    """Twiss the perturbed machine and present the result as an omc3-style measurement.

    ``delta`` is pinned on the initial ``pt`` so twiss returns the off-momentum
    periodic solution - the same fixed-momentum mechanism the worker uses.

    ``MUX`` is the cumulative phase; ``PHASEX`` is the advance to the BPM ``NAME2X``.
    """
    accel = PSB(ring=3, sequence_file=seq_psb, **accelerator_kwargs)
    iface = MadInterface(accel, create_knobs=True)
    iface.update_knob_values(knob_values)
    iface.mad.send(
        f"motws = twiss{{sequence=loaded_sequence, observe=1, "
        f"X0={{pt={delta:.15e}}}, coupling=true, method=6}}"
    )
    twiss = iface.mad.motws.to_df(
        columns=["name", *sorted(set(MEASURED_FROM_TWISS.values()))]
    ).set_index("name")
    del iface

    measurement = pd.DataFrame(
        {measured: twiss[modelled] for measured, modelled in MEASURED_FROM_TWISS.items()},
        index=twiss.index,
    )
    # A noiseless measurement still needs weights. Use a constant, realistic
    # resolution per family so the inverse-variance weighting is exercised
    # (rather than silently falling back to the no-errors branch).
    measurement["ERRX"] = 5e-5
    measurement["ERRY"] = 5e-5
    measurement["ERRBETX"] = 1e-2
    measurement["ERRBETY"] = 1e-2
    measurement["ERRALFX"] = 1e-2
    measurement["ERRALFY"] = 1e-2
    measurement["ERRDX"] = 1e-3
    measurement["ERRDY"] = 1e-3
    for plane in "XY":
        advance = np.mod(np.diff(measurement[f"MU{plane}"].to_numpy()), 1.0)
        measurement[f"PHASE{plane}"] = np.append(advance, np.nan)
        measurement[f"ERRPHASE{plane}"] = PHASE_ERROR
        measurement[f"NAME2{plane}"] = [*measurement.index[1:], None]
    return measurement


def _knob_names(seq_psb: Path, accelerator_kwargs: dict) -> list[str]:
    """Optimisable knob names for a given PSB configuration (excluding momentum)."""
    probe = MadInterface(
        PSB(ring=3, sequence_file=seq_psb, **accelerator_kwargs), create_knobs=True
    )
    names = [k for k in probe.knob_names if k != "pt"]
    del probe
    return names


def orbit_series(
    measurements: dict[float, pd.DataFrame], planes: tuple[str, ...] = ORBIT_OBSERVABLES
) -> list[ClosedOrbitSeries]:
    """One absolute-orbit series per momentum ``pt``."""
    return [
        ClosedOrbitSeries(
            (ClosedOrbitMeasurement(frame, pt=pt),), absolute_planes=planes, label=f"pt={pt:+.3e}"
        )
        for pt, frame in measurements.items()
    ]


def fitters(
    seq_psb: Path,
    measurements: dict[float, pd.DataFrame],
    observables: tuple[str, ...],
    accelerator_kwargs: dict,
    knob_sigmas: dict[str, float] | None = None,
) -> dict[str, ClosedOrbitFitter | OpticsFitter]:
    """The orbit fit and the optics fit of ``observables``, each present when it has any."""
    accelerator = PSB(ring=3, sequence_file=seq_psb, **accelerator_kwargs)
    planes = tuple(name for name in observables if name in ORBIT_OBSERVABLES)
    optics = tuple(name for name in observables if name not in ORBIT_OBSERVABLES)
    common = {
        "lm_config": LevenbergMarquardtConfig(max_iterations=40),
        "knob_sigmas": knob_sigmas,
        "sequence_config": SequenceConfig(magnet_range="$start/$end"),
    }
    members = {}
    if planes:
        members["orbit"] = ClosedOrbitFitter(
            accelerator,
            series=orbit_series(measurements, planes),
            observables=planes,
            **common,
        )
    if optics:
        members["optics"] = OpticsFitter(
            accelerator,
            measurements,
            observables=optics,
            **common,
        )
    return members


def _fitted(
    seq_psb: Path,
    measurements: dict[float, pd.DataFrame],
    observables: tuple[str, ...],
    accelerator_kwargs: dict,
    knob_sigmas: dict[str, float] | None = None,
) -> tuple[dict[str, float], ClosedOrbitFitter]:
    """Fit, jointly for orbit and optics; return the knobs and the fitter's prior and posterior."""
    members = fitters(seq_psb, measurements, observables, accelerator_kwargs, knob_sigmas)
    try:
        if len(members) == 1:
            (fitter,) = members.values()
            knobs, normal = fitter.run().knobs, fitter.posterior_normal
        else:
            joint = JointFitter(
                {name: JointMember(member, "psb") for name, member in members.items()},
                LevenbergMarquardtConfig(max_iterations=40),
            ).run()
            fitter = members["optics"]
            names = [joint.members["optics"][name] for name in fitter.machine.knob_names]
            knobs = fitter.machine.accelerator.format_result_knobs(joint.values("optics"))
            normal = sum(part.loc[names, names] for part in joint.normals.values()).to_numpy()
        fit = SimpleNamespace(
            machine=fitter.machine, knob_sigma=fitter.knob_sigma, posterior_normal=normal
        )
        return knobs, fit
    finally:
        for member in members.values():
            member.close()


def prior_chi2(fitter: LMFitter, knobs: dict[str, float]) -> float:
    """``θᵀPθ`` of the fitter's Gaussian knob prior."""
    sigma = fitter.knob_sigma
    values = np.array([knobs[name] for name in fitter.machine.knob_names])
    return float(np.sum((values[sigma > 0] / sigma[sigma > 0]) ** 2))


def assert_map_of_noise_free_data(
    fitter: LMFitter, fitted: dict[str, float], truth: dict[str, float], data_chi2: float
) -> None:
    """Checks a fit to noise-free data under the Gaussian prior P of ``fitter``.

    The data chi² is 0 at truth, so the minimum obeys χ²_data(θ̂) + θ̂ᵀPθ̂ ≤ θ_trueᵀPθ_true;
    ``data_chi2`` (any subset of the fitted residuals) must respect that bound. For a linear
    model the MAP error is θ̂ - θ_true = -(A + P)⁻¹ P θ_true, with A + P the fitter's
    posterior normal matrix; the closed orbit and twiss are linear in the errors to
    ``MAP_LINEARITY_RTOL``.
    """
    names = fitter.machine.knob_names
    sigma = fitter.knob_sigma
    true = np.array([truth[name] for name in names])
    error = np.array([fitted[name] for name in names]) - true
    prior = np.zeros(len(names))
    prior[sigma > 0] = 1.0 / sigma[sigma > 0] ** 2
    predicted = -np.linalg.solve(fitter.posterior_normal, prior * true)
    deviation = float(np.linalg.norm(error - predicted) / np.linalg.norm(predicted))
    bound = prior_chi2(fitter, truth) - prior_chi2(fitter, fitted)
    print(
        f"MAP error deviation {deviation:.3e}; data chi² {data_chi2:.4e} <= {bound:.4e} "
        f"(truth prior chi² {prior_chi2(fitter, truth):.4e})"
    )
    assert deviation < MAP_LINEARITY_RTOL, f"MAP error deviates {deviation:.3e} from -(A+P)⁻¹Pθ"
    assert data_chi2 <= bound, f"data chi² {data_chi2:.4e} exceeds the MAP bound {bound:.4e}"
