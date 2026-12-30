"""LHC closed-twiss fit: trim-quadrupole errors recovered from omc3 folders of both beams."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
import tfs

from accelmo.backend.madng import MadInterface
from accelmo.fitting.config import SequenceConfig
from accelmo.machine.accelerators import LHC
from accelmo.optics import OpticsFitter, load_omc3_optics
from accelmo.poco import LevenbergMarquardtConfig

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.serial, pytest.mark.slow, pytest.mark.lhc]

ENERGY = 6800.0
QUADS = {"mqt": {"k1"}}
#: rms of the injected integrated gradient errors (1/m).
DK1L_SIGMA = 2e-5
DPPS = (0.0, 2e-4)
OBSERVABLES = ("mu1", "mu2", "betx", "bety", "dx", "dy")
#: Weights: phase advance (turns), relative beta and dispersion (m).
PHASE_ERROR, BETA_ERROR, DISPERSION_ERROR = 1e-4, 1e-2, 1e-3
COLUMNS = ("betx", "bety", "mu1", "mu2", "dx", "dy")


@dataclass(frozen=True)
class Beam:
    """Sequence fixture and conventions of one beam."""

    sequence: str
    beam: int
    seq_dir: int | None
    #: omc3 measures against the model's BPM order (beam 2 modelled by the beam-4 sequence).
    reverse: bool


BEAMS = {
    "b1": Beam("seq_b1_crossing", beam=1, seq_dir=None, reverse=False),
    "b2": Beam("seq_b2", beam=2, seq_dir=1, reverse=True),
}


def _twiss(accelerator: LHC, knobs: dict[str, float], pt: float) -> pd.DataFrame:
    """Coupled MAD-NG twiss of the machine carrying ``knobs``, at the BPMs."""
    machine = MadInterface(accelerator, create_knobs=True)
    machine.update_knob_values(knobs)
    machine.mad.send(
        f"motws = twiss{{sequence=loaded_sequence, observe=1, X0={{pt={pt:.15e}}}, "
        f"coupling=true, method={accelerator.CLOSED_ORBIT_METHOD}, cotol=1e-11}}"
    )
    twiss = machine.mad.motws.to_df(columns=["name", *COLUMNS]).set_index("name")
    tunes = {q: machine.mad.motws[q] for q in ("q1", "q2")}
    del machine
    twiss.index = twiss.index.astype(str)
    twiss.attrs = tunes
    return twiss


def _write_omc3(folder: Path, twiss: pd.DataFrame, *, reverse: bool) -> None:
    """``twiss`` as omc3's phase, beta and dispersion tables, in omc3's beam direction."""
    folder.mkdir()
    headers = {"Q1": twiss.attrs["q1"] % 1, "Q2": twiss.attrs["q2"] % 1}
    sign = -1.0 if reverse else 1.0  # omc3's x and s point against the model's
    order = slice(None, None, -1) if reverse else slice(None)
    names = list(twiss.index)[order]
    for number, (plane, beta, dispersion) in enumerate(
        (("x", "betx", "dx"), ("y", "bety", "dy")), start=1
    ):
        key = plane.upper()
        advance = (sign * np.diff(twiss[f"mu{number}"].to_numpy()[order])) % 1
        value = twiss[beta].to_numpy()[order]
        tables = {
            "phase": pd.DataFrame(
                {f"PHASE{key}": advance, f"ERRPHASE{key}": PHASE_ERROR, "NAME2": names[1:]},
                index=pd.Index(names[:-1], name="NAME"),
            ),
            "beta_phase": pd.DataFrame(
                {
                    f"BET{key}": value,
                    f"ERRBET{key}": BETA_ERROR * value,
                },
                index=pd.Index(names, name="NAME"),
            ),
            "dispersion": pd.DataFrame(
                {
                    f"D{key}": (sign if plane == "x" else 1.0)
                    * twiss[dispersion].to_numpy()[order],
                    f"ERRD{key}": DISPERSION_ERROR,
                },
                index=pd.Index(names, name="NAME"),
            ),
        }
        for table, frame in tables.items():
            tfs.write(
                folder / f"{table}_{plane}.tfs",
                tfs.TfsDataFrame(frame, headers=headers),
                save_index="NAME",
            )


def _fit(
    accelerator: LHC, measurements: dict[float, pd.DataFrame]
) -> tuple[dict[str, float], float]:
    """Fitted knobs and final chi²."""
    fitter = OpticsFitter(
        accelerator,
        measurements,
        observables=OBSERVABLES,
        sequence_config=SequenceConfig(magnet_range="$start/$end"),
        lm_config=LevenbergMarquardtConfig(max_iterations=15),
    )
    try:
        result = fitter.run()
    finally:
        fitter.close()
    return result.fit_knobs, result.diagnostics.best_loss


@pytest.mark.parametrize("name", sorted(BEAMS))
def test_trim_quadrupole_errors_recovered_on_and_off_momentum(
    name: str, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    beam = BEAMS[name]
    accelerator = LHC(
        beam=beam.beam,
        sequence_file=request.getfixturevalue(beam.sequence),
        energy=ENERGY,
        seq_dir=beam.seq_dir,
        errors=QUADS,
    )
    probe = MadInterface(accelerator, create_knobs=True)
    knob_names = list(probe.knob_names)
    del probe
    rng = np.random.default_rng(7)
    truth = dict(zip(knob_names, rng.normal(0.0, DK1L_SIGMA, len(knob_names)), strict=True))

    measurements, design_beat = {}, []
    for dpp in DPPS:
        pt = accelerator.dp2pt(dpp)
        twiss = _twiss(accelerator, truth, pt)
        folder = tmp_path / f"omc3_{dpp:.0e}"
        _write_omc3(folder, twiss, reverse=beam.reverse)
        measurements[pt] = load_omc3_optics(folder, reverse=beam.reverse)
        design = _twiss(accelerator, {}, pt)
        design_beat.append(np.abs(twiss["betx"] / design["betx"] - 1).max())
    assert min(design_beat) > 1e-2, f"errors only give {min(design_beat):.1e} beta-beat"

    fitted, chi2 = _fit(accelerator, measurements)

    error = np.array([fitted[k] - truth[k] for k in knob_names])
    beats = []
    for pt in measurements:
        true, got = _twiss(accelerator, truth, pt), _twiss(accelerator, fitted, pt)
        beats += [np.abs(got[b] / true[b] - 1).max() for b in ("betx", "bety")]
    print(
        f"{name}: knobs {len(knob_names)}, design beta-beat {design_beat}, chi2 {chi2:.3e}, "
        f"max knob error {np.abs(error).max():.3e} 1/m, max beta error {max(beats):.3e}"
    )
    assert np.abs(error).max() < 1e-13
    assert max(beats) < 2e-11
    assert chi2 < 1e-12
