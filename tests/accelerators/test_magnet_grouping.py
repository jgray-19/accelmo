"""Tests for pure accelerator magnet grouping utilities."""

from __future__ import annotations

import pytest

from accelmo.machine.accelerators.magnet_grouping import (
    collapse_psb_grouped_quadrupole_knobs,
    expand_psb_grouped_quadrupole_knobs,
    normalise_lhcbend_magnets,
)


def test_psb_physical_qfo_pair_collapses_to_grouped_knob() -> None:
    assert collapse_psb_grouped_quadrupole_knobs(
        {"BR.QFO111.dk1l": 2e-4, "BR.QFO112.dk1l": 2e-4, "BR.QDE11.dk1l": 1e-4}
    ) == {"BR.QFOCELL11.dk1l": 2e-4, "BR.QDE11.dk1l": 1e-4}


def test_psb_grouped_bend_kick_round_trips_and_rejects_unequal_pairs() -> None:
    expanded = expand_psb_grouped_quadrupole_knobs({"BR.BHZCELL10.dk0l": 3e-3}, group_bends=True)

    assert expanded == {"BR.BHZ101.dk0l": 3e-3, "BR.BHZ102.dk0l": 3e-3}
    assert collapse_psb_grouped_quadrupole_knobs(expanded, group_bends=True) == {
        "BR.BHZCELL10.dk0l": 3e-3
    }
    with pytest.raises(ValueError, match="equal"):
        collapse_psb_grouped_quadrupole_knobs(
            {"BR.BHZ11.dk0l": 1e-4, "BR.BHZ12.dk0l": 2e-4}, group_bends=True
        )


@pytest.mark.parametrize(
    "values, message",
    [
        ({"BR.QFO111.dk1l": 2e-4}, "needs both"),
        ({"BR.QFO111.dk1l": 2e-4, "BR.QFO112.dk1l": 3e-4}, "unequal"),
    ],
)
def test_psb_invalid_physical_qfo_warm_start_is_rejected(values, message) -> None:
    with pytest.raises(ValueError, match=message):
        collapse_psb_grouped_quadrupole_knobs(values)


def test_psb_grouped_qfo_value_expands_to_both_physical_magnets() -> None:
    expanded = expand_psb_grouped_quadrupole_knobs(
        {"BR.QFOCELL11.dk1l": 2e-4},
    )

    assert expanded == {
        "BR.QFO111.dk1l": 2e-4,
        "BR.QFO112.dk1l": 2e-4,
    }


def test_psb_grouped_qfo_value_can_expand_from_the_native_knob_name() -> None:
    expanded = expand_psb_grouped_quadrupole_knobs(
        {
            "BR.QFOCELL11.dk1l": 2e-4,
            "br.qfocell2.tilt": -3e-3,
            "BR.QDE11.dk1l": 1e-4,
        }
    )

    assert expanded == {
        "BR.QFO111.dk1l": 2e-4,
        "BR.QFO112.dk1l": 2e-4,
        "br.qfo21.tilt": -3e-3,
        "br.qfo22.tilt": -3e-3,
        "BR.QDE11.dk1l": 1e-4,
    }


def test_lhc_sbends_are_grouped_with_length_weighted_average() -> None:
    strengths = {
        "MB.A12L1.B1.dk0l": 1.0,
        "MB.B12L1.B1.dk0l": 3.0,
    }
    lengths = {
        "MB.A12L1.B1.dk0l": 1.0,
        "MB.B12L1.B1.dk0l": 3.0,
    }

    assert normalise_lhcbend_magnets(strengths, lengths) == {"MB.12L1.B1.dk0l": pytest.approx(2.5)}


def test_lhc_rbends_are_separated_by_strength_sign() -> None:
    strengths = {
        "MBR.A12L1.TRIM.dk0l": 1.0,
        "MBR.B12L1.TRIM.dk0l": -2.0,
        "MBR.C12L1.TRIM.dk0l": 3.0,
    }
    lengths = dict.fromkeys(strengths, 1.0)

    assert normalise_lhcbend_magnets(strengths, lengths) == {
        "MBR.12L1.TRIM_p.dk0l": pytest.approx(2.0),
        "MBR.12L1.TRIM_n.dk0l": pytest.approx(-2.0),
    }


def test_lhc_unmatched_magnet_strengths_are_preserved() -> None:
    strengths = {
        "MQ.12L1.dk1l": 0.25,
        "UNMATCHED.BEND.dk0l": -0.5,
    }

    assert normalise_lhcbend_magnets(strengths, {}) == strengths


def test_psb_differential_cell_tilt_expands_with_opposite_qde_sign() -> None:
    expanded = expand_psb_grouped_quadrupole_knobs(
        {"BR.QCELL2.tilt": 1e-3, "BR.QFOCELL2.dk1l": 2e-4}, differential_tilt=True
    )

    assert expanded == {
        "BR.QFO21.tilt": 1e-3,
        "BR.QFO22.tilt": 1e-3,
        "BR.QDE2.tilt": -1e-3,
        "BR.QFO21.dk1l": 2e-4,
        "BR.QFO22.dk1l": 2e-4,
    }


def test_psb_differential_cell_tilt_collapses_back() -> None:
    physical = {"BR.QFO21.tilt": 1e-3, "BR.QFO22.tilt": 1e-3, "BR.QDE2.tilt": -1e-3}

    assert collapse_psb_grouped_quadrupole_knobs(physical, differential_tilt=True) == {
        "BR.QCELL2.tilt": 1e-3
    }


def test_psb_differential_cell_dy_round_trips_with_opposite_qde_sign() -> None:
    expanded = expand_psb_grouped_quadrupole_knobs(
        {"BR.QCELL2.dy": 1e-4, "BR.QCELL3.tilt": 1e-3}, differential_dy=True
    )

    assert expanded == {
        "BR.QFO21.dy": 1e-4,
        "BR.QFO22.dy": 1e-4,
        "BR.QDE2.dy": -1e-4,
        "BR.QCELL3.tilt": 1e-3,
    }
    physical = {k: v for k, v in expanded.items() if k.endswith(".dy")}
    assert collapse_psb_grouped_quadrupole_knobs(physical, differential_dy=True) == {
        "BR.QCELL2.dy": 1e-4
    }


@pytest.mark.parametrize(
    "values, message",
    [
        ({"BR.QFO21.tilt": 1e-3, "BR.QFO22.tilt": 1e-3}, "needs"),
        ({"BR.QFO21.tilt": 1e-3, "BR.QFO22.tilt": 1e-3, "BR.QDE2.tilt": 1e-3}, "differential"),
    ],
)
def test_psb_invalid_differential_cell_tilt_is_rejected(values, message) -> None:
    with pytest.raises(ValueError, match=message):
        collapse_psb_grouped_quadrupole_knobs(values, differential_tilt=True)


def test_expand_grouped_covariance_tilt_is_differential():
    """Cell tilt variance 4 and cross term with dk1l 1: QFO tilts +, QDE tilt -, shared fully correlated."""
    import numpy as np
    import pandas as pd

    from accelmo.machine.accelerators.magnet_grouping import expand_psb_grouped_covariance

    names = ["BR.QCELL3.tilt", "BR.QFOCELL3.dk1l"]
    covariance = pd.DataFrame([[4.0, 1.0], [1.0, 9.0]], index=names, columns=names)
    physical = expand_psb_grouped_covariance(covariance, differential_tilt=True)
    qfo1, qfo2, qde = "BR.QFO31.tilt", "BR.QFO32.tilt", "BR.QDE3.tilt"
    assert physical.loc[qfo1, qfo1] == 4.0
    assert physical.loc[qfo1, qfo2] == 4.0
    assert physical.loc[qfo1, qde] == -4.0
    assert physical.loc[qde, qde] == 4.0
    assert physical.loc[qde, "BR.QFO31.dk1l"] == -1.0
    assert physical.loc["BR.QFO31.dk1l", "BR.QFO32.dk1l"] == 9.0
    assert np.allclose(physical, physical.T)
