"""Tests for expanding and collapsing shared knobs from an accelerator's group rules."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from accelmo.machine.accelerators import PSB, KnobGroupRule


def psb(**grouping) -> PSB:
    return PSB(ring=3, sequence_file="unused.seq", **grouping)


class WeightedTriplet(PSB):
    """One shared dk1l per cell; QFO take it as is, the QDE takes -0.5 of it."""

    def knob_group_rules(self):
        k1 = frozenset({"k1"})
        return (
            KnobGroupRule("quadrupole", k1, r"^BR%.QFO(%d+)%d$", "BR.QCELL%1"),
            KnobGroupRule("quadrupole", k1, r"^BR%.QDE(%d+)$", "BR.QCELL%1", -0.5),
        )


def test_psb_physical_qfo_pair_collapses_to_grouped_knob() -> None:
    accelerator = psb(group_quadrupoles_by_cell=True)
    assert accelerator.normalise_initial_knobs(
        {"BR.QFO111.dk1l": 2e-4, "BR.QFO112.dk1l": 2e-4, "BR.QDE11.dk1l": 1e-4}
    ) == {"BR.QFOCELL11.dk1l": 2e-4, "BR.QDE11.dk1l": 1e-4}


def test_psb_grouped_bend_kick_round_trips_and_rejects_unequal_pairs() -> None:
    accelerator = psb(group_bends_by_cell=True)
    expanded = accelerator.expand_knobs({"BR.BHZCELL10.dk0l": 3e-3})

    assert expanded == {"BR.BHZ101.dk0l": 3e-3, "BR.BHZ102.dk0l": 3e-3}
    assert accelerator.normalise_initial_knobs(expanded) == {"BR.BHZCELL10.dk0l": 3e-3}
    with pytest.raises(ValueError, match="equal"):
        accelerator.normalise_initial_knobs({"BR.BHZ11.dk0l": 1e-4, "BR.BHZ12.dk0l": 2e-4})


@pytest.mark.parametrize(
    "values, message",
    [
        ({"BR.QFO111.dk1l": 2e-4}, "needs all"),
        ({"BR.QFO111.dk1l": 2e-4, "BR.QFO112.dk1l": 3e-4}, "unequal"),
    ],
)
def test_psb_invalid_physical_qfo_warm_start_is_rejected(values, message) -> None:
    with pytest.raises(ValueError, match=message):
        psb(group_quadrupoles_by_cell=True).normalise_initial_knobs(values)


def test_psb_grouped_qfo_value_expands_to_both_physical_magnets() -> None:
    expanded = psb(group_quadrupoles_by_cell=True).expand_knobs(
        {"BR.QFOCELL11.dk1l": 2e-4, "BR.QFOCELL2.tilt": -3e-3, "BR.QDE11.dk1l": 1e-4}
    )

    assert expanded == {
        "BR.QFO111.dk1l": 2e-4,
        "BR.QFO112.dk1l": 2e-4,
        "BR.QFO21.tilt": -3e-3,
        "BR.QFO22.tilt": -3e-3,
        "BR.QDE11.dk1l": 1e-4,
    }


def test_psb_differential_cell_tilt_expands_with_opposite_qde_sign() -> None:
    expanded = psb(group_quadrupoles_by_cell=True, differential_cell_tilt=True).expand_knobs(
        {"BR.QCELL2.tilt": 1e-3, "BR.QFOCELL2.dk1l": 2e-4}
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

    assert psb(differential_cell_tilt=True).normalise_initial_knobs(physical) == {
        "BR.QCELL2.tilt": 1e-3
    }


def test_psb_differential_cell_dy_round_trips_with_opposite_qde_sign() -> None:
    accelerator = psb(differential_cell_dy=True)
    expanded = accelerator.expand_knobs({"BR.QCELL2.dy": 1e-4, "BR.QCELL3.tilt": 1e-3})

    assert expanded == {
        "BR.QFO21.dy": 1e-4,
        "BR.QFO22.dy": 1e-4,
        "BR.QDE2.dy": -1e-4,
        "BR.QCELL3.tilt": 1e-3,
    }
    physical = {k: v for k, v in expanded.items() if k.endswith(".dy")}
    assert accelerator.normalise_initial_knobs(physical) == {"BR.QCELL2.dy": 1e-4}


@pytest.mark.parametrize(
    "values, message",
    [
        ({"BR.QFO21.tilt": 1e-3, "BR.QFO22.tilt": 1e-3}, "needs all"),
        ({"BR.QFO21.tilt": 1e-3, "BR.QFO22.tilt": 1e-3, "BR.QDE2.tilt": 1e-3}, "unequal"),
    ],
)
def test_psb_invalid_differential_cell_tilt_is_rejected(values, message) -> None:
    with pytest.raises(ValueError, match=message):
        psb(differential_cell_tilt=True).normalise_initial_knobs(values)


def test_triplet_gradient_expands_equally_and_collapses_back() -> None:
    accelerator = psb(group_triplets_by_cell=True)
    expanded = accelerator.expand_knobs({"BR.QCELL4.dk1l": 1e-3})

    assert expanded == {"BR.QFO41.dk1l": 1e-3, "BR.QFO42.dk1l": 1e-3, "BR.QDE4.dk1l": 1e-3}
    assert accelerator.normalise_initial_knobs(expanded) == {"BR.QCELL4.dk1l": 1e-3}


def test_rule_weight_scales_each_member_when_expanding_and_collapsing() -> None:
    accelerator = WeightedTriplet(ring=3, sequence_file="unused.seq")
    expanded = accelerator.expand_knobs({"BR.QCELL4.dk1l": 1e-3})

    assert expanded == {"BR.QFO41.dk1l": 1e-3, "BR.QFO42.dk1l": 1e-3, "BR.QDE4.dk1l": -0.5e-3}
    assert accelerator.normalise_initial_knobs(expanded) == {"BR.QCELL4.dk1l": 1e-3}
    with pytest.raises(ValueError, match="unequal"):
        accelerator.normalise_initial_knobs({**expanded, "BR.QDE4.dk1l": 0.5e-3})


def test_result_knobs_are_expanded_with_weights_and_uncertainties_stay_positive() -> None:
    accelerator = WeightedTriplet(ring=3, sequence_file="unused.seq")

    assert accelerator.format_result_knobs({"BR.QCELL4.dk1l": 2e-3})["BR.QDE4.dk1l"] == -1e-3
    assert accelerator.format_result_uncertainties({"BR.QCELL4.dk1l": 2e-3})["BR.QDE4.dk1l"] == 1e-3


def test_expand_grouped_covariance_tilt_is_differential() -> None:
    """Cell tilt variance 4 and cross term with dk1l 1: QFO tilts +, QDE tilt -, shared fully correlated."""
    names = ["BR.QCELL3.tilt", "BR.QFOCELL3.dk1l"]
    covariance = pd.DataFrame([[4.0, 1.0], [1.0, 9.0]], index=names, columns=names)
    physical = psb(group_quadrupoles_by_cell=True, differential_cell_tilt=True).expand_covariance(
        covariance
    )
    qfo1, qfo2, qde = "BR.QFO31.tilt", "BR.QFO32.tilt", "BR.QDE3.tilt"
    assert physical.loc[qfo1, qfo1] == 4.0
    assert physical.loc[qfo1, qfo2] == 4.0
    assert physical.loc[qfo1, qde] == -4.0
    assert physical.loc[qde, qde] == 4.0
    assert physical.loc[qde, "BR.QFO31.dk1l"] == -1.0
    assert physical.loc["BR.QFO31.dk1l", "BR.QFO32.dk1l"] == 9.0


def test_weighted_covariance_scales_with_the_weights() -> None:
    covariance = pd.DataFrame([[4.0]], index=["BR.QCELL3.dk1l"], columns=["BR.QCELL3.dk1l"])
    physical = WeightedTriplet(ring=3, sequence_file="unused.seq").expand_covariance(covariance)

    assert physical.loc["BR.QDE3.dk1l", "BR.QDE3.dk1l"] == 1.0
    assert physical.loc["BR.QFO31.dk1l", "BR.QDE3.dk1l"] == -2.0
    assert np.isclose(physical.loc["BR.QFO31.dk1l", "BR.QFO32.dk1l"], 4.0)
