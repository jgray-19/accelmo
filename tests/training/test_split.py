"""Validation files are picked within each machine setting; a single file is never held out."""

from __future__ import annotations

from accelmo.tracking.config.models import MeasurementDetails
from accelmo.tracking.dispatch.split import held_out_indices, measurement_setting


def test_the_first_files_of_every_setting_are_held_out() -> None:
    assert held_out_indices(["a", "a", "a", "b", "c", "c"], 1 / 3) == {0, 4}
    assert held_out_indices([0] * 9, 1 / 3) == {0, 1, 2}


def test_a_setting_with_one_file_trains_on_it() -> None:
    assert held_out_indices(["a", "b"], 0.9) == set()


def test_at_least_one_file_of_a_setting_always_trains() -> None:
    assert held_out_indices([0, 0], 0.99) == {0}


def test_a_zero_fraction_holds_out_nothing() -> None:
    assert held_out_indices([0] * 4, 0.0) == set()


def test_setting_is_the_momentum_and_the_machine_state(tmp_path) -> None:
    knobs = tmp_path / "knobs.txt"
    knobs.write_text("kq\t1.0\n")
    same = MeasurementDetails(machine_state={"kq": 1.0})

    assert measurement_setting(MeasurementDetails(machine_state=knobs)) == measurement_setting(same)
    assert measurement_setting(same) != measurement_setting(MeasurementDetails({"kq": 2.0}))
    assert measurement_setting(same) != measurement_setting(
        MeasurementDetails({"kq": 1.0}, machine_deltap=1e-3)
    )
