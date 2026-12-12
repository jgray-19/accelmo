"""Tests for LHC accelerator implementation."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pytest
from pymadng_utils.physics import PROTON_MASS_GEV

from accelmo.machine.accelerators import LHC

if TYPE_CHECKING:
    from pathlib import Path


class TestLHCAccelerator:
    """Tests for LHC accelerator class."""

    @pytest.fixture
    def test_sequence_file(self, tmp_path: Path) -> Path:
        """Create a dummy sequence file for testing."""
        seq_file = tmp_path / "test.seq"
        seq_file.write_text("! Dummy sequence file\n")
        return seq_file

    def test_init_basic(self, test_sequence_file: Path) -> None:
        """Test basic LHC initialization."""
        lhc = LHC(
            beam=1,
            kinetic_energy=6800.0,
            sequence_file=str(test_sequence_file),
        )
        assert lhc.beam == 1
        assert lhc.kinetic_energy == pytest.approx(6800.0)
        assert lhc.energy == pytest.approx(6800.0 + PROTON_MASS_GEV)
        assert lhc.errors == {}
        assert lhc.misalignments == {}
        assert lhc.normalise_bends is False
        assert lhc.optimise_energy is False

    def test_init_beam_2(self, test_sequence_file: Path) -> None:
        """Test LHC initialization with beam 2."""
        lhc = LHC(
            beam=2,
            kinetic_energy=6800.0,
            seq_dir=1,
            sequence_file=str(test_sequence_file),
        )
        assert lhc.beam == 2
        assert lhc.seq_name == "lhcb2"

    def test_init_invalid_beam(self, test_sequence_file: Path) -> None:
        """Test that invalid beam numbers raise ValueError."""
        with pytest.raises(ValueError, match="LHC beam must be 1 or 2"):
            LHC(
                beam=3,
                kinetic_energy=6800.0,
                sequence_file=str(test_sequence_file),
            )

    def test_init_beam_zero(self, test_sequence_file: Path) -> None:
        """Test that beam 0 raises ValueError."""
        with pytest.raises(ValueError, match="LHC beam must be 1 or 2"):
            LHC(
                beam=0,
                kinetic_energy=6800.0,
                sequence_file=str(test_sequence_file),
            )

    def test_init_with_optimise_energy(self, test_sequence_file: Path) -> None:
        """Test initialization with energy optimization."""
        lhc = LHC(
            beam=1,
            kinetic_energy=6800.0,
            sequence_file=str(test_sequence_file),
            optimise_energy=True,
        )
        assert lhc.optimise_energy is True

    def test_init_with_bend_errors(self, test_sequence_file: Path) -> None:
        """Test initialization with bend optimization."""
        lhc = LHC(
            beam=1,
            kinetic_energy=6800.0,
            sequence_file=str(test_sequence_file),
            errors={"bend": {"k0"}},
        )
        assert lhc.optimises("bend", "k0")
        assert lhc.normalise_bends is True  # Should default to True when fitting bend k0

    def test_init_with_bend_errors_no_normalise(self, test_sequence_file: Path) -> None:
        """Test initialization with bend optimization but no normalization."""
        lhc = LHC(
            beam=1,
            kinetic_energy=6800.0,
            sequence_file=str(test_sequence_file),
            errors={"bend": {"k0"}},
            normalise_bends=False,
        )
        assert lhc.optimises("bend", "k0")
        assert lhc.normalise_bends is False

    def test_init_normalise_bends_none_without_bends(self, test_sequence_file: Path) -> None:
        """Test normalise_bends defaults to False when bend k0 is not fitted."""
        lhc = LHC(
            beam=1,
            kinetic_energy=6800.0,
            sequence_file=str(test_sequence_file),
            normalise_bends=None,
        )
        assert lhc.normalise_bends is False

    def test_init_with_corrector_errors(self, test_sequence_file: Path) -> None:
        """Test initialization with corrector optimization."""
        lhc = LHC(
            beam=1,
            kinetic_energy=6800.0,
            sequence_file=str(test_sequence_file),
            errors={"corrector": {"kick"}},
        )
        assert lhc.optimises("corrector", "kick")

    def test_init_with_all_optimisations(self, test_sequence_file: Path) -> None:
        """Test initialization with all optimizations enabled."""
        lhc = LHC(
            beam=1,
            kinetic_energy=6800.0,
            sequence_file=str(test_sequence_file),
            optimise_energy=True,
            errors={"bend": {"k0"}, "quad": {"k1"}, "sextupole": {"k2"}, "corrector": {"kick"}},
        )
        assert lhc.optimise_energy is True
        assert lhc.optimises("bend", "k0")
        assert lhc.optimises("quad", "k1")
        assert lhc.optimises("sextupole", "k2")
        assert lhc.optimises("corrector", "kick")

    def test_get_seq_name_beam_1(self, test_sequence_file: Path) -> None:
        """Test seq_name returns correct sequence name for beam 1."""
        lhc = LHC(
            beam=1,
            kinetic_energy=6800.0,
            sequence_file=str(test_sequence_file),
        )
        assert lhc.seq_name == "lhcb1"

    def test_seq_name_beam_2(self, test_sequence_file: Path) -> None:
        """Test seq_name returns correct sequence name for beam 2."""
        lhc = LHC(
            beam=2,
            kinetic_energy=6800.0,
            seq_dir=1,
            sequence_file=str(test_sequence_file),
        )
        assert lhc.seq_name == "lhcb2"

    def test_has_any_optimisation_false(self, test_sequence_file: Path) -> None:
        """Test has_any_optimisation returns False with no optimizations."""
        lhc = LHC(
            beam=1,
            kinetic_energy=6800.0,
            sequence_file=str(test_sequence_file),
        )
        assert lhc.has_any_optimisation() is False

    def test_has_any_optimisation_energy(self, test_sequence_file: Path) -> None:
        """Test has_any_optimisation returns True with energy optimization."""
        lhc = LHC(
            beam=1,
            kinetic_energy=6800.0,
            sequence_file=str(test_sequence_file),
            optimise_energy=True,
        )
        assert lhc.has_any_optimisation() is True

    def test_has_any_optimisation_bends(self, test_sequence_file: Path) -> None:
        """Test has_any_optimisation returns True with bend optimization."""
        lhc = LHC(
            beam=1,
            kinetic_energy=6800.0,
            sequence_file=str(test_sequence_file),
            errors={"bend": {"k0"}},
        )
        assert lhc.has_any_optimisation() is True

    def test_has_any_optimisation_correctors(self, test_sequence_file: Path) -> None:
        """Test has_any_optimisation returns True with corrector optimization."""
        lhc = LHC(
            beam=1,
            kinetic_energy=6800.0,
            sequence_file=str(test_sequence_file),
            errors={"corrector": {"kick"}},
        )
        assert lhc.has_any_optimisation() is True

    def test_log_optimisation_targets_none(self, test_sequence_file: Path, caplog) -> None:
        """Test log_optimisation_targets with no optimizations."""
        lhc = LHC(
            beam=1,
            kinetic_energy=6800.0,
            sequence_file=str(test_sequence_file),
        )
        with caplog.at_level(logging.DEBUG):
            lhc.log_optimisation_targets()
        assert "No optimisation targets set" in caplog.text

    def test_log_optimisation_targets_all(self, test_sequence_file: Path, caplog) -> None:
        """Test log_optimisation_targets logs all optimizations."""
        lhc = LHC(
            beam=1,
            kinetic_energy=6800.0,
            sequence_file=str(test_sequence_file),
            optimise_energy=True,
            errors={"bend": {"k0"}, "quad": {"k1"}, "sextupole": {"k2"}, "corrector": {"kick"}},
        )
        with caplog.at_level(logging.DEBUG):
            lhc.log_optimisation_targets()
        assert "bend k0" in caplog.text
        assert "quad k1" in caplog.text
        assert "sextupole k2" in caplog.text
        assert "corrector kick" in caplog.text
        assert "beam energy" in caplog.text

    def test_format_result_knob_names_with_energy(self, test_sequence_file: Path) -> None:
        """Test format_result_knob_names preserves controller-space pt."""
        lhc = LHC(
            beam=1,
            kinetic_energy=6800.0,
            sequence_file=str(test_sequence_file),
            optimise_energy=True,
        )
        knob_names = ["K1.b1", "pt"]
        result = lhc.format_result_knob_names(knob_names)
        assert "pt" in result
        assert "deltap" not in result

    def test_format_result_knob_names_without_energy(self, test_sequence_file: Path) -> None:
        """Test format_result_knob_names leaves knobs unchanged without energy."""
        lhc = LHC(
            beam=1,
            kinetic_energy=6800.0,
            sequence_file=str(test_sequence_file),
            optimise_energy=False,
        )
        knob_names = ["K1.b1", "pt"]
        result = lhc.format_result_knob_names(knob_names)
        assert result == knob_names
