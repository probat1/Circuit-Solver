"""Tests for frequency sweeps, checked against the textbook filter formulas."""

import cmath
import math
from pathlib import Path

import pytest

from circuit_solver.cli import run_cli
from circuit_solver.errors import ValidationError
from circuit_solver.models import Sweep
from circuit_solver.parser import parse_netlist
from circuit_solver.sweep import format_bode_report, solve_bode, sweep_frequencies

LOW_PASS = "V1 1 0 AC 10 30\nR1 1 2 1k\nC1 2 0 1u\n.AC DEC 20 1 100k"
BAND_PASS = "V1 1 0 AC 1\nL1 1 2 10m\nC1 2 3 100n\nR1 3 0 100\n.AC DEC 20 500 50k"


def test_sweep_frequencies() -> None:
    assert sweep_frequencies(Sweep("LIN", 5, 10, 50)) == [10, 20, 30, 40, 50]
    assert sweep_frequencies(Sweep("DEC", 1, 1, 1000)) == pytest.approx([1, 10, 100, 1000])
    assert sweep_frequencies(Sweep("OCT", 1, 1, 8)) == pytest.approx([1, 2, 4, 8])
    assert sweep_frequencies(Sweep("LIN", 1, 1, 8)) == [1, 8]
    with pytest.raises(ValidationError, match="limit is 2000"):
        sweep_frequencies(Sweep("DEC", 1000, 1, 1e6))


def test_sweep_line_also_sets_the_frequency_of_the_steps() -> None:
    assert parse_netlist(LOW_PASS).frequency == pytest.approx(math.sqrt(1 * 100e3))
    assert parse_netlist(LOW_PASS + "\n.AC 60").frequency == 60
    assert parse_netlist(LOW_PASS.replace("DEC 20 1", "LIN 1 100k")).sweep is None


def test_low_pass_matches_the_formula() -> None:
    bode = solve_bode(parse_netlist(LOW_PASS), "2")
    corner = 1 / (2 * math.pi * 1e3 * 1e-6)
    assert bode.label == "V(2) / V1"
    assert bode.cutoffs == pytest.approx([corner], rel=1e-4)  # the peak is at 1 Hz, not 0 Hz
    for point in bode.points:
        exact = 1 / (1 + 1j * point.frequency / corner)
        assert point.gain_db == pytest.approx(20 * math.log10(abs(exact)), abs=1e-9)
        assert point.phase == pytest.approx(math.degrees(cmath.phase(exact)), abs=1e-9)


def test_band_pass_peak_and_bandwidth_match_the_formulas() -> None:
    bode = solve_bode(parse_netlist(BAND_PASS), "3")
    center = 1 / (2 * math.pi * math.sqrt(10e-3 * 100e-9))
    assert bode.peak.frequency == pytest.approx(center, rel=1e-4)
    assert bode.peak.gain_db == pytest.approx(0, abs=1e-9)
    low, high = bode.cutoffs
    assert high - low == pytest.approx(100 / (2 * math.pi * 10e-3), rel=1e-6)
    assert math.sqrt(low * high) == pytest.approx(center, rel=1e-6)


def test_narrow_resonance_between_two_points_is_found() -> None:
    netlist = BAND_PASS.replace("R1 3 0 100", "R1 3 0 1")  # Q = 316
    bode = solve_bode(parse_netlist(netlist), "3", Sweep("DEC", 10, 600, 40e3))
    assert bode.peak.gain_db == pytest.approx(0, abs=1e-6)
    assert bode.cutoffs[1] - bode.cutoffs[0] == pytest.approx(1 / (2 * math.pi * 10e-3), rel=1e-4)


def test_phase_is_continuous() -> None:
    """Three RC stages turn the phase by nearly -270 degrees without a jump to +90."""
    stages = "\n".join(f"R{n} {n} {n + 1} 1k\nC{n} {n + 1} 0 1u" for n in (1, 2, 3))
    bode = solve_bode(parse_netlist(f"V1 1 0 AC 1\n{stages}\n.AC DEC 20 1 1meg"), "4")
    phases = [p.phase for p in bode.points]
    assert phases[-1] == pytest.approx(-270, abs=1)
    assert max(abs(a - b) for a, b in zip(phases, phases[1:])) < 20


def test_resonance_without_resistance_has_no_limit() -> None:
    netlist = "V1 1 0 AC 1\nL1 1 2 10m\nC1 2 0 100n\nR1 2 0 1000g\n.AC DEC 20 500 50k"
    bode = solve_bode(parse_netlist(netlist), "2")
    assert bode.peak is None and bode.cutoffs == []
    assert "no limit" in format_bode_report(bode)


def test_several_sources_are_compared_with_one_volt() -> None:
    netlist = "V1 1 0 AC 1\nR1 1 2 1k\nI1 0 2 AC 1m\nC1 2 0 1u\n.AC 100"
    bode = solve_bode(parse_netlist(netlist), "2")
    assert bode.label == "V(2) relative to 1 V"
    assert (bode.points[0].frequency, bode.points[-1].frequency) == (1, 10000)


@pytest.mark.parametrize(
    ("netlist", "node", "message"),
    [
        ("V1 1 0 1\nR1 1 0 1", "1", "needs an AC circuit"),
        (LOW_PASS, "0", "Choose one of these nodes: 1, 2"),
        (LOW_PASS, "9", "'9' cannot be the output"),
        ("V1 1 0 AC 0\nR1 1 0 1\n.AC 50", "1", "source with an AC value"),
        (LOW_PASS + "\nV2 3 0 DC 5\nR3 3 0 1", "3", "zero at every frequency"),
    ],
)
def test_bode_errors_are_plain_english(netlist: str, node: str, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        solve_bode(parse_netlist(netlist), node)


def test_cli_prints_the_frequency_response(tmp_path: Path, capsys) -> None:
    path = tmp_path / "filter.cir"
    path.write_text(LOW_PASS)
    assert run_cli([str(path), "--bode", "2"]) == 0
    out = capsys.readouterr().out
    assert "FREQUENCY RESPONSE" in out and ": 159.2 Hz" in out
    assert len(out.split("Phase (deg)")[1].splitlines()) < 30
