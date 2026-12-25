"""Hand-worked tests for controlled sources, AC analysis, equations, and the power check."""

import cmath
import math

import pytest

from circuit_solver.branches import build_branches, build_power_and_component_results
from circuit_solver.errors import SingularMatrixError
from circuit_solver.mesh import solve_mesh
from circuit_solver.models import Circuit, SolutionResult
from circuit_solver.nodal import solve_nodal
from circuit_solver.parser import parse_netlist
from circuit_solver.printer import compare_solutions, format_solution_report
from circuit_solver.units import format_with_unit


def phasor(magnitude: float, degrees: float) -> complex:
    return cmath.rect(magnitude, math.radians(degrees))


def solve_both(netlist: str) -> tuple[Circuit, list[SolutionResult]]:
    circuit = parse_netlist(netlist)
    results = [solve_nodal(circuit), solve_mesh(circuit)]
    assert compare_solutions(*results)[0]
    assert all(result.power_balanced for result in results)
    return circuit, results


# (netlist, expected node voltages, expected currents), each worked out by hand
HAND_WORKED = {
    # V(2) = 1 * 4/5 = 0.8 V, so V(3) = -10 * 0.8 = -8 V
    "E_voltage_amplifier": (
        "V1 1 0 1\nR1 1 2 1k\nR2 2 0 4k\nE1 3 0 2 0 -10\nR3 3 0 2k",
        {"2": 0.8, "3": -8.0},
        {"E1": 0.004},
    ),
    # V(2) = 5 V. G1 pulls 2 mS * 5 V = 10 mA out of node 3, through 1k: V(3) = -10 V
    "G_transconductance": (
        "V1 1 0 10\nR1 1 2 1k\nR2 2 0 1k\nG1 3 0 2 0 2m\nR3 3 0 1k",
        {"2": 5.0, "3": -10.0},
        {"G1": 0.01},
    ),
    # I(V1) = -10/1k = -10 mA. F1 = 3 * I(V1) = -30 mA from 2 to 0: V(2) = 30 mA * 100 = 3 V
    "F_current_mirror": (
        "V1 1 0 10\nR1 1 0 1k\nF1 2 0 V1 3\nR2 2 0 100",
        {"2": 3.0},
        {"V1": -0.01, "F1": -0.03},
    ),
    # H1 = 500 * I(V1) = 500 * (-10 mA) = -5 V, so I(H1) = 5 V / 1k = 5 mA
    "H_transresistance": (
        "V1 1 0 10\nR1 1 0 1k\nH1 2 0 V1 500\nR2 2 0 1k",
        {"2": -5.0},
        {"H1": 0.005},
    ),
    # At DC, L1 is a short and C1 is open: a plain 10 V divider, 10 mA, V(3) = 5 V
    "L_and_C_at_dc": (
        "V1 1 0 10\nR1 1 2 500\nL1 2 3 10m\nR2 3 0 500\nC1 3 0 1u",
        {"2": 5.0, "3": 5.0},
        {"L1": 0.01, "C1": 0.0},
    ),
    # R = |Xc| = 1k: V(2) = 10 / (1 + j) = 7.0711 V at -45 degrees
    "AC_rc_low_pass": (
        f"V1 1 0 AC 10\nR1 1 2 1k\nC1 2 0 {1 / (2 * math.pi * 1e6)!r}\n.AC 1k",
        {"2": phasor(10 / math.sqrt(2), -45)},
        {"C1": phasor(0.01 / math.sqrt(2), 45)},
    ),
    # Series resonance: L and C cancel, so I = 10/100 = 0.1 A at 30 degrees, V(L) = j100 * I
    "AC_series_resonance": (
        f"V1 1 0 AC 10 30\nR1 1 2 100\nL1 2 3 {100 / (2 * math.pi * 50)!r}\n"
        f"C1 3 0 {1 / (2 * math.pi * 50 * 100)!r}\n.AC LIN 1 50 50",
        {"2": 0j, "3": phasor(10, -60)},
        {"R1": phasor(0.1, 30)},
    ),
}


@pytest.mark.parametrize("name", HAND_WORKED)
def test_hand_worked_circuits(name: str) -> None:
    netlist, voltages, currents = HAND_WORKED[name]
    _, results = solve_both(netlist)
    for result in results:
        assert "Net Power Sum        : 0 W" in format_solution_report(result)
        for node, expected in voltages.items():
            assert abs(result.node_voltages[node] - expected) < 1e-9
        for comp, expected in currents.items():
            assert abs(result.component_results[comp].current - expected) < 1e-9


def test_ac_power_is_split_into_real_and_reactive() -> None:
    # Z = 30 + j40, |Z| = 50, I = 100/50 = 2 A peak: P = 1/2 * 4 * 30 = 60 W, Q = 80 var
    _, results = solve_both(
        f"V1 1 0 AC 100\nR1 1 2 30\nL1 2 0 {40 / (2 * math.pi * 50)!r}\n.AC 50"
    )
    for result in results:
        assert result.component_results["R1"].power == pytest.approx(60 + 0j)
        assert result.component_results["L1"].power == pytest.approx(80j)
        assert result.component_results["V1"].power == pytest.approx(-60 - 80j)
        assert result.component_results["L1"].role == "Idle (0 W)"
        assert "80 var" in format_solution_report(result)


def test_loop_of_controlled_voltage_sources_can_be_solved() -> None:
    # H1 = 5 * I(V1) sits in parallel with V1 = 10 V, which forces I(V1) = 2 A
    _, results = solve_both("V1 1 0 10\nR1 1 0 10\nH1 1 0 V1 5")
    for result in results:
        assert result.component_results["V1"].current == pytest.approx(2.0)
        assert result.component_results["H1"].current == pytest.approx(-3.0)


def test_unsolvable_controlled_source_gives_plain_english_error() -> None:
    # E1 copies V1 exactly and is parallel to it, so the split of current is unknown
    circuit = parse_netlist("V1 1 0 10\nR1 1 0 10\nE1 1 0 1 0 1")
    for solve in (solve_nodal, solve_mesh):
        with pytest.raises(SingularMatrixError, match=r"Singular matrix"):
            solve(circuit)


def test_equations_have_no_double_signs() -> None:
    netlist = "V1 1 0 -20\nR1 1 2 6\nI1 0 2 -4\nV2 3 2 5\nR2 3 0 2\nE1 4 0 2 0 -3\nR3 4 0 1"
    circuit, (nodal, mesh) = solve_both(netlist)
    listed = solve_mesh(circuit, loops=[["V1", "R1", "I1"], ["V2", "I1", "R2"], ["E1", "R3"]])
    equations = nodal.equations + mesh.equations + listed.equations
    for equation in equations:
        for untidy in ("- -", "+ -", "- +", "+ +", "(+", "(- ", ": +", ": - "):
            assert untidy not in equation, equation
    assert any("+ 4 A" in equation for equation in nodal.equations)
    assert any("Supermesh KVL" in equation for equation in listed.equations)


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_power_check_is_equally_strict_for_every_circuit_size(scale: float) -> None:
    circuit = parse_netlist(f"V1 1 0 {10 * scale!r}\nR1 1 0 10k")
    volts = {"0": 0.0, "1": 10 * scale}
    amps = 1e-3 * scale

    def balanced(resistor_current: float) -> bool:
        currents = {"V1": -amps, "R1": resistor_current}
        return build_power_and_component_results(
            circuit, build_branches(circuit), volts, currents
        )[4]

    assert balanced(amps)
    assert not balanced(amps * 1.00001)
    assert not balanced(amps * 0.5)


def test_circuit_where_no_current_flows_is_balanced_and_agrees() -> None:
    _, results = solve_both("V1 0 1 AC 450 9\nL1 1 4 38u\nR1 1 2 8\nL2 2 4 106u\n.AC 50")
    for result in results:
        assert all(comp.current == 0 for comp in result.component_results.values())


def test_very_large_resistors_are_not_mistaken_for_open_circuits() -> None:
    _, results = solve_both("V1 1 0 10\nR1 1 2 5000g\nR2 2 0 5000g")
    for result in results:
        assert result.node_voltages["2"] == pytest.approx(5.0)


def test_format_phasors_and_tiny_power() -> None:
    assert format_with_unit(phasor(5, 30), "V") == "5 V \u2220 30\u00b0"
    assert format_with_unit(complex(-5, -0.0), "V") == "5 V \u2220 180\u00b0"
    assert format_with_unit(0j, "A") == "0 A"
    assert format_with_unit(4e-14, "W") == "40 fW"
