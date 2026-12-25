"""Tests for Part 5 (Step Printer) and Part 6 (CLI tool)."""

from circuit_solver.mesh import solve_mesh
from circuit_solver.nodal import solve_nodal
from circuit_solver.parser import parse_netlist
from circuit_solver.printer import format_comparison_report, format_solution_report


def test_step_printer_includes_equations_matrix_elimination_units_and_power() -> None:
    netlist = """
    V1 1 0 10
    R1 1 2 2k
    R2 2 0 3k
    I1 0 2 1m
    .MESH V1 R1 R2
    .MESH R2 I1
    """
    circuit = parse_netlist(netlist)
    nodal_res = solve_nodal(circuit)
    report_full = format_solution_report(nodal_res, show_steps=True)

    assert "Modified Nodal Analysis (MNA)" in report_full
    assert "KCL at node 1" in report_full
    assert "KCL at node 2" in report_full
    assert "Voltage constraint (V1)" in report_full
    assert "Matrix Form [A | b]" in report_full
    assert "Gaussian Elimination (with Partial Pivoting)" in report_full
    assert "Back-Substitution:" in report_full
    assert "V(2) = 7.2 V" in report_full
    assert "1.4 mA" in report_full
    assert "2.4 mA" in report_full
    assert "PASS (Power balances to zero)" in report_full

    # Compact report (show_steps=False) omits Gaussian elimination steps
    report_compact = format_solution_report(nodal_res, show_steps=False)
    assert "Gaussian Elimination" not in report_compact
    assert "V(2) = 7.2 V" in report_compact
    assert "PASS (Power balances to zero)" in report_compact


def test_comparison_report_shows_nodal_mesh_agreement() -> None:
    netlist = """
    V1 1 0 20
    R1 1 2 6
    I1 0 2 4
    R2 2 3 10
    R3 3 0 2
    .MESH V1 R1 I1
    .MESH I1 R2 R3
    """
    circuit = parse_netlist(netlist)
    nodal_res = solve_nodal(circuit)
    mesh_res = solve_mesh(circuit)
    comp_report = format_comparison_report(nodal_res, mesh_res, show_steps=True)

    assert "Supermesh formed" in comp_report
    assert "Supermesh KVL" in comp_report
    assert "PASS — Nodal and Mesh solutions agree!" in comp_report
