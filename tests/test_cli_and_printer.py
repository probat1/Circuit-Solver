"""Tests for Part 5 (Step Printer) and Part 6 (CLI tool & Streamlit page)."""

import io
from pathlib import Path
import subprocess
import sys

import pytest
from streamlit.testing.v1 import AppTest

from circuit_solver.cli import run_cli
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


def test_cli_nodal_mesh_both_and_save_report(tmp_path: Path, capsys) -> None:
    cir_file = tmp_path / "divider.cir"
    cir_file.write_text("V1 1 0 12\nR1 1 2 2k\nR2 2 0 4k\n", encoding="utf-8")
    report_file = tmp_path / "out" / "report.txt"

    exit_code = run_cli(
        [
            str(cir_file),
            "--method",
            "both",
            "--loops",
            "V1 R1 R2",
            "--steps",
            "--save",
            str(report_file),
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "V(2) = 8 V" in captured.out
    assert "PASS — Nodal and Mesh solutions agree!" in captured.out
    assert report_file.is_file()
    saved_text = report_file.read_text(encoding="utf-8")
    assert "Gaussian Elimination" in saved_text
    assert "V(2) = 8 V" in saved_text


def test_cli_errors_print_plain_english_without_traceback(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad_no_ground.cir"
    bad_file.write_text("V1 1 2 10\nR1 1 2 1k\n", encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "-m", "circuit_solver", str(bad_file)],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parent.parent,
        check=False,
    )
    assert proc.returncode == 1
    assert "Error: Missing ground node" in proc.stderr
    assert "Traceback" not in proc.stderr
    assert "Traceback" not in proc.stdout


def test_streamlit_app_renders_examples_and_handles_errors() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception
    assert len(at.success) >= 1

    # Switch to Compare Both (Nodal & Mesh)
    at.selectbox[1].set_value("Compare Both (Nodal & Mesh)").run()
    assert not at.exception
    assert any("agree" in s.value for s in at.success)

    # Enter an invalid netlist (zero resistance) and confirm plain-English st.error, no exception
    at.text_area[0].set_value("V1 1 0 10\nR1 1 0 0").run()
    assert not at.exception
    assert len(at.error) == 1
    assert "strictly greater than zero" in at.error[0].value


def test_all_example_netlist_files_solve_with_both_methods(capsys) -> None:
    examples_dir = Path(__file__).resolve().parent.parent / "examples"
    cir_files = sorted(examples_dir.glob("*.cir"))
    assert len(cir_files) == 8
    for cir_file in cir_files:
        rc = run_cli([str(cir_file), "--method", "both", "--steps"])
        assert rc == 0, f"CLI failed on example {cir_file.name}"
        out = capsys.readouterr().out
        assert "PASS — Nodal and Mesh solutions agree!" in out


# 1 mOhm in series with 10 GOhm: too extreme for Nodal in floating point, exact for Mesh.
STIFF_NETLIST = "I1 0 1 1\nR1 1 2 1m\nR2 2 0 10g"


def _app_in_mode(method: str) -> AppTest:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15).run()
    return at.selectbox[1].set_value(method).run()


def test_streamlit_compare_reports_real_disagreement() -> None:
    at = _app_in_mode("Compare Both (Nodal & Mesh)")
    at.text_area[0].set_value(STIFF_NETLIST).run()
    at.text_area[1].set_value("I1 R1 R2").run()

    assert not at.exception
    assert not any("agree" in s.value for s in at.success)
    assert any("do not agree" in e.value for e in at.error)


def test_comparison_tolerance_scales_with_circuit_size() -> None:
    # 10 kV circuit: Nodal and Mesh differ by about 6 uV, which is only rounding.
    circuit = parse_netlist("I1 0 1 1m\nR1 1 2 1\nR2 2 0 10meg\n.MESH I1 R1 R2")
    report = format_comparison_report(solve_nodal(circuit), solve_mesh(circuit))
    assert "PASS — Nodal and Mesh solutions agree!" in report

    circuit = parse_netlist(STIFF_NETLIST + "\n.MESH I1 R1 R2")
    report = format_comparison_report(solve_nodal(circuit), solve_mesh(circuit))
    assert "MISMATCH" in report


def test_streamlit_keeps_custom_loops_when_switching_methods() -> None:
    at = _app_in_mode("Mesh Analysis")
    at.text_area[0].set_value("V1 1 0 9\nRa 1 2 1k\nRb 2 0 2k").run()
    at.text_area[1].set_value("V1 Ra Rb").run()

    at.selectbox[1].set_value("Nodal Analysis (MNA)").run()
    at.run()  # an extra rerun while the loops box is hidden must not lose it either
    at.selectbox[1].set_value("Mesh Analysis").run()
    assert at.text_area[1].value == "V1 Ra Rb"
    assert not at.error

    # Picking an example clears the loops typed for the last circuit; none are needed
    at.selectbox[1].set_value("Nodal Analysis (MNA)").run()
    at.selectbox[0].set_value("Voltage Divider").run()
    at.selectbox[1].set_value("Mesh Analysis").run()
    assert at.text_area[1].value == ""
    assert not at.error


def test_every_streamlit_example_solves_with_both_methods() -> None:
    at = _app_in_mode("Compare Both (Nodal & Mesh)")
    for name in at.selectbox[0].options:
        at.selectbox[0].set_value(name).run()
        assert not at.exception, name
        assert not at.error, name
        assert not at.warning, name
        assert any("agree" in s.value for s in at.success), name


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1252"])
@pytest.mark.parametrize("use_stdin", [False, True])
def test_cli_reads_common_windows_encodings(
    encoding: str, use_stdin: bool, tmp_path: Path, capsys, monkeypatch
) -> None:
    raw = "V1 1 0 10\nR1 1 0 1k ; draws 10000 µA\n".encode(encoding)
    cir_file = tmp_path / "windows.cir"
    cir_file.write_bytes(raw)
    if use_stdin:
        monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8"))

    assert run_cli(["-" if use_stdin else str(cir_file)]) == 0
    assert "V(1) = 10 V" in capsys.readouterr().out


def _ladder(sections: int) -> str:
    """A resistor ladder with `sections` + 2 unknowns."""
    lines = ["V1 1 0 10"]
    for n in range(1, sections + 1):
        lines += [f"R{n}a {n} {n + 1} 1k", f"R{n}b {n + 1} 0 1k"]
    return "\n".join(lines)


def test_short_reports_keep_every_row_operation_but_fewer_matrices() -> None:
    small, large = (solve_nodal(parse_netlist(_ladder(n))) for n in (2, 8))
    for result, matrices in ((small, len(small.unknown_names)), (large, 2)):
        short = format_solution_report(result)
        full = format_solution_report(result, full_matrices=True)
        steps = result.gaussian_result.steps
        assert full.count("RHS (b)") == 1 + len(steps)
        assert short.count("RHS (b)") <= matrices  # the first matrix, then one per column
        for step in steps:
            assert step.description.split(": ", 1)[1] in short
    assert len(short.splitlines()) < len(full.splitlines()) / 2


def test_streamlit_shows_diagram_bode_plot_and_every_matrix() -> None:
    at = _app_in_mode("Nodal Analysis (MNA)")
    assert not at.exception and len(at.get("image")) == 1
    assert not at.get("vega_lite_chart")  # no Bode plot for a DC circuit

    few = len(at.code)
    at.checkbox[1].check().run()
    assert len(at.code) > few

    at.selectbox[0].select("AC: Band-Pass Filter (Bode Plot)").run()
    assert not at.exception and not at.error
    assert len(at.get("vega_lite_chart")) == 2
    assert any("4.3 kHz, 5.891 kHz" in item.value for item in at.markdown)

    # Markdown must not turn the * signs of a formula into italics
    assert any(r"2\*pi\*f" in item.value for item in at.caption)

    at.text_input[0].set_value("abc").run()
    assert not at.exception and "abc" in at.error[0].value
    at.text_input[0].set_value("100k").run()
    assert not at.exception and "below the second one" in at.error[0].value
