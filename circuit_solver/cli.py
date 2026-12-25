"""Command-line interface for circuit-solver.

Usage examples:
    python -m circuit_solver examples/voltage_divider.cir --steps
    python -m circuit_solver examples/supermesh.cir --method mesh --steps
    python -m circuit_solver examples/rc_lowpass_ac.cir --steps
    python -m circuit_solver examples/rc_lowpass_ac.cir --bode 2
    python -m circuit_solver examples/supermesh.cir --diagram supermesh.svg
    python -m circuit_solver examples/wheatstone_bridge.cir --method both --save report.txt
"""

import argparse
import codecs
from pathlib import Path
import sys

from circuit_solver.errors import CircuitError
from circuit_solver.mesh import parse_loops_text, solve_mesh
from circuit_solver.nodal import solve_nodal
from circuit_solver.parser import parse_netlist
from circuit_solver.printer import format_comparison_report, format_solution_report
from circuit_solver.schematic import render_schematic
from circuit_solver.sweep import format_bode_report, solve_bode


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the circuit-solver CLI."""
    parser = argparse.ArgumentParser(
        prog="circuit-solver",
        description=(
            "Solve DC and AC circuits step-by-step like an ECE exam paper "
            "using Modified Nodal Analysis (MNA) or Mesh Analysis."
        ),
    )
    parser.add_argument(
        "netlist",
        help="Path to the SPICE-style netlist file (use '-' to read from standard input).",
    )
    parser.add_argument(
        "-m",
        "--method",
        choices=["nodal", "mesh", "both"],
        default="nodal",
        help="Analysis method to use: 'nodal' (default), 'mesh', or 'both'.",
    )
    parser.add_argument(
        "-l",
        "--loops",
        default=None,
        help=(
            "Ordered mesh loops separated by ';', e.g. \"V1 R1 R2; R2 R3 I1\". "
            "If omitted, .MESH lines in the netlist are used, or else the meshes "
            "are found automatically."
        ),
    )
    parser.add_argument(
        "-s",
        "--steps",
        action="store_true",
        help="Show step-by-step KCL/KVL equations, matrix, and Gaussian elimination.",
    )
    parser.add_argument(
        "-f",
        "--full-matrices",
        action="store_true",
        help="Like --steps, but print the whole matrix after every single row operation.",
    )
    parser.add_argument(
        "-b",
        "--bode",
        default=None,
        metavar="NODE",
        help=(
            "For AC circuits: add a table of the gain and phase of this node over a range of "
            "frequencies. The range comes from a line such as '.AC DEC 20 10 100k', or else "
            "covers two decades on each side of the .AC frequency."
        ),
    )
    parser.add_argument(
        "-d",
        "--diagram",
        default=None,
        metavar="SVG_PATH",
        help="Save a drawing of the circuit, with its node voltages, as an SVG file.",
    )
    parser.add_argument(
        "-o",
        "--save",
        default=None,
        metavar="REPORT_PATH",
        help="Save the formatted report to a text file.",
    )
    return parser


def _decode_netlist(raw: bytes) -> str:
    """Decode netlist bytes saved by common editors and shells, including on Windows."""
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return raw.decode("utf-16", errors="replace")
    try:
        return raw.decode("utf-8-sig")  # plain UTF-8, with or without a byte order mark
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")  # older Windows "ANSI" files


def _save_text(path_text: str, content: str, what: str) -> None:
    """Write a UTF-8 text file, creating its folder if needed, and say where it is."""
    out_path = Path(path_text)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content, encoding="utf-8")
    print(f"Saved {what} to: {out_path}")


def run_cli(argv: list[str] | None = None) -> int:
    """Execute the CLI and return exit code (0 on success, 1 on plain-English error)."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        if args.netlist == "-":
            netlist_text = _decode_netlist(sys.stdin.buffer.read())
        else:
            netlist_path = Path(args.netlist)
            if not netlist_path.is_file():
                raise FileNotFoundError(
                    f"Netlist file '{args.netlist}' was not found."
                )
            netlist_text = _decode_netlist(netlist_path.read_bytes())

        circuit = parse_netlist(netlist_text)
        explicit_loops = parse_loops_text(args.loops) if args.loops else None

        show_steps = args.steps or args.full_matrices
        if args.method == "nodal":
            result = solve_nodal(circuit)
            report = format_solution_report(result, show_steps, args.full_matrices)
        elif args.method == "mesh":
            result = solve_mesh(circuit, loops=explicit_loops)
            report = format_solution_report(result, show_steps, args.full_matrices)
        else:
            result = solve_nodal(circuit)
            mesh_res = solve_mesh(circuit, loops=explicit_loops)
            report = format_comparison_report(
                result, mesh_res, show_steps, args.full_matrices
            )
        if args.bode:
            report += "\n" + format_bode_report(solve_bode(circuit, args.bode))

        print(report, end="")

        if args.save:
            _save_text(args.save, report, "report")
        if args.diagram:
            _save_text(args.diagram, render_schematic(circuit, result), "diagram")

        return 0

    except (CircuitError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def main() -> None:
    """Console script entry point."""
    raise SystemExit(run_cli())


if __name__ == "__main__":
    main()
