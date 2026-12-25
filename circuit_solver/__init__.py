"""circuit-solver: Exam-style DC and AC circuit solver using Nodal (MNA) and Mesh analysis."""

from circuit_solver.errors import (
    CircuitError,
    ParseError,
    SingularMatrixError,
    ValidationError,
)
from circuit_solver.linear_algebra import gaussian_elimination
from circuit_solver.loop_finder import find_meshes
from circuit_solver.mesh import parse_loops_text, solve_mesh
from circuit_solver.models import (
    Circuit,
    Component,
    ComponentResult,
    EliminationStep,
    GaussianResult,
    SolutionResult,
    Sweep,
)
from circuit_solver.nodal import solve_nodal
from circuit_solver.parser import parse_netlist, validate_circuit
from circuit_solver.printer import (
    format_augmented_matrix,
    format_comparison_report,
    format_solution_report,
)
from circuit_solver.schematic import render_schematic
from circuit_solver.sweep import BodePoint, BodeResult, format_bode_report, solve_bode
from circuit_solver.units import format_with_unit, parse_value

__all__ = [
    "BodePoint",
    "BodeResult",
    "Circuit",
    "CircuitError",
    "Component",
    "ComponentResult",
    "EliminationStep",
    "GaussianResult",
    "ParseError",
    "SingularMatrixError",
    "SolutionResult",
    "Sweep",
    "ValidationError",
    "find_meshes",
    "format_augmented_matrix",
    "format_bode_report",
    "format_comparison_report",
    "format_solution_report",
    "format_with_unit",
    "gaussian_elimination",
    "parse_loops_text",
    "parse_netlist",
    "parse_value",
    "render_schematic",
    "solve_bode",
    "solve_mesh",
    "solve_nodal",
    "validate_circuit",
]
