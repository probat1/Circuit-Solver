"""Exam-style step-by-step printer for Nodal (MNA) and Mesh solutions."""

from itertools import groupby

from circuit_solver.models import GaussianResult, SolutionResult
from circuit_solver.units import format_number, format_with_unit


def format_augmented_matrix(
    augmented: list[list[float | complex]],
    unknown_names: list[str],
) -> str:
    """Render an augmented matrix [A | b] as an aligned ASCII table."""
    num_cols = len(unknown_names)
    headers = list(unknown_names) + ["RHS (b)"]

    str_rows: list[list[str]] = []
    for row in augmented:
        str_rows.append([format_number(val) for val in row])

    widths: list[int] = []
    for c in range(num_cols + 1):
        max_cell = max((len(r[c]) for r in str_rows), default=1)
        widths.append(max(len(headers[c]), max_cell, 6))

    header_lhs = "  ".join(headers[c].rjust(widths[c]) for c in range(num_cols))
    header_rhs = headers[num_cols].rjust(widths[num_cols])
    lines = [f"    {header_lhs}  |  {header_rhs}"]

    for r_cells in str_rows:
        lhs = "  ".join(r_cells[c].rjust(widths[c]) for c in range(num_cols))
        rhs = r_cells[num_cols].rjust(widths[num_cols])
        lines.append(f"  [ {lhs}  |  {rhs} ]")

    return "\n".join(lines)


# Above this many unknowns, the short report shows only the final matrix
MAX_UNKNOWNS_WITH_MATRICES = 5


def elimination_stages(
    gauss: GaussianResult, full_matrices: bool = False
) -> list[tuple[str, list[str], list[list[float | complex]] | None]]:
    """Group the row operations for printing, as (title, operations, matrix after them).

    With `full_matrices` every row operation is followed by its own matrix. Otherwise the
    operations of each pivot column are grouped, as on an exam paper, and large systems
    show only the final upper-triangular matrix (the matrix is None for the other stages).
    """
    if full_matrices:
        return [
            (f"Step {idx}", [step.description], step.augmented_matrix)
            for idx, step in enumerate(gauss.steps, start=1)
        ]
    stages = []
    for column, group in groupby(gauss.steps, key=lambda step: step.column):
        steps = list(group)
        # The title already names the column, so drop it from the text of each operation
        operations = [step.description.split(": ", 1)[1] for step in steps]
        stages.append((f"Column {column + 1}", operations, steps[-1].augmented_matrix))
    if len(gauss.solution) > MAX_UNKNOWNS_WITH_MATRICES:
        last = len(stages) - 1
        stages = [
            (title, operations, matrix if idx == last else None)
            for idx, (title, operations, matrix) in enumerate(stages)
        ]
    return stages


def _unit_for_unknown(name: str) -> str:
    """Return 'V' for node voltage unknowns and 'A' for current unknowns."""
    return "V" if name.startswith("V(") else "A"


def component_table(result: SolutionResult) -> tuple[list[str], list[list[str]]]:
    """Return (headers, rows) of the results table used by both the CLI and the web page."""
    ac = result.frequency is not None
    headers = ["Component", "Nodes (n1->n2)", "V_drop", "I (n1->n2)"]
    headers += ["P (real)", "Q (reactive)", "Role"] if ac else ["Power", "Role"]
    rows: list[list[str]] = []
    for comp in result.component_results.values():
        powers = [format_with_unit(comp.power.real, "W")]
        if ac:
            powers.append(format_with_unit(comp.power.imag, "var"))
        rows.append(
            [
                comp.name,
                f"{comp.node1} -> {comp.node2}",
                format_with_unit(comp.voltage_drop, "V"),
                format_with_unit(comp.current, "A"),
                *powers,
                comp.role,
            ]
        )
    return headers, rows


def format_net_power(result: SolutionResult) -> str:
    """Format the net power sum: watts, plus reactive power in AC analysis."""
    text = format_with_unit(result.net_power_sum.real, "W")
    if result.frequency is not None:
        text += f", {format_with_unit(result.net_power_sum.imag, 'var')}"
    return text


def format_solution_report(
    result: SolutionResult, show_steps: bool = True, full_matrices: bool = False
) -> str:
    """Format a complete exam-style report for a solved circuit.

    `full_matrices` prints the matrix after every row operation (see elimination_stages).
    """
    lines: list[str] = []
    banner = "=" * 72
    lines.append(banner)
    lines.append(f"  CIRCUIT SOLUTION — {result.method}")
    lines.append(banner)

    if show_steps:
        # 1. Notes & Sign Rules
        lines.append("\n1. Setup & Sign Conventions")
        lines.append("-" * 27)
        for note in result.notes:
            lines.append(f"  * {note}")

        # 2. KCL / KVL Equations
        lines.append("\n2. Circuit Equations")
        lines.append("-" * 20)
        for idx, eq in enumerate(result.equations, start=1):
            lines.append(f"  ({idx}) {eq}")

        # 3. Initial Matrix Form Ax = b
        lines.append("\n3. Matrix Form [A | b]  (where A * x = b)")
        lines.append("-" * 41)
        unknowns_list = ", ".join(result.unknown_names)
        lines.append(f"  Unknown vector x = [{unknowns_list}]^T\n")
        lines.append(
            format_augmented_matrix(
                result.gaussian_result.initial_augmented,
                result.unknown_names,
            )
        )

        # 4. Gaussian Elimination Steps
        lines.append("\n4. Gaussian Elimination (with Partial Pivoting)")
        lines.append("-" * 47)
        if not result.gaussian_result.steps:
            lines.append("  Matrix is already upper-triangular (no row operations needed).")
        else:
            for title, operations, matrix in elimination_stages(
                result.gaussian_result, full_matrices
            ):
                if len(operations) == 1:
                    lines.append(f"  {title}: {operations[0]}")
                else:
                    lines.append(f"  {title}:")
                    lines.extend(f"    {operation}" for operation in operations)
                if matrix is not None:
                    lines.append(format_augmented_matrix(matrix, result.unknown_names))
                lines.append("")

        lines.append("  Back-Substitution:")
        for b_step in result.gaussian_result.back_substitution_steps:
            lines.append(f"    {b_step}")

        lines.append("\n  Solved Unknowns:")
        for name in result.unknown_names:
            val = result.unknown_values[name]
            unit = _unit_for_unknown(name)
            lines.append(f"    {name:<10} = {format_with_unit(val, unit)}")

    # 5. Final Answers: Mesh Currents (if Mesh Analysis), Node Voltages, Branch Currents & Power
    section_prefix = "\n5. " if show_steps else "\n"
    lines.append(f"{section_prefix}Final Results")
    lines.append("-" * 16)

    if result.mesh_currents is not None:
        lines.append("\n  Mesh Currents:")
        for idx, (m_name, m_val) in enumerate(result.mesh_currents.items()):
            path_info = ""
            if result.mesh_loop_descriptions and idx < len(result.mesh_loop_descriptions):
                path_info = f"  ({result.mesh_loop_descriptions[idx]})"
            lines.append(
                f"    {m_name:<8} = {format_with_unit(m_val, 'A'):<14}{path_info}"
            )

    lines.append("\n  Node Voltages (with respect to Ground Node 0 = 0 V):")
    for node, voltage in result.node_voltages.items():
        lines.append(f"    V({node}) = {format_with_unit(voltage, 'V')}")

    if result.frequency is not None:
        lines.append(
            f"\n  Peak phasors at f = {format_with_unit(result.frequency, 'Hz')}; "
            f"S = P + jQ = 1/2 * V * conjugate(I)"
        )
    lines.append("\n  Branch Currents & Component Power (Passive Sign Convention):")
    headers, rows = component_table(result)
    widths = [max(len(row[c]) for row in [headers, *rows]) + 2 for c in range(len(headers))]
    for row in [headers, *rows]:
        lines.append(
            "    " + "".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip()
        )
        if row is headers:
            lines.append("    " + "-" * (sum(widths) - 2))

    lines.append("\n  Power Conservation Check (sum of all component powers = 0):")
    lines.append(
        f"    Total Power Absorbed : {format_with_unit(result.total_power_absorbed, 'W')}"
    )
    lines.append(
        f"    Total Power Supplied : {format_with_unit(result.total_power_supplied, 'W')}"
    )
    status = (
        "PASS (Power balances to zero)"
        if result.power_balanced
        else "FAIL (Power imbalance detected!)"
    )
    lines.append(
        f"    Net Power Sum        : {format_net_power(result)}  [{status}]"
    )
    lines.append("")
    return "\n".join(lines)


def compare_solutions(
    nodal_result: SolutionResult,
    mesh_result: SolutionResult,
    relative_tolerance: float = 1e-7,
) -> tuple[bool, float, float]:
    """Compare two solutions of the same circuit.

    Returns (agrees, largest node voltage difference, largest branch current difference).
    The tolerance is relative to the largest voltage / current in the circuit, so
    microamp and kilovolt circuits are judged equally strictly.
    """

    def largest_difference(first: list[float], second: list[float]) -> tuple[bool, float]:
        diff = max(abs(a - b) for a, b in zip(first, second))
        scale = max(abs(val) for val in first + second)
        return diff <= max(1e-12, relative_tolerance * scale), diff

    nodes = nodal_result.node_voltages
    names = nodal_result.component_results
    volts_agree, max_v_diff = largest_difference(
        [nodal_result.node_voltages[n] for n in nodes],
        [mesh_result.node_voltages[n] for n in nodes],
    )
    amps_agree, max_i_diff = largest_difference(
        [nodal_result.component_results[c].current for c in names],
        [mesh_result.component_results[c].current for c in names],
    )
    return volts_agree and amps_agree, max_v_diff, max_i_diff


def format_comparison_report(
    nodal_result: SolutionResult,
    mesh_result: SolutionResult,
    show_steps: bool = True,
    full_matrices: bool = False,
) -> str:
    """Format both Nodal and Mesh reports plus an agreement verification summary."""
    parts = [
        format_solution_report(nodal_result, show_steps, full_matrices),
        format_solution_report(mesh_result, show_steps, full_matrices),
    ]

    agrees, max_v_diff, max_i_diff = compare_solutions(nodal_result, mesh_result)
    verdict = "PASS — Nodal and Mesh solutions agree!" if agrees else "MISMATCH"

    summary = [
        "=" * 72,
        "  NODAL vs MESH AGREEMENT CHECK",
        "=" * 72,
        f"  Max Node Voltage Difference   : {max_v_diff:.3e} V",
        f"  Max Branch Current Difference : {max_i_diff:.3e} A",
        f"  Verdict                       : {verdict}",
        "",
    ]
    parts.append("\n".join(summary))
    return "\n".join(parts)
