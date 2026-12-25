"""Simple Streamlit web page for circuit-solver.

Run with:
    streamlit run app.py
"""

import streamlit as st

from circuit_solver.errors import CircuitError
from circuit_solver.mesh import parse_loops_text, solve_mesh
from circuit_solver.models import SolutionResult
from circuit_solver.nodal import solve_nodal
from circuit_solver.parser import parse_netlist
from circuit_solver.printer import (
    compare_solutions,
    format_augmented_matrix,
    format_comparison_report,
    format_solution_report,
)
from circuit_solver.units import format_with_unit

EXAMPLE_CIRCUITS: dict[str, dict[str, str]] = {
    "Mixed V & I Source (Exam Starter)": {
        "netlist": "* Node 0 is ground\nV1 1 0 10\nR1 1 2 2k\nR2 2 0 3k\nI1 0 2 1m",
        "loops": "V1 R1 R2\nR2 I1",
    },
    "Voltage Divider": {
        "netlist": "* Classic 12 V voltage divider\nV1 1 0 12\nR1 1 2 2k\nR2 2 0 4k",
        "loops": "V1 R1 R2",
    },
    "Balanced Wheatstone Bridge": {
        "netlist": (
            "* Balanced Wheatstone bridge (R1/R2 == R3/R4 => I(R5) = 0 A)\n"
            "V1 1 0 12\nR1 1 2 1k\nR2 2 0 2k\nR3 1 3 3k\nR4 3 0 6k\nR5 2 3 5k"
        ),
        "loops": "V1 R1 R2\nR1 R3 R5\nR5 R4 R2",
    },
    "Two-Source T-Network": {
        "netlist": "* Two voltage sources sharing a center branch\nV1 1 0 28\nR1 1 2 4\nR2 2 0 2\nR3 3 2 1\nV2 3 0 7",
        "loops": "V1 R1 R2\nR2 R3 V2",
    },
    "Supernode Circuit": {
        "netlist": "* Floating voltage source V1 between non-ground nodes 1 and 2\nI1 0 1 2\nR1 1 0 2\nR2 2 0 4\nR3 1 2 10\nV1 1 2 2",
        "loops": "I1 R1\nR1 V1 R2\nV1 R3",
    },
    "Supermesh Circuit": {
        "netlist": "* Shared 4 A current source I1 between two meshes\nV1 1 0 20\nR1 1 2 6\nI1 0 2 4\nR2 2 3 10\nR3 3 0 2",
        "loops": "V1 R1 I1\nI1 R2 R3",
    },
}


def _render_single_result(result: SolutionResult, show_steps: bool) -> None:
    """Display one SolutionResult cleanly in Streamlit."""
    st.subheader(result.method)

    # Final Answers first or after steps? Let's show steps in order like an exam!
    if show_steps:
        with st.expander("Step 1 & 2: Sign Rules & KCL / KVL Equations", expanded=True):
            for note in result.notes:
                st.caption(f"• {note}")
            for idx, eq in enumerate(result.equations, start=1):
                st.code(f"({idx}) {eq}", language="text")

        with st.expander("Step 3 & 4: Matrix [A | b] & Gaussian Elimination", expanded=True):
            st.markdown(f"**Unknowns:** `{', '.join(result.unknown_names)}`")
            st.text("Initial Augmented Matrix [A | b]:")
            st.code(
                format_augmented_matrix(
                    result.gaussian_result.initial_augmented,
                    result.unknown_names,
                ),
                language="text",
            )
            if not result.gaussian_result.steps:
                st.text("Matrix is already upper-triangular.")
            else:
                for idx, step in enumerate(result.gaussian_result.steps, start=1):
                    st.text(f"Step {idx}: {step.description}")
                    st.code(
                        format_augmented_matrix(
                            step.augmented_matrix,
                            result.unknown_names,
                        ),
                        language="text",
                    )
            st.text("Back-Substitution:")
            st.code("\n".join(result.gaussian_result.back_substitution_steps), language="text")

    if result.mesh_currents is not None:
        st.markdown("**Mesh Currents**")
        mesh_rows = [
            {"Mesh Unknown": k, "Current": format_with_unit(v, "A")}
            for k, v in result.mesh_currents.items()
        ]
        st.table(mesh_rows)

    col_v, col_p = st.columns([1, 2])
    with col_v:
        st.markdown("**Node Voltages**")
        v_rows = [
            {"Node": f"Node {node}", "Voltage": format_with_unit(v, "V")}
            for node, v in result.node_voltages.items()
        ]
        st.table(v_rows)

    with col_p:
        st.markdown("**Branch Currents & Component Power**")
        c_rows = []
        for c in result.component_results.values():
            role = (
                "Absorbed"
                if c.power > 1e-12
                else ("Supplied" if c.power < -1e-12 else "Idle (0 W)")
            )
            c_rows.append(
                {
                    "Component": c.name,
                    "Nodes (n1 -> n2)": f"{c.node1} -> {c.node2}",
                    "V_drop": format_with_unit(c.voltage_drop, "V"),
                    "I (n1 -> n2)": format_with_unit(c.current, "A"),
                    "Power": format_with_unit(c.power, "W"),
                    "Role": role,
                }
            )
        st.table(c_rows)

    if result.power_balanced:
        st.success(
            f"Power Balance Check PASSED: Absorbed = {format_with_unit(result.total_power_absorbed, 'W')}, "
            f"Supplied = {format_with_unit(result.total_power_supplied, 'W')}, "
            f"Net Sum = {format_with_unit(result.net_power_sum, 'W')}"
        )
    else:
        st.warning(f"Power Imbalance: Net Sum = {format_with_unit(result.net_power_sum, 'W')}")


def main() -> None:
    st.set_page_config(page_title="Circuit Solver (KCL / KVL)", layout="wide")
    st.title("⚡ Exam-Style DC Circuit Solver")
    st.write(
        "Reads a SPICE-style DC netlist and solves it step-by-step using "
        "**Modified Nodal Analysis (MNA)** and **Mesh Analysis**."
    )

    st.info(
        "**Netlist & Sign Rules:** Node `0` is ground (`0 V`). "
        "Format: `<Name> <Node1> <Node2> <Value>` with suffixes `p, n, u, m, k, meg, g`.  \n"
        "• **Voltage source (`V`)**: `Node1` is `+`, `Node2` is `-` (`V(Node1) - V(Node2) = Value`).  \n"
        "• **Current source (`I`)**: Current flows from `Node1` to `Node2` inside the source.  \n"
        "• **Mesh Analysis note**: Only valid for **planar** circuits (no crossing wires)."
    )

    example_names = list(EXAMPLE_CIRCUITS.keys())
    if "selected_example" not in st.session_state:
        st.session_state["selected_example"] = example_names[0]
        st.session_state["netlist_box"] = EXAMPLE_CIRCUITS[example_names[0]]["netlist"]
        st.session_state["loops_box"] = EXAMPLE_CIRCUITS[example_names[0]]["loops"]

    def _on_example_change() -> None:
        chosen = st.session_state["selected_example"]
        st.session_state["netlist_box"] = EXAMPLE_CIRCUITS[chosen]["netlist"]
        st.session_state["loops_box"] = EXAMPLE_CIRCUITS[chosen]["loops"]

    ctrl1, ctrl2, ctrl3 = st.columns([2, 2, 1])
    with ctrl1:
        st.selectbox(
            "Load Example Circuit",
            options=example_names,
            key="selected_example",
            on_change=_on_example_change,
        )
    with ctrl2:
        method = st.selectbox(
            "Analysis Method",
            options=[
                "Nodal Analysis (MNA)",
                "Mesh Analysis",
                "Compare Both (Nodal & Mesh)",
            ],
        )
    with ctrl3:
        show_steps = st.checkbox("Show Exam Steps", value=True)

    needs_mesh = method in ("Mesh Analysis", "Compare Both (Nodal & Mesh)")
    if needs_mesh:
        in_col1, in_col2 = st.columns([2, 1])
        with in_col1:
            netlist_text = st.text_area(
                "SPICE-Style Netlist", key="netlist_box", height=180
            )
        with in_col2:
            loops_text = st.text_area(
                "Mesh Loops (one ordered component loop per line)",
                key="loops_box",
                height=180,
            )
    else:
        netlist_text = st.text_area(
            "SPICE-Style Netlist", key="netlist_box", height=180
        )
        # Streamlit forgets a widget's value while the widget is hidden, so store it
        # again on every run to keep the user's own loops for when they switch back.
        loops_text = st.session_state.get("loops_box", "")
        st.session_state["loops_box"] = loops_text

    try:
        circuit = parse_netlist(netlist_text)
        parsed_loops = parse_loops_text(loops_text) if loops_text.strip() else None

        if method == "Nodal Analysis (MNA)":
            nodal_res = solve_nodal(circuit)
            _render_single_result(nodal_res, show_steps=show_steps)
            report_text = format_solution_report(nodal_res, show_steps=show_steps)
        elif method == "Mesh Analysis":
            mesh_res = solve_mesh(circuit, loops=parsed_loops)
            _render_single_result(mesh_res, show_steps=show_steps)
            report_text = format_solution_report(mesh_res, show_steps=show_steps)
        else:
            nodal_res = solve_nodal(circuit)
            mesh_res = solve_mesh(circuit, loops=parsed_loops)
            _render_single_result(nodal_res, show_steps=show_steps)
            st.divider()
            _render_single_result(mesh_res, show_steps=show_steps)
            report_text = format_comparison_report(
                nodal_res, mesh_res, show_steps=show_steps
            )
            agrees, max_v_diff, max_i_diff = compare_solutions(nodal_res, mesh_res)
            if agrees:
                st.success("Nodal Analysis and Mesh Analysis agree on all voltages and currents!")
            else:
                st.error(
                    "Nodal Analysis and Mesh Analysis do not agree: largest difference is "
                    f"{format_with_unit(max_v_diff, 'V')} and {format_with_unit(max_i_diff, 'A')}. "
                    "This can happen when resistor values are extremely far apart."
                )

        st.download_button(
            label="Download Full Report (.txt)",
            data=report_text,
            file_name="circuit_solution_report.txt",
            mime="text/plain",
        )

    except CircuitError as err:
        st.error(f"Circuit Error: {err}")


if __name__ == "__main__":
    main()
