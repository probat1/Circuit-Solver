"""Simple Streamlit web page for circuit-solver.

Run with:
    streamlit run app.py
"""

import re

import altair as alt
import streamlit as st

from circuit_solver.errors import CircuitError
from circuit_solver.mesh import parse_loops_text, solve_mesh
from circuit_solver.models import Circuit, SolutionResult, Sweep
from circuit_solver.nodal import solve_nodal
from circuit_solver.parser import parse_netlist
from circuit_solver.printer import (
    compare_solutions,
    component_table,
    elimination_stages,
    format_augmented_matrix,
    format_comparison_report,
    format_net_power,
    format_solution_report,
)
from circuit_solver.schematic import render_schematic
from circuit_solver.sweep import (
    BodeResult,
    default_sweep,
    describe_bode,
    format_bode_report,
    solve_bode,
)
from circuit_solver.units import format_with_unit, parse_value

EXAMPLE_CIRCUITS: dict[str, str] = {
    "Mixed V & I Source (Exam Starter)": (
        "* Node 0 is ground\nV1 1 0 10\nR1 1 2 2k\nR2 2 0 3k\nI1 0 2 1m"
    ),
    "Voltage Divider": "* Classic 12 V voltage divider\nV1 1 0 12\nR1 1 2 2k\nR2 2 0 4k",
    "Balanced Wheatstone Bridge": (
        "* Balanced Wheatstone bridge (R1/R2 == R3/R4 => I(R5) = 0 A)\n"
        "V1 1 0 12\nR1 1 2 1k\nR2 2 0 2k\nR3 1 3 3k\nR4 3 0 6k\nR5 2 3 5k"
    ),
    "Two-Source T-Network": (
        "* Two voltage sources sharing a center branch\n"
        "V1 1 0 28\nR1 1 2 4\nR2 2 0 2\nR3 3 2 1\nV2 3 0 7"
    ),
    "Supernode Circuit": (
        "* Floating voltage source V1 between non-ground nodes 1 and 2\n"
        "I1 0 1 2\nR1 1 0 2\nR2 2 0 4\nR3 1 2 10\nV1 1 2 2"
    ),
    "Supermesh Circuit": (
        "* Shared 4 A current source I1 between two meshes\n"
        "V1 1 0 20\nR1 1 2 6\nI1 0 2 4\nR2 2 3 10\nR3 3 0 2"
    ),
    "Controlled Source Amplifier": (
        "* E1 outputs -10 times the voltage at node 2\n"
        "V1 1 0 1\nR1 1 2 1k\nR2 2 0 4k\nE1 3 0 2 0 -10\nR3 3 0 2k"
    ),
    "AC: RC Low-Pass Filter": (
        "* At 1 kHz the output (node 2) is 0.707 of the input, 45 degrees behind\n"
        "V1 1 0 AC 10\nR1 1 2 1k\nC1 2 0 159.155n\n.AC 1k"
    ),
    "AC: Series RLC": (
        "* 50 Hz supply, 10 V peak\n"
        "V1 1 0 AC 10\nR1 1 2 100\nL1 2 3 500mH\nC1 3 0 10uF\n.AC 50"
    ),
    "AC: Band-Pass Filter (Bode Plot)": (
        "* Series RLC band-pass filter centered at 5.03 kHz\n"
        "V1 1 0 AC 1\nL1 1 2 10mH\nC1 2 3 100nF\nR1 3 0 100\n.AC DEC 50 500 50k"
    ),
}

BODE_COLOR = "#338ced"  # readable on both the light and the dark theme


def _plain(text: str) -> str:
    """Escape Markdown symbols, so that 2*pi*f is not shown as 2pif in italics."""
    return re.sub(r"([\\`*_\[\]$~:#])", r"\\\1", text)


def _bode_chart(rows: list[dict], field: str, title: str, cutoffs: list[float]) -> alt.LayerChart:
    """Draw one curve against frequency, with a crosshair and dashed lines at the cutoffs."""
    x = alt.X(
        "Frequency (Hz):Q",
        scale=alt.Scale(type="log", nice=False),
        axis=alt.Axis(format="~s", grid=True, tickCount=8),
    )
    y = alt.Y(
        f"{field}:Q",
        title=title,
        scale=alt.Scale(zero=False),
        axis=alt.Axis(minExtent=45),  # the same width in both charts, so they line up
    )
    data = alt.Data(values=rows)
    nearest = alt.selection_point(
        nearest=True, on="pointermove", fields=["Frequency (Hz)"], empty=False
    )
    curve = alt.Chart(data).mark_line(color=BODE_COLOR, strokeWidth=2).encode(x=x, y=y)
    marker = (
        alt.Chart(data)
        .mark_circle(color=BODE_COLOR, size=80)
        .encode(x=x, y=y, opacity=alt.condition(nearest, alt.value(1), alt.value(0)))
    )
    crosshair = (
        alt.Chart(data)
        .mark_rule(color="#8a8a8a")
        .encode(
            x=x,
            opacity=alt.condition(nearest, alt.value(0.7), alt.value(0)),
            tooltip=[
                alt.Tooltip("Frequency (Hz):Q", format=".4s"),
                alt.Tooltip("Gain (dB):Q", format=".2f"),
                alt.Tooltip("Phase (degrees):Q", format=".2f"),
            ],
        )
        .add_params(nearest)
    )
    cutoff_lines = (
        alt.Chart(alt.Data(values=[{"Frequency (Hz)": f} for f in cutoffs]))
        .mark_rule(color="#8a8a8a", strokeDash=[5, 4])
        .encode(x=x)
    )
    return alt.layer(cutoff_lines, curve, crosshair, marker).properties(height=230)


def _render_bode(circuit: Circuit) -> BodeResult | None:
    """Show the controls and plots of the frequency response, and return its data."""
    st.subheader("Frequency Response (Bode Plot)")
    sweep = default_sweep(circuit)
    nodes = circuit.non_ground_nodes
    col_node, col_start, col_stop = st.columns(3)
    with col_node:
        output = st.selectbox("Output node", options=nodes, index=len(nodes) - 1)
    with col_start:
        start_text = st.text_input("From frequency", value=f"{sweep.start:g}")
    with col_stop:
        stop_text = st.text_input("To frequency", value=f"{sweep.stop:g}")

    try:
        start, stop = parse_value(start_text, "Hz"), parse_value(stop_text, "Hz")
    except ValueError as err:
        st.error(str(err))
        return None
    if not 0 < start < stop:
        st.error("The first frequency must be above zero and below the second one.")
        return None

    try:
        bode = solve_bode(circuit, output, Sweep(sweep.spacing, sweep.points, start, stop))
    except CircuitError as err:
        st.error(f"Circuit Error: {err}")
        return None

    rows = [
        {"Frequency (Hz)": p.frequency, "Gain (dB)": p.gain_db, "Phase (degrees)": p.phase}
        for p in bode.points
    ]
    st.markdown("  \n".join(f"• {_plain(text)}" for text in describe_bode(bode)))
    st.markdown(f"**Gain of {_plain(bode.label)}**")
    st.altair_chart(_bode_chart(rows, "Gain (dB)", "Gain (dB)", bode.cutoffs))
    st.markdown(f"**Phase of {_plain(bode.label)}**")
    st.altair_chart(_bode_chart(rows, "Phase (degrees)", "Phase (degrees)", bode.cutoffs))
    if bode.cutoffs:
        st.caption("The dashed lines mark the cutoff frequencies.")
    with st.expander("Show the numbers"):
        st.dataframe(rows)
    return bode


def _render_single_result(
    result: SolutionResult, show_steps: bool, full_matrices: bool
) -> None:
    """Display one SolutionResult cleanly in Streamlit."""
    st.subheader(result.method)

    # Final Answers first or after steps? Let's show steps in order like an exam!
    if show_steps:
        with st.expander("Step 1 & 2: Sign Rules & KCL / KVL Equations", expanded=True):
            for note in result.notes:
                st.caption(f"• {_plain(note)}")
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
            for title, operations, matrix in elimination_stages(
                result.gaussian_result, full_matrices
            ):
                st.text(f"{title}: " + "\n".join(operations))
                if matrix is not None:
                    st.code(
                        format_augmented_matrix(matrix, result.unknown_names),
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
        headers, rows = component_table(result)
        st.table([dict(zip(headers, row)) for row in rows])

    if result.power_balanced:
        st.success(
            f"Power Balance Check PASSED: Absorbed = {format_with_unit(result.total_power_absorbed, 'W')}, "
            f"Supplied = {format_with_unit(result.total_power_supplied, 'W')}, "
            f"Net Sum = {format_net_power(result)}"
        )
    else:
        st.warning(f"Power Imbalance: Net Sum = {format_net_power(result)}")


def main() -> None:
    st.set_page_config(page_title="Circuit Solver (KCL / KVL)", layout="wide")
    st.title("⚡ Exam-Style Circuit Solver")
    st.write(
        "Reads a SPICE-style netlist (DC or AC) and solves it step-by-step using "
        "**Modified Nodal Analysis (MNA)** and **Mesh Analysis**."
    )

    st.info(
        "**Netlist & Sign Rules:** Node `0` is ground (`0 V`). "
        "Format: `<Name> <Node1> <Node2> <Value>` with suffixes `p, n, u, m, k, meg, g`, "
        "for example `R1 1 2 2k` or `V1 1 0 DC 10V`.  \n"
        "• **Voltage source (`V`)**: `Node1` is `+`, `Node2` is `-` (`V(Node1) - V(Node2) = Value`).  \n"
        "• **Current source (`I`)**: Current flows from `Node1` to `Node2` inside the source.  \n"
        "• **Controlled sources**: `E`/`G` + two nodes, two controlling nodes, gain. "
        "`F`/`H` + two nodes, controlling V source, gain.  \n"
        "• **AC**: add a line `.AC 50` for the frequency (or `.AC DEC 20 10 100k` for a sweep), and give sources a peak value and "
        "phase, such as `V1 1 0 AC 10 30`. Capacitors `C` and inductors `L` are supported.  \n"
        "• **Mesh Analysis note**: Only valid for **planar** circuits (no crossing wires). "
        "The meshes are found for you."
    )

    example_names = list(EXAMPLE_CIRCUITS.keys())
    if "selected_example" not in st.session_state:
        st.session_state["selected_example"] = example_names[0]
        st.session_state["netlist_box"] = EXAMPLE_CIRCUITS[example_names[0]]
        st.session_state["loops_box"] = ""

    def _on_example_change() -> None:
        chosen = st.session_state["selected_example"]
        st.session_state["netlist_box"] = EXAMPLE_CIRCUITS[chosen]
        st.session_state["loops_box"] = ""  # loops typed for the last circuit do not fit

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
        full_matrices = st.checkbox(
            "Show Every Matrix",
            value=False,
            disabled=not show_steps,
            help="Print the whole matrix after every single row operation.",
        )

    needs_mesh = method in ("Mesh Analysis", "Compare Both (Nodal & Mesh)")
    input_col, diagram_col = st.columns([2, 3])
    with input_col:
        netlist_text = st.text_area("SPICE-Style Netlist", key="netlist_box", height=220)
        if needs_mesh:
            loops_text = st.text_area(
                "Mesh Loops (optional, one per line)",
                key="loops_box",
                placeholder="Leave empty to find the meshes automatically,\n"
                "or list your own, for example:\nV1 R1 R2\nR2 I1",
                height=120,
            )
        else:
            # Streamlit forgets a widget's value while the widget is hidden, so store it
            # again on every run to keep the user's own loops for when they switch back.
            loops_text = st.session_state.get("loops_box", "")
            st.session_state["loops_box"] = loops_text

    try:
        circuit = parse_netlist(netlist_text)
        parsed_loops = parse_loops_text(loops_text) if loops_text.strip() else None

        with diagram_col:
            st.markdown("**Circuit Diagram**")
            diagram_area = st.empty()
            # Shown before solving, so the drawing is there even if the circuit has no solution
            diagram_area.image(render_schematic(circuit))

        if method == "Mesh Analysis":
            result = solve_mesh(circuit, loops=parsed_loops)
        else:
            result = solve_nodal(circuit)
        diagram = render_schematic(circuit, result)
        diagram_area.image(diagram)
        _render_single_result(result, show_steps, full_matrices)
        report_text = format_solution_report(result, show_steps, full_matrices)

        if method == "Compare Both (Nodal & Mesh)":
            nodal_res, mesh_res = result, solve_mesh(circuit, loops=parsed_loops)
            st.divider()
            _render_single_result(mesh_res, show_steps, full_matrices)
            report_text = format_comparison_report(
                nodal_res, mesh_res, show_steps, full_matrices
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

        if circuit.frequency is not None:
            st.divider()
            bode = _render_bode(circuit)
            if bode is not None:
                report_text += "\n" + format_bode_report(bode)

        st.download_button(
            label="Download Full Report (.txt)",
            data=report_text,
            file_name="circuit_solution_report.txt",
            mime="text/plain",
        )
        st.download_button(
            label="Download Diagram (.svg)",
            data=diagram,
            file_name="circuit_diagram.svg",
            mime="image/svg+xml",
        )

    except CircuitError as err:
        st.error(f"Circuit Error: {err}")


if __name__ == "__main__":
    main()
