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
    "Voltage divider": "* Two resistors share 12 V\nV1 1 0 12\nR1 1 2 2k\nR2 2 0 4k",
    "Voltage and current source": (
        "* A battery and a current source feed the same resistor\n"
        "V1 1 0 10\nR1 1 2 2k\nR2 2 0 3k\nI1 0 2 1m"
    ),
    "Two voltage sources": (
        "* Two voltage sources share the middle resistor R2\n"
        "V1 1 0 28\nR1 1 2 4\nR2 2 0 2\nR3 3 2 1\nV2 3 0 7"
    ),
    "Wheatstone bridge": (
        "* Balanced (R1/R2 = R3/R4), so no current flows in R5\n"
        "V1 1 0 12\nR1 1 2 1k\nR2 2 0 2k\nR3 1 3 3k\nR4 3 0 6k\nR5 2 3 5k"
    ),
    "Supernode": (
        "* V1 sits between two nodes that are not ground\n"
        "I1 0 1 2\nR1 1 0 2\nR2 2 0 4\nR3 1 2 10\nV1 1 2 2"
    ),
    "Supermesh": (
        "* Two meshes share the 4 A current source I1\n"
        "V1 1 0 20\nR1 1 2 6\nI1 0 2 4\nR2 2 3 10\nR3 3 0 2"
    ),
    "Amplifier (controlled source)": (
        "* E1 outputs -10 times the voltage at node 2\n"
        "V1 1 0 1\nR1 1 2 1k\nR2 2 0 4k\nE1 3 0 2 0 -10\nR3 3 0 2k"
    ),
    "AC: low-pass filter": (
        "* At 1 kHz node 2 is 0.707 of the input, 45 degrees behind\n"
        "V1 1 0 AC 10\nR1 1 2 1k\nC1 2 0 159.155n\n.AC 1k"
    ),
    "AC: series RLC": (
        "* 50 Hz supply, 10 V peak\n"
        "V1 1 0 AC 10\nR1 1 2 100\nL1 2 3 500mH\nC1 3 0 10uF\n.AC 50"
    ),
    "AC: band-pass filter": (
        "* Lets signals near 5.03 kHz through\n"
        "V1 1 0 AC 1\nL1 1 2 10mH\nC1 2 3 100nF\nR1 3 0 100\n.AC DEC 50 500 50k"
    ),
}
FIRST_EXAMPLE = "Voltage divider"

# What the "Add a part" form offers: label -> (first letter of the name, unit, sample value)
PART_KINDS: dict[str, tuple[str, str, str]] = {
    "Resistor": ("R", "Ohm", "1k"),
    "Voltage source": ("V", "V", "10"),
    "Current source": ("I", "A", "1m"),
    "Capacitor": ("C", "F", "10u"),
    "Inductor": ("L", "H", "10m"),
}

HELP_TEXT = """
Write one part per line: **name, first node, second node, value**.
A node is a point where parts connect. Node `0` is ground, and every circuit needs it.

| Part | Example | Meaning |
| :--- | :--- | :--- |
| Resistor | `R1 1 2 2k` | 2 kΩ between nodes 1 and 2 |
| Voltage source | `V1 1 0 10` | 10 V, with + at node 1 |
| Current source | `I1 0 2 1m` | pushes 1 mA from node 0 to node 2 |
| Capacitor | `C1 2 0 10u` | 10 µF |
| Inductor | `L1 2 3 5m` | 5 mH |

**Short forms:** `p` pico, `n` nano, `u` micro, `m` milli, `k` kilo, `meg` mega, `g` giga.
Careful: `m` is always milli, so 1 MΩ is `1meg`.

**AC circuits:** add a line with the frequency, such as `.AC 50`, and write sources as
`V1 1 0 AC 10 30` (10 V peak, 30° phase). For a range of frequencies, write
`.AC DEC 20 10 100k` (20 points per decade, 10 Hz to 100 kHz).

**Controlled sources:** `E1 3 0 2 0 -10` makes a voltage of -10 × V(2), and `G1` does the same
for a current. `H1 3 0 V1 50` makes a voltage of 50 × the current in V1, and `F1` a current.

Lines that start with `*` are notes and are ignored.
"""

NODAL, MESH = "Nodal Analysis", "Mesh Analysis"
MAX_SHARED_LENGTH = 1500  # characters of a circuit that still fit in a link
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
    st.caption(
        "How large the output is at each frequency. 0 dB means as large as the input, and "
        "-20 dB means ten times smaller. Move over a curve to read its values."
    )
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
        st.error(str(err))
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


def add_part(netlist: str, label: str, node1: str, node2: str, value: str) -> str:
    """Return the netlist with one more part, named automatically (R1, R2, ...)."""
    letter, unit, sample = PART_KINDS[label]
    node1, node2, value = node1.strip(), node2.strip(), value.strip()
    if not re.fullmatch(r"\w+", node1) or not re.fullmatch(r"\w+", node2):
        raise ValueError("Give both nodes a short name without spaces, such as 0, 1 or out.")
    if node1.upper() == node2.upper():
        raise ValueError("The two nodes must be different.")
    if not value:
        raise ValueError(f"Type a value, for example {sample}.")
    parse_value(value, unit)  # raises a ValueError with an explanation if it is not a number

    lines = netlist.rstrip().splitlines()
    first_words = [line.split()[0].upper() for line in lines if line.split()]
    number = 1
    while f"{letter}{number}" in first_words:
        number += 1
    is_ac_source = letter in "VI" and ".AC" in first_words
    new_line = f"{letter}{number} {node1} {node2} {'AC ' if is_ac_source else ''}{value}"

    # Keep the lines that start with a dot (.AC, .END) at the bottom
    position = len(lines)
    while position and (not lines[position - 1].strip() or lines[position - 1].startswith(".")):
        position -= 1
    return "\n".join([*lines[:position], new_line, *lines[position:]])


def _load_first_circuit() -> None:
    """Fill the page on the first visit, from a shared link if there is one."""
    if "netlist_box" in st.session_state:
        return
    shared = st.query_params.get("circuit")
    st.session_state["netlist_box"] = shared or EXAMPLE_CIRCUITS[FIRST_EXAMPLE]
    st.session_state["loops_box"] = ""


def _update_link(netlist: str) -> None:
    """Keep the circuit in the page address, so that the address can be shared."""
    if netlist == EXAMPLE_CIRCUITS[FIRST_EXAMPLE] or len(netlist) > MAX_SHARED_LENGTH:
        st.query_params.pop("circuit", None)
    elif st.query_params.get("circuit") != netlist:
        st.query_params["circuit"] = netlist


def _on_example_chosen() -> None:
    st.session_state["netlist_box"] = EXAMPLE_CIRCUITS[st.session_state["example"]]
    st.session_state["loops_box"] = ""  # loops typed for the last circuit do not fit


def _on_add_part() -> None:
    state = st.session_state
    try:
        state["netlist_box"] = add_part(
            state["netlist_box"],
            state["part_kind"],
            state["part_node1"],
            state["part_node2"],
            state["part_value"],
        )
    except ValueError as err:
        state["part_error"] = str(err)
        return
    state["part_error"] = ""
    state["part_value"] = ""


def _render_input() -> str:
    """Show the example list, the circuit text and the ways to change it."""
    # A menu, not a select box: a select box also sends its old choice when "Solve" is clicked
    # right after typing, which would load that example over the circuit that was typed.
    st.menu_button(
        "Load an example",
        options=list(EXAMPLE_CIRCUITS),
        key="example",
        on_click=_on_example_chosen,
        width="stretch",
    )
    netlist = st.text_area("Your circuit (one part per line)", key="netlist_box", height=190)
    solve_col, add_col = st.columns(2)
    # Leaving the text box is what updates the page. The button gives people a clear way to do it.
    solve_col.button("Solve", type="primary", width="stretch")
    with add_col.popover("Add a part", width="stretch"), st.form("part_form", border=False):
        kind = st.selectbox("Part", options=list(PART_KINDS), key="part_kind")
        first, second = st.columns(2)
        first.text_input("From node (+)", key="part_node1", placeholder="1")
        second.text_input("To node (-)", key="part_node2", placeholder="0")
        st.text_input("Value", key="part_value", placeholder="such as 10, 2k or 5m")
        st.caption("Node 0 is ground. A current source pushes current from the first node to the second.")
        st.form_submit_button("Add to circuit", on_click=_on_add_part)
        if st.session_state.get("part_error"):
            st.error(st.session_state["part_error"])
    with st.expander("How to write a circuit"):
        st.markdown(HELP_TEXT)
    return netlist


def _render_answer(result: SolutionResult, second_opinion: SolutionResult | None) -> None:
    """Show the final values and say how they were checked."""
    volts_col, parts_col = st.columns([1, 3])
    with volts_col:
        st.markdown("**Node voltages**")
        st.table(
            [
                {"Node": node, "Voltage": format_with_unit(volts, "V")}
                for node, volts in result.node_voltages.items()
                if node != "0"
            ]
        )
    with parts_col:
        st.markdown("**Every part**")
        _, rows = component_table(result)
        headers = ["Part", "From → to", "Voltage", "Current", "Power", "Role"]
        if result.frequency is not None:
            headers[4:5] = ["Real power", "Reactive power"]
        roles = {"Absorbed": "Uses power", "Supplied": "Supplies power"}
        st.table(
            [
                dict(zip(headers, [*row[:-1], roles.get(row[-1], row[-1])]))
                for row in (
                    [cell.replace("->", "→") for cell in row] for row in rows
                )
            ]
        )
    st.caption(
        "Voltages are measured from the first node to the second. A minus sign means the "
        "voltage or current goes the other way. Negative power means the part supplies power."
        + (" AC values are peak values with their phase angle." if result.frequency else "")
    )

    if not result.power_balanced:
        st.warning(
            f"The supplied and used power differ by {format_net_power(result)}, so this answer "
            "may not be exact. This can happen when values are extremely far apart."
        )
        return
    message = (
        f"Checked: the power supplied ({format_with_unit(result.total_power_supplied, 'W')}) "
        f"equals the power used ({format_with_unit(result.total_power_absorbed, 'W')})"
    )
    if second_opinion is None:
        st.success(message + ".")
        return
    agrees, volts, amps = compare_solutions(result, second_opinion)
    if agrees:
        st.success(message + ", and Nodal and Mesh Analysis agree.")
    else:
        st.warning(
            "Nodal and Mesh Analysis do not agree: the largest difference is "
            f"{format_with_unit(volts, 'V')} and {format_with_unit(amps, 'A')}. "
            "This can happen when values are extremely far apart."
        )


def _render_steps(result: SolutionResult, full_matrices: bool) -> None:
    """Show the working in the order used on an exam paper."""
    gauss = result.gaussian_result
    st.markdown("##### 1. Set up")
    st.caption("  \n".join(f"• {_plain(note)}" for note in result.notes))

    st.markdown("##### 2. Write the equations")
    equations = [f"({idx}) {text}" for idx, text in enumerate(result.equations, start=1)]
    st.code("\n".join(equations), language=None, wrap_lines=True)

    st.markdown("##### 3. Put them in a matrix")
    st.caption(f"The unknowns are {_plain(', '.join(result.unknown_names))}.")
    st.code(format_augmented_matrix(gauss.initial_augmented, result.unknown_names), language=None)

    st.markdown("##### 4. Eliminate (Gaussian elimination)")
    if not gauss.steps:
        st.caption("Nothing to eliminate: every number below the diagonal is already zero.")
    parts = []
    for title, operations, matrix in elimination_stages(gauss, full_matrices):
        parts.append("\n".join([f"{title}:", *(f"  {text}" for text in operations)]))
        if matrix is not None:
            parts[-1] += "\n" + format_augmented_matrix(matrix, result.unknown_names)
    if parts:
        st.code("\n\n".join(parts), language=None)

    st.markdown("##### 5. Solve from the last row up")
    st.code("\n".join(gauss.back_substitution_steps), language=None, wrap_lines=True)


def _render_working(
    circuit: Circuit, nodal: SolutionResult
) -> tuple[SolutionResult | None, bool]:
    """Show the steps of the chosen method. Returns (mesh result if shown, full matrices)."""
    method = st.radio(
        "Method",
        options=[NODAL, MESH],
        captions=["Finds the voltage of every node (KCL)", "Finds the current in every loop (KVL)"],
        horizontal=True,
        key="method",
    )
    full_matrices = st.toggle("Show the matrix after every single step", key="full_matrices")

    if method == NODAL:
        # Streamlit forgets a widget's value while the widget is hidden, so store it
        # again on every run to keep the user's own loops for when they switch back.
        st.session_state["loops_box"] = st.session_state.get("loops_box", "")
        _render_steps(nodal, full_matrices)
        return None, full_matrices

    with st.expander("Choose the mesh loops yourself (optional)"):
        loops_text = st.text_area(
            "One loop per line",
            key="loops_box",
            placeholder="Leave empty to find the loops automatically.\nExample:\nV1 R1 R2\nR2 I1",
            height=110,
        )
    try:
        loops = parse_loops_text(loops_text) if loops_text.strip() else None
        mesh = solve_mesh(circuit, loops=loops)
    except CircuitError as err:
        st.error(str(err))
        return None, full_matrices
    _render_steps(mesh, full_matrices)
    return mesh, full_matrices


def _render_downloads(report: str, diagram: str, netlist: str) -> None:
    """Offer the report, the drawing and a link."""
    report_col, diagram_col = st.columns(2)
    report_col.download_button(
        "Download the full working (.txt)",
        data=report,
        file_name="circuit_solution_report.txt",
        mime="text/plain",
        width="stretch",
    )
    diagram_col.download_button(
        "Download the diagram (.svg)",
        data=diagram,
        file_name="circuit_diagram.svg",
        mime="image/svg+xml",
        width="stretch",
    )
    if len(netlist) <= MAX_SHARED_LENGTH:
        st.caption(
            "To share this circuit, copy the address of this page from your browser. "
            "Whoever opens it sees the same circuit."
        )
    else:
        st.caption("This circuit is too long to fit in a link, so share the files instead.")


def main() -> None:
    st.set_page_config(page_title="Circuit Solver", page_icon="⚡", layout="wide")
    st.html("<style>.block-container {padding-top: 3.5rem; max-width: 1200px}</style>")
    st.title("⚡ Circuit Solver", anchor=False)
    st.markdown("Describe a circuit to get its diagram, its answer, and every step of the working.")
    _load_first_circuit()

    input_col, diagram_col = st.columns([2, 3], gap="large")
    with input_col:
        netlist = _render_input()
    _update_link(netlist)

    with diagram_col:
        diagram_area = st.empty()
        if not netlist.strip():
            st.info("Load an example, write a circuit, or use **Add a part** to start.")
            return
        dark = st.context.theme.type == "dark"
        try:
            circuit = parse_netlist(netlist)
            # Shown before solving, so the drawing is there even if the circuit has no solution
            diagram_area.image(render_schematic(circuit, dark=dark))
            nodal = solve_nodal(circuit)
        except CircuitError as err:
            st.error(
                f"**This circuit cannot be solved yet.**  \n{_plain(str(err))}  \n\n"
                "A part looks like `R1 1 2 2k`: name, first node, second node, value. "
                "See **How to write a circuit** for more examples."
            )
            return
        diagram_area.image(render_schematic(circuit, nodal, dark=dark))
        st.caption("Blue labels are the nodes and their voltages, measured from ground (node 0).")

    try:
        automatic_mesh = solve_mesh(circuit)
    except CircuitError:
        automatic_mesh = None  # not every circuit can be solved with Mesh Analysis

    names = ["Answer", "Step-by-step working", "Save or share"]
    if circuit.frequency is not None:
        names.insert(2, "Frequency plot")
    tabs = dict(zip(names, st.tabs(names)))
    with tabs["Answer"]:
        _render_answer(nodal, automatic_mesh)
    with tabs["Step-by-step working"]:
        chosen_mesh, full_matrices = _render_working(circuit, nodal)

    mesh = chosen_mesh or automatic_mesh
    if mesh is None:
        report = format_solution_report(nodal, True, full_matrices)
    else:
        report = format_comparison_report(nodal, mesh, True, full_matrices)
    if "Frequency plot" in tabs:
        with tabs["Frequency plot"]:
            bode = _render_bode(circuit)
        if bode is not None:
            report += "\n" + format_bode_report(bode)
    with tabs["Save or share"]:
        _render_downloads(report, render_schematic(circuit, nodal), netlist)


if __name__ == "__main__":
    main()
