"""Modified Nodal Analysis (MNA) solver for DC and AC circuits.

How Modified Nodal Analysis works (Viva summary):
  1. Node '0' is the ground reference: V(0) = 0 V.
  2. For every non-ground node (N - 1 nodes), we assign an unknown node voltage V(n).
  3. Because the current through an ideal voltage source cannot be written directly
     from Ohm's Law, we also add one unknown branch current I(Vk) for each voltage
     source Vk (defined flowing from its '+' node1 to its '-' node2).
  4. We write:
       - (N - 1) KCL equations: sum of currents LEAVING each non-ground node = 0.
       - K voltage constraint equations: V(n_pos) - V(n_neg) = V_source.
         (When both terminals are non-ground nodes, this represents a Supernode.)
  5. A controlled source is written the same way, but its value is gain * (controlling
     voltage or current), so it adds entries to the matrix A instead of to b.
  6. We solve the linear system A * x = b using hand-written Gaussian elimination,
     then compute every branch current and power, and verify sum(P) = 0.
"""

from circuit_solver.branches import (
    Branch,
    build_branches,
    build_power_and_component_results,
    clean_dust,
    describe_branches,
    gain_term,
)
from circuit_solver.linear_algebra import gaussian_elimination
from circuit_solver.models import Circuit, SolutionResult
from circuit_solver.units import format_with_unit, join_terms, signed_amount


def _voltage_text(node1: str, node2: str) -> str:
    """Write V(node1) - V(node2), leaving out ground."""
    return join_terms([(sign, f"V({n})") for sign, n in ((1, node1), (-1, node2)) if n != "0"])


def solve_nodal(circuit: Circuit) -> SolutionResult:
    """Solve a validated circuit step-by-step using Modified Nodal Analysis (MNA)."""
    branches = build_branches(circuit)
    voltage_branches = [b for b in branches if b.law == "V"]
    non_ground = circuit.non_ground_nodes
    num_nodes = len(non_ground)
    size = num_nodes + len(voltage_branches)

    node_index = {node: idx for idx, node in enumerate(non_ground)}
    current_index = {b.comp.name: num_nodes + idx for idx, b in enumerate(voltage_branches)}
    unknown_names = [f"V({node})" for node in non_ground] + [
        f"I({b.comp.name})" for b in voltage_branches
    ]

    # Initialize A (size x size) and b (size) with zeros
    zero = 0.0 if circuit.frequency is None else 0j
    matrix_a: list[list[float | complex]] = [[zero] * size for _ in range(size)]
    vector_b: list[float | complex] = [zero] * size

    def add_voltage(row: int, node1: str, node2: str, factor: float | complex) -> None:
        """Add factor * (V(node1) - V(node2)) to the left side of an equation."""
        if node1 != "0":
            matrix_a[row][node_index[node1]] += factor
        if node2 != "0":
            matrix_a[row][node_index[node2]] -= factor

    def add_control(row: int, branch: Branch, factor: float) -> None:
        """Add factor * (controlling voltage or current) to the left side of an equation."""
        control = branch.comp.control
        if len(control) == 2:
            add_voltage(row, control[0], control[1], factor)
        else:
            matrix_a[row][current_index[control[0]]] += factor

    def control_text(branch: Branch) -> str:
        control = branch.comp.control
        if len(control) == 1:
            return f"I({control[0]})"
        text = _voltage_text(*control)
        return text if text.startswith("V(") and " " not in text else f"({text})"

    notes: list[str] = [
        "Ground reference: V(0) = 0 V.",
        "Sign rules: For V sources, node1 is (+) and node2 is (-), with unknown current I(V) defined flowing from (+) to (-) inside the source. For I sources, current flows from node1 to node2 inside the source.",
    ]
    notes.extend(describe_branches(circuit, branches))

    # Detect supernodes (voltage sources between two non-ground nodes) for exam clarity
    for branch in voltage_branches:
        comp = branch.comp
        if comp.kind != "L" and comp.node1 != "0" and comp.node2 != "0":
            notes.append(
                f"Supernode detected: {comp.name} connects two non-ground nodes "
                f"('{comp.node1}' and '{comp.node2}'). MNA handles this supernode by keeping "
                f"I({comp.name}) in both KCL equations and adding its voltage constraint."
            )

    equations: list[str] = []

    # 1. Build KCL equations at each non-ground node: sum(currents leaving node) = 0
    for row, node in enumerate(non_ground):
        terms: list[tuple[float, str]] = []
        for branch in branches:
            comp = branch.comp
            if node not in (comp.node1, comp.node2):
                continue
            leaving = 1.0 if comp.node1 == node else -1.0  # current is defined node1 -> node2

            if branch.law == "Z":
                other = comp.node2 if comp.node1 == node else comp.node1
                add_voltage(row, node, other, 1.0 / branch.value)
                text = _voltage_text(node, other)
                terms.append((1, f"{text if other == '0' else f'({text})'} / {branch.label}"))
            elif branch.law == "V":
                matrix_a[row][current_index[comp.name]] += leaving
                terms.append((leaving, f"I({comp.name})"))
            elif comp.control:
                add_control(row, branch, leaving * branch.gain)
                terms.append(gain_term(leaving, branch.gain, control_text(branch)))
            elif comp.kind == "I":
                vector_b[row] -= leaving * branch.value
                terms.append(signed_amount(leaving, branch.value, "A"))

        equations.append(
            f"KCL at node {node} (currents leaving = 0): {join_terms(terms)} = 0"
        )

    # 2. Build voltage constraint equations: V(node1) - V(node2) = value + gain * control
    for branch in voltage_branches:
        comp = branch.comp
        row = current_index[comp.name]
        add_voltage(row, comp.node1, comp.node2, 1.0)
        vector_b[row] = branch.value
        if comp.control:
            add_control(row, branch, -branch.gain)
            rhs = join_terms([gain_term(1, branch.gain, control_text(branch))])
        else:
            rhs = format_with_unit(branch.value, "V")
        equations.append(
            f"Voltage constraint ({comp.name}): {_voltage_text(comp.node1, comp.node2)} = {rhs}"
        )

    # 3. Solve A * x = b using hand-written Gaussian elimination
    gauss_res = gaussian_elimination(matrix_a, vector_b, unknown_names)
    solution = gauss_res.solution

    # 4. Extract node voltages (including ground '0')
    node_voltages = clean_dust(
        {"0": zero} | {node: solution[idx] for node, idx in node_index.items()}
    )

    # 5. Compute branch currents (defined from node1 -> node2 for every component)
    branch_currents: dict[str, float | complex] = {}
    for branch in branches:
        comp = branch.comp
        if branch.law == "Z":
            drop = node_voltages[comp.node1] - node_voltages[comp.node2]
            branch_currents[comp.name] = drop / branch.value
        elif branch.law == "V":
            branch_currents[comp.name] = solution[current_index[comp.name]]
        else:
            current = branch.value
            if len(comp.control) == 2:
                first, second = comp.control
                current += branch.gain * (node_voltages[first] - node_voltages[second])
            elif comp.control:
                current += branch.gain * solution[current_index[comp.control[0]]]
            branch_currents[comp.name] = current

    # 6. Compute component power and power balance check
    (
        comp_results,
        absorbed,
        supplied,
        net_sum,
        is_balanced,
    ) = build_power_and_component_results(circuit, branches, node_voltages, branch_currents)

    return SolutionResult(
        method="Modified Nodal Analysis (MNA)",
        unknown_names=unknown_names,
        equations=equations,
        notes=notes,
        matrix_a=matrix_a,
        vector_b=vector_b,
        gaussian_result=gauss_res,
        unknown_values=dict(zip(unknown_names, solution)),
        node_voltages=node_voltages,
        component_results=comp_results,
        total_power_absorbed=absorbed,
        total_power_supplied=supplied,
        net_power_sum=net_sum,
        power_balanced=is_balanced,
        frequency=circuit.frequency,
    )
