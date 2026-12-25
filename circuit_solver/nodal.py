"""Modified Nodal Analysis (MNA) solver for DC resistive circuits.

How Modified Nodal Analysis works (Viva summary):
  1. Node '0' is the ground reference: V(0) = 0 V.
  2. For every non-ground node (N - 1 nodes), we assign an unknown node voltage V(n).
  3. Because the current through an ideal voltage source cannot be written directly
     from Ohm's Law, we also add one unknown branch current I(Vk) for each independent
     voltage source Vk (defined flowing from its '+' node1 to its '-' node2).
  4. We write:
       - (N - 1) KCL equations: sum of currents LEAVING each non-ground node = 0.
       - K voltage constraint equations: V(n_pos) - V(n_neg) = V_source.
         (When both terminals are non-ground nodes, this represents a Supernode.)
  5. We solve the linear system A * x = b using hand-written Gaussian elimination,
     then compute every branch current, power P = V * I, and verify sum(P) = 0.
"""

from circuit_solver.linear_algebra import gaussian_elimination
from circuit_solver.models import Circuit, ComponentResult, SolutionResult
from circuit_solver.units import format_with_unit


def build_power_and_component_results(
    circuit: Circuit,
    node_voltages: dict[str, float],
    branch_currents: dict[str, float],
    power_tolerance: float = 1e-7,
) -> tuple[dict[str, ComponentResult], float, float, float, bool]:
    """Compute voltage drop, current, and power for every component using Passive Sign Convention.

    Passive Sign Convention:
      - voltage_drop = V(node1) - V(node2)
      - current      = current flowing from node1 to node2 through the component
      - power        = voltage_drop * current
        * power > 0 : component ABSORBS (dissipates) power
        * power < 0 : component SUPPLIES (delivers) power
      - By Tellegen's Theorem / conservation of energy, sum(power) == 0.
    """
    comp_results: dict[str, ComponentResult] = {}
    absorbed = 0.0
    supplied = 0.0
    net_sum = 0.0

    for comp in circuit.components:
        v_drop = node_voltages[comp.node1] - node_voltages[comp.node2]
        curr = branch_currents[comp.name]
        if abs(v_drop) < 1e-15:
            v_drop = 0.0
        if abs(curr) < 1e-15:
            curr = 0.0
        power = v_drop * curr
        if abs(power) < 1e-15:
            power = 0.0

        comp_results[comp.name] = ComponentResult(
            name=comp.name,
            kind=comp.kind,
            node1=comp.node1,
            node2=comp.node2,
            voltage_drop=v_drop,
            current=curr,
            power=power,
        )

        net_sum += power
        if power > 0.0:
            absorbed += power
        elif power < 0.0:
            supplied += abs(power)

    # Scale tolerance slightly for high-power circuits while staying strict
    scale = max(1.0, absorbed, supplied)
    is_balanced = abs(net_sum) <= power_tolerance * scale
    return comp_results, absorbed, supplied, net_sum, is_balanced


def solve_nodal(circuit: Circuit) -> SolutionResult:
    """Solve a validated DC circuit step-by-step using Modified Nodal Analysis (MNA)."""
    non_ground = circuit.non_ground_nodes
    voltage_sources = [c for c in circuit.components if c.kind == "V"]

    num_nodes = len(non_ground)
    num_vsources = len(voltage_sources)
    size = num_nodes + num_vsources

    node_index = {node: idx for idx, node in enumerate(non_ground)}
    vsrc_index = {
        comp.name: num_nodes + idx for idx, comp in enumerate(voltage_sources)
    }

    unknown_names = [f"V({node})" for node in non_ground] + [
        f"I({comp.name})" for comp in voltage_sources
    ]

    # Initialize A (size x size) and b (size) with zeros
    matrix_a: list[list[float]] = [[0.0 for _ in range(size)] for _ in range(size)]
    vector_b: list[float] = [0.0 for _ in range(size)]

    notes: list[str] = [
        "Ground reference: V(0) = 0 V.",
        "Sign rules: For V sources, node1 is (+) and node2 is (-), with unknown current I(V) defined flowing from (+) to (-) inside the source. For I sources, current flows from node1 to node2 inside the source.",
    ]

    # Detect supernodes (voltage sources between two non-ground nodes) for exam clarity
    for vsrc in voltage_sources:
        if vsrc.node1 != "0" and vsrc.node2 != "0":
            notes.append(
                f"Supernode detected: {vsrc.name} ({format_with_unit(vsrc.value, 'V')}) "
                f"connects two non-ground nodes ('{vsrc.node1}' and '{vsrc.node2}'). "
                f"MNA handles this supernode by keeping I({vsrc.name}) in both KCL equations "
                f"and adding the supernode constraint V({vsrc.node1}) - V({vsrc.node2}) = {vsrc.value:g} V."
            )

    equations: list[str] = []

    # 1. Build KCL equations at each non-ground node: sum(currents leaving node) = 0
    for node in non_ground:
        row = node_index[node]
        kcl_terms: list[str] = []

        for comp in circuit.components:
            if comp.node1 != node and comp.node2 != node:
                continue

            if comp.kind == "R":
                other = comp.node2 if comp.node1 == node else comp.node1
                conductance = 1.0 / comp.value
                matrix_a[row][row] += conductance
                if other != "0":
                    matrix_a[row][node_index[other]] -= conductance
                    kcl_terms.append(
                        f"(V({node}) - V({other})) / {comp.raw_value}"
                    )
                else:
                    kcl_terms.append(f"V({node}) / {comp.raw_value}")

            elif comp.kind == "V":
                v_col = vsrc_index[comp.name]
                if comp.node1 == node:
                    # I(V) is defined from node1 -> node2, so it LEAVES node1
                    matrix_a[row][v_col] += 1.0
                    kcl_terms.append(f"+ I({comp.name})")
                else:
                    # I(V) ENTERS node2, so -I(V) leaves node2
                    matrix_a[row][v_col] -= 1.0
                    kcl_terms.append(f"- I({comp.name})")

            elif comp.kind == "I":
                if comp.node1 == node:
                    # Current source flows node1 -> node2, so it LEAVES node1 (+I on LHS -> -I on RHS)
                    vector_b[row] -= comp.value
                    kcl_terms.append(f"+ {format_with_unit(comp.value, 'A')}")
                else:
                    # Current source ENTERS node2 (-I leaving on LHS -> +I on RHS)
                    vector_b[row] += comp.value
                    kcl_terms.append(f"- {format_with_unit(comp.value, 'A')}")

        raw_expr = " + ".join(kcl_terms).replace("+ + ", "+ ").replace("+ - ", "- ")
        equations.append(f"KCL at node {node} (currents leaving = 0): {raw_expr} = 0")

    # 2. Build voltage source constraint equations: V(node1) - V(node2) = value
    for idx, vsrc in enumerate(voltage_sources):
        row = num_nodes + idx
        lhs_parts: list[str] = []

        if vsrc.node1 != "0":
            matrix_a[row][node_index[vsrc.node1]] = 1.0
            lhs_parts.append(f"V({vsrc.node1})")

        if vsrc.node2 != "0":
            matrix_a[row][node_index[vsrc.node2]] = -1.0
            if lhs_parts:
                lhs_parts.append(f"- V({vsrc.node2})")
            else:
                lhs_parts.append(f"-V({vsrc.node2})")

        vector_b[row] = vsrc.value
        lhs_str = " ".join(lhs_parts)
        equations.append(
            f"Voltage constraint ({vsrc.name}): {lhs_str} = {vsrc.value:g} V"
        )

    # 3. Solve A * x = b using hand-written Gaussian elimination
    gauss_res = gaussian_elimination(matrix_a, vector_b, unknown_names)

    unknown_values = {
        name: val for name, val in zip(unknown_names, gauss_res.solution)
    }

    # 4. Extract node voltages (including ground '0')
    node_voltages: dict[str, float] = {"0": 0.0}
    for node in non_ground:
        node_voltages[node] = gauss_res.solution[node_index[node]]

    # 5. Compute branch currents (defined from node1 -> node2 for every component)
    branch_currents: dict[str, float] = {}
    for comp in circuit.components:
        if comp.kind == "R":
            branch_currents[comp.name] = (
                node_voltages[comp.node1] - node_voltages[comp.node2]
            ) / comp.value
        elif comp.kind == "V":
            branch_currents[comp.name] = gauss_res.solution[vsrc_index[comp.name]]
        elif comp.kind == "I":
            branch_currents[comp.name] = comp.value

    # 6. Compute component power and power balance check
    (
        comp_results,
        absorbed,
        supplied,
        net_sum,
        is_balanced,
    ) = build_power_and_component_results(circuit, node_voltages, branch_currents)

    return SolutionResult(
        method="Modified Nodal Analysis (MNA)",
        unknown_names=unknown_names,
        equations=equations,
        notes=notes,
        matrix_a=matrix_a,
        vector_b=vector_b,
        gaussian_result=gauss_res,
        unknown_values=unknown_values,
        node_voltages=node_voltages,
        component_results=comp_results,
        total_power_absorbed=absorbed,
        total_power_supplied=supplied,
        net_power_sum=net_sum,
        power_balanced=is_balanced,
    )
