"""Mesh and Supermesh Analysis solver for planar DC resistive circuits.

Important limitation (Viva note):
  Classical Mesh Analysis ONLY works for PLANAR circuits — circuits that can be
  drawn on a flat 2D surface without any wires crossing. In a planar circuit with
  B branches and N nodes, there are M = B - N + 1 independent 'window-pane' meshes.
  Non-planar circuits (such as a 3D cube or K_{3,3} utility graph) cannot be
  partitioned into non-overlapping planar window meshes; use Modified Nodal
  Analysis (MNA) for non-planar circuits.

How this solver works:
  1. The user supplies each mesh loop as an ordered list of component names,
     for example: [["V1", "R1", "R2"], ["R2", "R3", "I1"]].
  2. Each loop is validated to ensure its components connect end-to-end in a
     single closed simple cycle, and that M = B - N + 1 independent loops cover
     the circuit.
  3. Current sources are handled just like on an exam paper:
       - Current source in 1 mesh: fixes that mesh current directly.
       - Current source shared between 2 meshes: gives 1 current constraint equation
         and combines the 2 meshes into a Supermesh KVL equation so the unknown
         voltage across the current source cancels out.
  4. The linear system A * I_mesh = b is solved by hand-written Gaussian elimination.
  5. Branch currents are summed from mesh currents, node voltages are found from
     ground V(0) = 0 V via Ohm's Law and voltage sources, and total power balance
     sum(P) = 0 is checked.
"""

from collections import deque

from circuit_solver.errors import ValidationError
from circuit_solver.linear_algebra import gaussian_elimination
from circuit_solver.models import Circuit, Component, SolutionResult
from circuit_solver.nodal import build_power_and_component_results
from circuit_solver.units import format_with_unit


def parse_loops_text(loops_text: str) -> list[list[str]]:
    """Parse mesh loops from a CLI or Streamlit text string.

    Accepts semicolon-separated or newline-separated loops, with components
    separated by spaces or commas. Example:
        "V1, R1, R2; R2, R3, I1"
    """
    loops: list[list[str]] = []
    # Split by ';' or newline
    raw_chunks = loops_text.replace(";", "\n").splitlines()
    for chunk in raw_chunks:
        cleaned = chunk.strip()
        if not cleaned or cleaned.startswith("#") or cleaned.startswith("*"):
            continue
        # Allow optional prefix like "Mesh 1:" or ".MESH"
        if ":" in cleaned:
            cleaned = cleaned.split(":", 1)[1].strip()
        tokens = [
            tok.strip()
            for tok in cleaned.replace(",", " ").split()
            if tok.strip()
        ]
        if tokens and tokens[0].upper() in (".MESH", "MESH", "LOOP"):
            tokens = tokens[1:]
        if tokens:
            loops.append(tokens)
    return loops


def _trace_single_loop(
    circuit: Circuit,
    comp_names: list[str],
    mesh_number: int,
) -> tuple[list[tuple[Component, int]], str]:
    """Validate one ordered list of component names and trace its directed cycle.

    Returns:
      - steps: list of (Component, sign) where sign = +1 if traversed node1 -> node2,
        and sign = -1 if traversed node2 -> node1.
      - description: human-readable node-and-component path around the loop.
    """
    if len(comp_names) < 2:
        raise ValidationError(
            f"Invalid loop in Mesh {mesh_number}: a closed loop requires at least "
            f"2 components, but got {len(comp_names)}."
        )

    comps: list[Component] = []
    seen_in_loop: set[str] = set()
    for raw_name in comp_names:
        comp = circuit.get_component(raw_name)
        if comp is None:
            raise ValidationError(
                f"Invalid loop in Mesh {mesh_number}: component '{raw_name}' does not "
                f"exist in the netlist."
            )
        upper = comp.name.upper()
        if upper in seen_in_loop:
            raise ValidationError(
                f"Invalid loop in Mesh {mesh_number}: component '{comp.name}' is listed "
                f"more than once in the same loop."
            )
        seen_in_loop.add(upper)
        comps.append(comp)

    # Special case: 2 parallel components forming a 2-branch loop
    if len(comps) == 2:
        c0, c1 = comps[0], comps[1]
        if {c0.node1, c0.node2} != {c1.node1, c1.node2}:
            raise ValidationError(
                f"Invalid loop in Mesh {mesh_number} ({c0.name}, {c1.name}): "
                f"two components only form a closed loop if they share both nodes."
            )
        # If c0 is a voltage source, traverse from (-) node2 to (+) node1 like textbooks
        if c0.kind == "V":
            start_node = c0.node2
            mid_node = c0.node1
            sign0 = -1
        else:
            start_node = c0.node1
            mid_node = c0.node2
            sign0 = 1

        sign1 = 1 if (c1.node1 == mid_node and c1.node2 == start_node) else -1
        desc = (
            f"Mesh {mesh_number} (I_m{mesh_number}): "
            f"{start_node} -> [{c0.name}] -> {mid_node} -> [{c1.name}] -> {start_node}"
        )
        return [(c0, sign0), (c1, sign1)], desc

    # General case: 3 or more components in a simple cycle
    first = comps[0]
    for first_sign, start_node, second_node in (
        (1, first.node1, first.node2),
        (-1, first.node2, first.node1),
    ):
        traced: list[tuple[Component, int]] = [(first, first_sign)]
        visited_nodes: list[str] = [start_node]
        curr_node = second_node
        valid = True

        for comp in comps[1:]:
            if curr_node in visited_nodes:
                # Re-visited a node early -> figure-8, not a simple mesh loop!
                valid = False
                break
            visited_nodes.append(curr_node)

            if comp.node1 == curr_node:
                traced.append((comp, 1))
                curr_node = comp.node2
            elif comp.node2 == curr_node:
                traced.append((comp, -1))
                curr_node = comp.node1
            else:
                valid = False
                break

        if valid and curr_node == start_node and len(set(visited_nodes)) == len(comps):
            # Build readable path string: n0 -> [C0] -> n1 -> [C1] -> ... -> n0
            parts = [visited_nodes[0]]
            for idx, (comp, _) in enumerate(traced):
                next_node = (
                    visited_nodes[idx + 1]
                    if idx + 1 < len(visited_nodes)
                    else start_node
                )
                parts.append(f"[{comp.name}] -> {next_node}")
            desc = f"Mesh {mesh_number} (I_m{mesh_number}): " + " -> ".join(parts)
            return traced, desc

    joined = ", ".join(comp_names)
    raise ValidationError(
        f"Invalid loop in Mesh {mesh_number} ([{joined}]): components do not connect "
        f"consecutively to form a single closed simple loop."
    )


def _matrix_rank(rows: list[list[float]], tol: float = 1e-10) -> int:
    """Compute the rank of a 2D matrix using simple row reduction (no numpy)."""
    if not rows or not rows[0]:
        return 0
    mat = [list(r) for r in rows]
    num_rows = len(mat)
    num_cols = len(mat[0])
    rank = 0

    for col in range(num_cols):
        if rank >= num_rows:
            break
        pivot = None
        for r in range(rank, num_rows):
            if abs(mat[r][col]) > tol:
                pivot = r
                break
        if pivot is None:
            continue
        mat[rank], mat[pivot] = mat[pivot], mat[rank]
        piv_val = mat[rank][col]
        for r in range(rank + 1, num_rows):
            if abs(mat[r][col]) > tol:
                factor = mat[r][col] / piv_val
                for c in range(col, num_cols):
                    mat[r][c] -= factor * mat[rank][c]
        rank += 1

    return rank


def solve_mesh(
    circuit: Circuit,
    loops: list[list[str]] | None = None,
) -> SolutionResult:
    """Solve a planar DC circuit step-by-step using Mesh and Supermesh Analysis."""
    chosen_loops = loops if loops is not None else circuit.mesh_loops
    if not chosen_loops:
        raise ValidationError(
            "Invalid loops: Mesh Analysis requires a list of ordered component loops "
            "(either via --loops, solve_mesh(circuit, loops=...), or .MESH lines in the netlist)."
        )

    num_branches = len(circuit.components)
    num_nodes = len(circuit.nodes)
    expected_meshes = num_branches - num_nodes + 1

    if expected_meshes <= 0:
        raise ValidationError(
            "Invalid loops: this circuit has no closed loops to solve with Mesh Analysis."
        )

    # Trace and validate each individual loop first so bad loop syntax gets a specific error
    traced_loops: list[list[tuple[Component, int]]] = []
    loop_descriptions: list[str] = []
    for idx, comp_names in enumerate(chosen_loops, start=1):
        traced, desc = _trace_single_loop(circuit, comp_names, idx)
        traced_loops.append(traced)
        loop_descriptions.append(desc)

    if len(traced_loops) != expected_meshes:
        raise ValidationError(
            f"Invalid loops: this circuit has B={num_branches} branches and N={num_nodes} "
            f"nodes, so it requires B - N + 1 = {expected_meshes} independent mesh loop(s), "
            f"but {len(traced_loops)} loop(s) were provided."
        )

    num_meshes = len(traced_loops)
    comp_index = {comp.name: i for i, comp in enumerate(circuit.components)}

    # Build M x B loop-branch incidence matrix S:
    # S[m][b] = +1 if mesh m traverses branch b from node1->node2, -1 if node2->node1, else 0
    incidence: list[list[int]] = [
        [0 for _ in range(num_branches)] for _ in range(num_meshes)
    ]
    for m, steps in enumerate(traced_loops):
        for comp, sign in steps:
            incidence[m][comp_index[comp.name]] = sign

    # Every component must appear in at least one mesh loop (catches missed branches / open stubs)
    uncovered = [
        comp.name
        for b_idx, comp in enumerate(circuit.components)
        if all(incidence[m][b_idx] == 0 for m in range(num_meshes))
    ]
    if uncovered:
        joined = ", ".join(f"'{name}'" for name in uncovered)
        raise ValidationError(
            f"Invalid loops: component(s) {joined} are not included in any mesh loop. "
            f"Every circuit branch must belong to at least one mesh."
        )

    # Check that all M loops are linearly independent
    float_incidence = [[float(val) for val in row] for row in incidence]
    if _matrix_rank(float_incidence) < num_meshes:
        raise ValidationError(
            "Invalid loops: the provided loops are linearly dependent (one loop is a "
            "combination of others). List only independent 'window-pane' meshes."
        )

    unknown_names = [f"I_m{m + 1}" for m in range(num_meshes)]
    notes: list[str] = [
        "Planar circuit rule: Mesh Analysis applies only to planar circuits (circuits drawable on a flat plane without crossing wires).",
        "Sign rules: V has (+) at node1 and (-) at node2; going (+) to (-) is a voltage drop (+V), while (-) to (+) is a voltage rise (-V). Shared resistors carry the algebraic sum/difference of their mesh currents.",
    ]
    notes.extend(loop_descriptions)

    # Build raw KVL (resistors & voltage sources only) for each mesh m:
    # raw_a[m] * I_mesh = raw_b[m], plus unknown current-source voltage drops cs_coeff[m][k] * V_cs_k
    current_sources = [c for c in circuit.components if c.kind == "I"]
    num_cs = len(current_sources)

    raw_a: list[list[float]] = [
        [0.0 for _ in range(num_meshes)] for _ in range(num_meshes)
    ]
    raw_b: list[float] = [0.0 for _ in range(num_meshes)]
    raw_terms: list[list[str]] = [[] for _ in range(num_meshes)]

    for m, steps in enumerate(traced_loops):
        for comp, sign in steps:
            b_idx = comp_index[comp.name]
            if comp.kind == "R":
                # Voltage drop along mesh m direction = R * sum_j (sign * S[j][b]) * I_mj
                sharing_parts: list[str] = []
                for j in range(num_meshes):
                    rel = sign * incidence[j][b_idx]
                    if rel != 0:
                        raw_a[m][j] += rel * comp.value
                        prefix = "" if (not sharing_parts and rel > 0) else ("+ " if rel > 0 else "- ")
                        if not sharing_parts and rel < 0:
                            prefix = "-"
                        sharing_parts.append(f"{prefix}I_m{j + 1}")
                inner = " ".join(sharing_parts)
                raw_terms[m].append(f"{comp.raw_value}*({inner})")

            elif comp.kind == "V":
                # sign == +1: (+) node1 -> (-) node2 is a voltage DROP (+V on LHS => -V on RHS)
                # sign == -1: (-) node2 -> (+) node1 is a voltage RISE (-V on LHS => +V on RHS)
                drop = sign * comp.value
                raw_b[m] -= drop
                if drop >= 0:
                    raw_terms[m].append(f"+ {abs(drop):g} V")
                else:
                    raw_terms[m].append(f"- {abs(drop):g} V")

    matrix_a: list[list[float]] = []
    vector_b: list[float] = []
    equations: list[str] = []

    # Step 1: Add 1 current constraint equation for each current source
    for cs in current_sources:
        b_idx = comp_index[cs.name]
        row = [float(incidence[m][b_idx]) for m in range(num_meshes)]
        matrix_a.append(row)
        vector_b.append(cs.value)

        involved_meshes = [
            m for m in range(num_meshes) if incidence[m][b_idx] != 0
        ]
        lhs_pieces: list[str] = []
        for m in involved_meshes:
            s = incidence[m][b_idx]
            if not lhs_pieces:
                lhs_pieces.append(f"I_m{m + 1}" if s > 0 else f"-I_m{m + 1}")
            else:
                lhs_pieces.append(f"+ I_m{m + 1}" if s > 0 else f"- I_m{m + 1}")
        lhs_str = " ".join(lhs_pieces)

        if len(involved_meshes) == 1:
            m_only = involved_meshes[0] + 1
            equations.append(
                f"Current source constraint ({cs.name} in Mesh {m_only}): "
                f"{lhs_str} = {format_with_unit(cs.value, 'A')}"
            )
        else:
            mesh_list = ", ".join(f"Mesh {m + 1}" for m in involved_meshes)
            notes.append(
                f"Supermesh formed: Current source {cs.name} ({format_with_unit(cs.value, 'A')}) "
                f"is shared between {mesh_list}. We write a current constraint for {cs.name} "
                f"and combine {mesh_list} into a Supermesh KVL equation."
            )
            equations.append(
                f"Supermesh current constraint ({cs.name} shared by {mesh_list}): "
                f"{lhs_str} = {format_with_unit(cs.value, 'A')}"
            )

    # Step 2: Eliminate unknown current-source voltages by combining shared meshes into Supermeshes
    # Each active KVL item tracks:
    #   "weights": {mesh_index: multiplier}
    #   "cs_coeffs": [coeff on V(cs_0), ..., coeff on V(cs_{P-1})]
    active_kvls: list[dict[str, object]] = []
    for m in range(num_meshes):
        cs_coeffs = [
            float(incidence[m][comp_index[cs.name]]) for cs in current_sources
        ]
        active_kvls.append({"weights": {m: 1.0}, "cs_coeffs": cs_coeffs})

    for cs_idx in range(num_cs):
        containing = [
            idx
            for idx, item in enumerate(active_kvls)
            if abs(item["cs_coeffs"][cs_idx]) > 1e-12  # type: ignore[index]
        ]
        if not containing:
            continue
        piv_pos = containing[0]
        piv_item = active_kvls[piv_pos]
        piv_c = float(piv_item["cs_coeffs"][cs_idx])  # type: ignore[index]
        piv_weights: dict[int, float] = piv_item["weights"]  # type: ignore[assignment]

        for other_pos in containing[1:]:
            other_item = active_kvls[other_pos]
            other_c = float(other_item["cs_coeffs"][cs_idx])  # type: ignore[index]
            factor = other_c / piv_c

            # Combine weights: new_other = other - factor * pivot
            other_weights: dict[int, float] = other_item["weights"]  # type: ignore[assignment]
            for m_key, w_val in piv_weights.items():
                other_weights[m_key] = other_weights.get(m_key, 0.0) - factor * w_val
                if abs(other_weights[m_key]) < 1e-12:
                    del other_weights[m_key]

            other_cs: list[float] = other_item["cs_coeffs"]  # type: ignore[assignment]
            piv_cs: list[float] = piv_item["cs_coeffs"]  # type: ignore[assignment]
            for k in range(num_cs):
                other_cs[k] -= factor * piv_cs[k]

        # Remove pivot equation (which contained the unknown voltage across cs_idx)
        active_kvls.pop(piv_pos)

    # Convert each remaining active KVL / Supermesh KVL into a row of A * x = b
    for item in active_kvls:
        weights: dict[int, float] = item["weights"]  # type: ignore[assignment]
        sorted_meshes = sorted(weights.keys())

        # Normalize sign so the first mesh in the combination has a positive weight (+1)
        first_w = weights[sorted_meshes[0]]
        if first_w < 0:
            for k in sorted_meshes:
                weights[k] = -weights[k]

        row_a = [0.0 for _ in range(num_meshes)]
        rhs_b = 0.0
        combined_terms: list[str] = []

        for m in sorted_meshes:
            w = weights[m]
            for j in range(num_meshes):
                row_a[j] += w * raw_a[m][j]
            rhs_b += w * raw_b[m]

            mesh_expr = " + ".join(raw_terms[m]).replace("+ + ", "+ ").replace("+ - ", "- ")
            if abs(w - 1.0) < 1e-12:
                combined_terms.append(mesh_expr)
            elif abs(w + 1.0) < 1e-12:
                combined_terms.append(f"-({mesh_expr})")
            else:
                combined_terms.append(f"{w:g}*({mesh_expr})")

        matrix_a.append(row_a)
        vector_b.append(rhs_b)

        full_kvl_expr = " + ".join(combined_terms).replace("+ - ", "- ")
        if len(sorted_meshes) == 1:
            m_num = sorted_meshes[0] + 1
            equations.append(f"KVL around Mesh {m_num}: {full_kvl_expr} = 0")
        else:
            label = " + ".join(f"Mesh {m + 1}" for m in sorted_meshes)
            equations.append(f"Supermesh KVL ({label}): {full_kvl_expr} = 0")

    if len(matrix_a) != num_meshes:
        raise ValidationError(
            "Invalid loops or conflicting current sources: could not form a square "
            f"{num_meshes}x{num_meshes} system of mesh equations."
        )

    # Step 3: Solve A * I_mesh = b with hand-written Gaussian elimination
    gauss_res = gaussian_elimination(matrix_a, vector_b, unknown_names)
    mesh_currents = {
        name: val for name, val in zip(unknown_names, gauss_res.solution)
    }

    # Step 4: Compute branch currents (node1 -> node2) from mesh currents
    branch_currents: dict[str, float] = {}
    for b_idx, comp in enumerate(circuit.components):
        curr = 0.0
        for m in range(num_meshes):
            curr += incidence[m][b_idx] * gauss_res.solution[m]
        branch_currents[comp.name] = curr

    # Step 5: Reconstruct all node voltages from ground V(0) = 0 V via R and V branches
    node_voltages = _reconstruct_node_voltages(circuit, branch_currents)

    # Step 6: Compute component powers and verify total power balances to zero
    (
        comp_results,
        absorbed,
        supplied,
        net_sum,
        is_balanced,
    ) = build_power_and_component_results(circuit, node_voltages, branch_currents)

    return SolutionResult(
        method="Mesh Analysis",
        unknown_names=unknown_names,
        equations=equations,
        notes=notes,
        matrix_a=matrix_a,
        vector_b=vector_b,
        gaussian_result=gauss_res,
        unknown_values=dict(mesh_currents),
        node_voltages=node_voltages,
        component_results=comp_results,
        total_power_absorbed=absorbed,
        total_power_supplied=supplied,
        net_power_sum=net_sum,
        power_balanced=is_balanced,
        mesh_currents=mesh_currents,
        mesh_loop_descriptions=loop_descriptions,
    )


def _reconstruct_node_voltages(
    circuit: Circuit,
    branch_currents: dict[str, float],
) -> dict[str, float]:
    """Walk from ground V(0) = 0 V across resistors and voltage sources to find V(node)."""
    # Build directed voltage-change adjacency: (neighbor, V(neighbor) - V(curr))
    adj: dict[str, list[tuple[str, float, str]]] = {n: [] for n in circuit.nodes}
    for comp in circuit.components:
        if comp.kind == "R":
            # V(node1) - V(node2) = I * R
            v_drop = branch_currents[comp.name] * comp.value
        elif comp.kind == "V":
            # V(node1) - V(node2) = V_val
            v_drop = comp.value
        else:
            continue

        # From node1 to node2: V(node2) = V(node1) - v_drop
        adj[comp.node1].append((comp.node2, -v_drop, comp.name))
        # From node2 to node1: V(node1) = V(node2) + v_drop
        adj[comp.node2].append((comp.node1, v_drop, comp.name))

    node_voltages: dict[str, float] = {"0": 0.0}
    queue: deque[str] = deque(["0"])

    while queue:
        curr = queue.popleft()
        curr_v = node_voltages[curr]
        for neighbor, delta_v, comp_name in adj[curr]:
            implied_v = curr_v + delta_v
            if neighbor not in node_voltages:
                if abs(implied_v) < 1e-15:
                    implied_v = 0.0
                node_voltages[neighbor] = implied_v
                queue.append(neighbor)
            else:
                # KVL consistency sanity check across all paths
                scale = max(1.0, abs(node_voltages[neighbor]), abs(implied_v))
                if abs(node_voltages[neighbor] - implied_v) > 1e-6 * scale:
                    raise ValidationError(
                        f"KVL inconsistency detected at node '{neighbor}' via '{comp_name}'. "
                        f"Check that your mesh loops form a valid basis for a planar circuit."
                    )

    return {node: node_voltages[node] for node in circuit.nodes}
