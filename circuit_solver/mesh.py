"""Mesh and Supermesh Analysis solver for planar DC and AC circuits.

Important limitation (Viva note):
  Classical Mesh Analysis ONLY works for PLANAR circuits — circuits that can be
  drawn on a flat 2D surface without any wires crossing. In a planar circuit with
  B branches and N nodes, there are M = B - N + 1 independent 'window-pane' meshes.
  Non-planar circuits (such as a 3D cube with diagonals or the K_{3,3} utility graph)
  cannot be partitioned into non-overlapping planar window meshes; use Modified Nodal
  Analysis (MNA) for non-planar circuits.

How this solver works:
  1. The meshes are found automatically (see loop_finder.py), or the user supplies each
     loop as an ordered list of component names: [["V1", "R1", "R2"], ["R2", "R3", "I1"]].
  2. User-supplied loops are validated to ensure their components connect end-to-end in
     a single closed simple cycle, and that M = B - N + 1 independent loops cover the
     circuit. Dead-end components lie on no loop, so they carry no current.
  3. Current sources are handled just like on an exam paper:
       - Current source in 1 mesh: fixes that mesh current directly.
       - Current source shared between 2 meshes: gives 1 current constraint equation
         and combines the 2 meshes into a Supermesh KVL equation so the unknown
         voltage across the current source cancels out.
  4. Each voltage or current that controls a source becomes one extra unknown, with one
     extra equation that writes it in terms of the mesh currents.
  5. The linear system A * x = b is solved by hand-written Gaussian elimination.
  6. Branch currents are summed from mesh currents, node voltages are found from
     ground V(0) = 0 V via Ohm's Law and voltage sources, and total power balance
     sum(P) = 0 is checked.
"""

from collections import deque

from circuit_solver.branches import (
    Branch,
    build_branches,
    build_power_and_component_results,
    clean_dust,
    describe_branches,
    gain_term,
)
from circuit_solver.errors import ValidationError
from circuit_solver.linear_algebra import gaussian_elimination
from circuit_solver.loop_finder import find_dead_ends, find_meshes
from circuit_solver.models import Circuit, Component, SolutionResult
from circuit_solver.units import format_with_unit, join_terms, signed_amount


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
) -> list[tuple[Component, int]]:
    """Validate one ordered list of component names and trace its directed cycle.

    Returns a list of (Component, sign) where sign = +1 if traversed node1 -> node2,
    and sign = -1 if traversed node2 -> node1.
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
        return [(c0, sign0), (c1, sign1)]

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
            return traced

    joined = ", ".join(comp_names)
    raise ValidationError(
        f"Invalid loop in Mesh {mesh_number} ([{joined}]): components do not connect "
        f"consecutively to form a single closed simple loop."
    )


def _describe_loop(steps: list[tuple[Component, int]], mesh_number: int) -> str:
    """Write a loop as a readable path: 0 -> [V1] -> 1 -> [R1] -> 0."""
    first, sign = steps[0]
    parts = [first.node1 if sign > 0 else first.node2]
    for comp, sign in steps:
        parts.append(f"[{comp.name}] -> {comp.node2 if sign > 0 else comp.node1}")
    return f"Mesh {mesh_number} (I_m{mesh_number}): " + " -> ".join(parts)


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


def _check_loops(
    circuit: Circuit,
    traced_loops: list[list[tuple[Component, int]]],
    incidence: list[list[int]],
    dead_ends: set[str],
) -> None:
    """Check that the loops cover the circuit and are independent."""
    num_branches = len(circuit.components)
    num_nodes = len(circuit.nodes)
    expected_meshes = num_branches - num_nodes + 1
    if len(traced_loops) != expected_meshes:
        raise ValidationError(
            f"Invalid loops: this circuit has B={num_branches} branches and N={num_nodes} "
            f"nodes, so it requires B - N + 1 = {expected_meshes} independent mesh loop(s), "
            f"but {len(traced_loops)} loop(s) were provided."
        )

    uncovered = [
        comp.name
        for idx, comp in enumerate(circuit.components)
        if comp.name not in dead_ends and all(row[idx] == 0 for row in incidence)
    ]
    if uncovered:
        joined = ", ".join(f"'{name}'" for name in uncovered)
        raise ValidationError(
            f"Invalid loops: component(s) {joined} are not included in any mesh loop. "
            f"Every circuit branch must belong to at least one mesh."
        )

    if _matrix_rank([[float(val) for val in row] for row in incidence]) < expected_meshes:
        raise ValidationError(
            "Invalid loops: the provided loops are linearly dependent (one loop is a "
            "combination of others). List only independent 'window-pane' meshes."
        )


def _walk_from(
    start: str, branches: list[Branch]
) -> dict[str, list[tuple[Branch, int]]]:
    """Return a path from `start` to every node, using only branches with a known voltage.

    Each path is a list of (branch, sign), sign = +1 if it is walked node1 -> node2.
    """
    paths: dict[str, list[tuple[Branch, int]]] = {start: []}
    queue: deque[str] = deque([start])
    while queue:
        node = queue.popleft()
        for branch in branches:
            comp = branch.comp
            if branch.law == "I" or node not in (comp.node1, comp.node2):
                continue
            sign = 1 if comp.node1 == node else -1
            neighbor = comp.node2 if sign > 0 else comp.node1
            if neighbor not in paths:
                paths[neighbor] = paths[node] + [(branch, sign)]
                queue.append(neighbor)
    return paths


def solve_mesh(
    circuit: Circuit,
    loops: list[list[str]] | None = None,
) -> SolutionResult:
    """Solve a planar circuit step-by-step using Mesh and Supermesh Analysis.

    Uses `loops` if given, else the .MESH lines of the netlist, else finds the meshes itself.
    """
    if len(circuit.components) - len(circuit.nodes) + 1 <= 0:
        raise ValidationError(
            "Invalid loops: this circuit has no closed loops to solve with Mesh Analysis."
        )

    chosen_loops = loops or circuit.mesh_loops
    if chosen_loops:
        traced_loops = [
            _trace_single_loop(circuit, names, idx)
            for idx, names in enumerate(chosen_loops, start=1)
        ]
    else:
        traced_loops = find_meshes(circuit)
    loop_descriptions = [
        _describe_loop(steps, idx) for idx, steps in enumerate(traced_loops, start=1)
    ]

    branches = build_branches(circuit)
    num_meshes = len(traced_loops)
    comp_index = {comp.name: i for i, comp in enumerate(circuit.components)}

    # Build M x B loop-branch incidence matrix S:
    # S[m][b] = +1 if mesh m traverses branch b from node1->node2, -1 if node2->node1, else 0
    incidence: list[list[int]] = [[0] * len(branches) for _ in range(num_meshes)]
    for m, steps in enumerate(traced_loops):
        for comp, sign in steps:
            incidence[m][comp_index[comp.name]] = sign

    dead_ends = find_dead_ends(circuit)
    _check_loops(circuit, traced_loops, incidence, dead_ends)

    # Unknowns: the mesh currents, then every voltage or current that controls a source
    controls = list(dict.fromkeys(b.comp.control for b in branches if b.comp.control))
    control_names = {
        c: f"V({c[0]},{c[1]})" if len(c) == 2 else f"I({c[0]})" for c in controls
    }
    control_column = {c: num_meshes + k for k, c in enumerate(controls)}
    mesh_names = [f"I_m{m + 1}" for m in range(num_meshes)]
    unknown_names = mesh_names + [control_names[c] for c in controls]
    size = len(unknown_names)
    zero = 0.0 if circuit.frequency is None else 0j

    notes: list[str] = [
        "Planar circuit rule: Mesh Analysis applies only to planar circuits (circuits drawable on a flat plane without crossing wires).",
        "Sign rules: V has (+) at node1 and (-) at node2; going (+) to (-) is a voltage drop (+V), while (-) to (+) is a voltage rise (-V). Shared resistors carry the algebraic sum/difference of their mesh currents.",
    ]
    notes.extend(describe_branches(circuit, branches))
    if not chosen_loops:
        notes.append("Mesh loops were found automatically from the netlist:")
    notes.extend(loop_descriptions)
    if dead_ends:
        joined = ", ".join(c.name for c in circuit.components if c.name in dead_ends)
        notes.append(f"Dead end: {joined} is on no closed loop, so its current is 0 A.")

    def current_terms(branch: Branch, sign: int, first: int = 0) -> list[tuple[float, str]]:
        """Write sign * (branch current) with mesh currents, starting with mesh `first`."""
        column = comp_index[branch.comp.name]
        order = [first] + [m for m in range(num_meshes) if m != first]
        return [
            (sign * incidence[m][column], mesh_names[m]) for m in order if incidence[m][column]
        ]

    def add_drop(
        row: list[float | complex], branch: Branch, sign: float, first: int = 0
    ) -> tuple[float | complex, list[tuple[float, str]]]:
        """Add sign * (V(node1) - V(node2)) of a branch to an equation.

        Unknowns go into `row`. Returns (the known part, the terms to print).
        """
        if branch.law == "Z":
            column = comp_index[branch.comp.name]
            for m in range(num_meshes):
                row[m] += sign * incidence[m][column] * branch.value
            inner = current_terms(branch, 1 if sign > 0 else -1, first)
            if not inner:
                return zero, []
            if len(inner) == 1:
                return zero, [(inner[0][0], f"{branch.label}*{inner[0][1]}")]
            return zero, [(1, f"{branch.label}*({join_terms(inner)})")]
        if branch.comp.control:
            control = branch.comp.control
            row[control_column[control]] += sign * branch.gain
            return zero, [gain_term(sign, branch.gain, control_names[control])]
        if branch.value == 0:
            return zero, []
        return sign * branch.value, [signed_amount(sign, branch.value, "V")]

    # Build raw KVL (every branch except current sources) for each mesh m:
    # raw_a[m] * x + raw_b[m] = 0, plus unknown current-source voltages, handled in step 2
    raw_a: list[list[float | complex]] = [[zero] * size for _ in range(num_meshes)]
    raw_b: list[float | complex] = [zero] * num_meshes
    raw_terms: list[list[tuple[float, str]]] = [[] for _ in range(num_meshes)]
    for m, steps in enumerate(traced_loops):
        for comp, sign in steps:
            branch = branches[comp_index[comp.name]]
            if branch.law != "I":
                known, terms = add_drop(raw_a[m], branch, sign, first=m)
                raw_b[m] += known
                raw_terms[m] += terms

    matrix_a: list[list[float | complex]] = []
    vector_b: list[float | complex] = []
    equations: list[str] = []

    # Step 1: Add 1 current constraint equation for each current source
    current_sources = [b for b in branches if b.law == "I"]
    for branch in current_sources:
        comp = branch.comp
        if comp.name in dead_ends:
            raise ValidationError(
                f"Mesh Analysis cannot solve this circuit: '{comp.name}' is a current source "
                f"on a dead end. Use Nodal Analysis instead."
            )
        column = comp_index[comp.name]
        involved = [m for m in range(num_meshes) if incidence[m][column] != 0]
        row = [zero + incidence[m][column] for m in range(num_meshes)] + [zero] * len(controls)
        rhs = format_with_unit(branch.value, "A")
        if comp.control:
            row[control_column[comp.control]] -= branch.gain
            rhs = join_terms([gain_term(1, branch.gain, control_names[comp.control])])
        matrix_a.append(row)
        vector_b.append(branch.value)

        constraint = f"{join_terms(current_terms(branch, 1))} = {rhs}"
        if len(involved) == 1:
            equations.append(
                f"Current source constraint ({comp.name} in Mesh {involved[0] + 1}): {constraint}"
            )
        else:
            mesh_list = ", ".join(f"Mesh {m + 1}" for m in involved)
            notes.append(
                f"Supermesh formed: Current source {comp.name} ({rhs}) "
                f"is shared between {mesh_list}. We write a current constraint for {comp.name} "
                f"and combine {mesh_list} into a Supermesh KVL equation."
            )
            equations.append(
                f"Supermesh current constraint ({comp.name} shared by {mesh_list}): {constraint}"
            )

    # Step 2: Eliminate unknown current-source voltages by combining shared meshes.
    # Each entry is (weights, cs_coeffs): how much of each mesh KVL it contains, and what is
    # left of the unknown voltage across each current source.
    active_kvls: list[tuple[list[float], list[float]]] = [
        (
            [1.0 if k == m else 0.0 for k in range(num_meshes)],
            [float(incidence[m][comp_index[b.comp.name]]) for b in current_sources],
        )
        for m in range(num_meshes)
    ]
    for cs_idx in range(len(current_sources)):
        containing = [item for item in active_kvls if abs(item[1][cs_idx]) > 1e-12]
        if not containing:
            continue
        pivot_weights, pivot_cs = containing[0]
        # Remove the pivot equation (which contained the unknown voltage across cs_idx)
        # and subtract it from the others, so that voltage cancels out
        active_kvls = [item for item in active_kvls if item is not containing[0]]
        for weights, cs_coeffs in containing[1:]:
            factor = cs_coeffs[cs_idx] / pivot_cs[cs_idx]
            weights[:] = [a - factor * b for a, b in zip(weights, pivot_weights)]
            cs_coeffs[:] = [a - factor * b for a, b in zip(cs_coeffs, pivot_cs)]

    # Convert each remaining active KVL / Supermesh KVL into a row of A * x = b
    for weights, _ in active_kvls:
        involved = [m for m in range(num_meshes) if abs(weights[m]) > 1e-12]
        # Normalize sign so the first mesh in the combination has a positive weight
        flip = -1.0 if weights[involved[0]] < 0 else 1.0

        row = [zero] * size
        rhs_value = zero
        terms: list[tuple[float, str]] = []
        for m in involved:
            weight = flip * weights[m]
            row = [a + weight * b for a, b in zip(row, raw_a[m])]
            rhs_value -= weight * raw_b[m]
            scale = "" if abs(abs(weight) - 1.0) < 1e-12 else f"{abs(weight):g}*"
            terms += [(weight * sign, scale + text) for sign, text in raw_terms[m]]
        matrix_a.append(row)
        vector_b.append(rhs_value)

        if len(involved) == 1:
            label = f"KVL around Mesh {involved[0] + 1}"
        else:
            label = f"Supermesh KVL ({' + '.join(f'Mesh {m + 1}' for m in involved)})"
        equations.append(f"{label}: {join_terms(terms)} = 0")

    if len(matrix_a) != num_meshes:
        raise ValidationError(
            "Mesh Analysis cannot solve this circuit: part of it is connected only through "
            "current sources, so their mesh equations are not independent. "
            "Use Nodal Analysis instead."
        )

    # Step 3: Add 1 equation that defines each controlling voltage or current
    for control in controls:
        row = [zero] * size
        rhs_value = zero
        terms = []
        if len(control) == 1:
            branch = branches[comp_index[control[0]]]
            for m in range(num_meshes):
                row[m] -= incidence[m][comp_index[control[0]]]
            terms = current_terms(branch, 1)
        else:
            path = _walk_from(control[0], branches).get(control[1])
            if path is None:
                raise ValidationError(
                    f"Mesh Analysis cannot write the controlling voltage {control_names[control]} "
                    f"with mesh currents, because only current sources connect those nodes. "
                    f"Use Nodal Analysis instead."
                )
            for branch, sign in path:
                known, new_terms = add_drop(row, branch, sign)
                rhs_value += known
                terms += new_terms
            row = [-val for val in row]
        row[control_column[control]] += 1.0
        matrix_a.append(row)
        vector_b.append(rhs_value)
        equations.append(
            f"Controlling {'current' if len(control) == 1 else 'voltage'}: "
            f"{control_names[control]} = {join_terms(terms)}"
        )

    # Step 4: Solve A * x = b with hand-written Gaussian elimination
    gauss_res = gaussian_elimination(matrix_a, vector_b, unknown_names)
    solution = gauss_res.solution

    # Step 5: Compute branch currents (node1 -> node2) from mesh currents
    branch_currents: dict[str, float | complex] = {}
    for column, comp in enumerate(circuit.components):
        branch_currents[comp.name] = sum(
            (incidence[m][column] * solution[m] for m in range(num_meshes)), zero
        )

    # Step 6: Reconstruct all node voltages by walking from ground V(0) = 0 V
    branch_drops: dict[str, float | complex] = {}
    for branch in branches:
        if branch.law == "Z":
            branch_drops[branch.comp.name] = branch.value * branch_currents[branch.comp.name]
        elif branch.law == "V":
            drop = branch.value
            if branch.comp.control:
                drop += branch.gain * solution[control_column[branch.comp.control]]
            branch_drops[branch.comp.name] = drop
    node_voltages = clean_dust(_reconstruct_node_voltages(circuit, branches, branch_drops, zero))

    # Step 7: Compute component powers and verify total power balances to zero
    (
        comp_results,
        absorbed,
        supplied,
        net_sum,
        is_balanced,
    ) = build_power_and_component_results(circuit, branches, node_voltages, branch_currents)

    return SolutionResult(
        method="Mesh Analysis",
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
        mesh_currents=dict(zip(mesh_names, solution)),
        mesh_loop_descriptions=loop_descriptions,
        frequency=circuit.frequency,
    )


def _reconstruct_node_voltages(
    circuit: Circuit,
    branches: list[Branch],
    branch_drops: dict[str, float | complex],
    zero: float | complex,
) -> dict[str, float | complex]:
    """Walk from ground V(0) = 0 V across known branch voltages to find every V(node)."""
    node_voltages: dict[str, float | complex] = {}
    for node, path in _walk_from("0", branches).items():
        node_voltages[node] = zero - sum(
            sign * branch_drops[branch.comp.name] for branch, sign in path
        )

    if len(node_voltages) < len(circuit.nodes):
        missing = ", ".join(f"'{n}'" for n in circuit.nodes if n not in node_voltages)
        raise ValidationError(
            f"Mesh Analysis cannot find the voltage of node(s) {missing}, because only current "
            f"sources connect them to ground. Use Nodal Analysis instead."
        )

    # KVL consistency sanity check across the branches the walk did not use
    largest = max(abs(volts) for volts in node_voltages.values())
    for name, drop in branch_drops.items():
        comp = circuit.get_component(name)
        actual = node_voltages[comp.node1] - node_voltages[comp.node2]
        if abs(actual - drop) > 1e-6 * max(largest, abs(drop)):
            raise ValidationError(
                f"KVL inconsistency detected at '{name}'. "
                f"Check that your mesh loops form a valid basis for a planar circuit."
            )

    return {node: node_voltages[node] for node in circuit.nodes}
