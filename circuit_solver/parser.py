"""SPICE-style DC netlist parser and upfront circuit validator."""

from collections import deque

from circuit_solver.errors import ParseError, ValidationError
from circuit_solver.models import Circuit, Component
from circuit_solver.units import parse_value

SUPPORTED_TYPES = {"R", "V", "I"}


def _sort_node_names(node_set: set[str]) -> list[str]:
    """Sort node names nicely: '0' first, then integer nodes numerically, then strings."""

    def sort_key(node: str) -> tuple[int, int, str]:
        if node == "0":
            return (0, 0, "")
        if node.isdigit():
            return (1, int(node), "")
        return (2, 0, node)

    return sorted(node_set, key=sort_key)


def _strip_comments(line: str) -> str:
    """Remove full-line '*' comments and inline '#' or ';' comments."""
    stripped = line.strip()
    if not stripped or stripped.startswith("*"):
        return ""
    for marker in ("#", ";"):
        if marker in stripped:
            stripped = stripped.split(marker, 1)[0].strip()
    return stripped


def parse_netlist(text: str) -> Circuit:
    """Parse a SPICE-style netlist string into a validated Circuit object.

    Supported lines:
      - Component: <Name> <Node1> <Node2> <Value>
          Example: R1 1 2 2k
                   V1 1 0 10
                   I1 0 2 1m
      - Optional mesh loop directive: .MESH <Comp1> <Comp2> ...
      - Comments starting with '*', '#', or ';' and blank lines are ignored.

    Component and node names are case-insensitive, as in SPICE: 'In' and 'in' are the
    same node, shown with whichever spelling appears first.
    """
    components: list[Component] = []
    mesh_loops: list[list[str]] = []
    seen_names: dict[str, int] = {}  # UPPERCASE name -> line number
    node_spelling: dict[str, str] = {}  # UPPERCASE node -> first spelling seen

    lines = text.splitlines()
    for index, raw_line in enumerate(lines, start=1):
        clean_line = _strip_comments(raw_line)
        if not clean_line:
            continue

        tokens = clean_line.split()
        first_upper = tokens[0].upper()

        # Optional .MESH or LOOP line for specifying mesh loops inside a netlist file
        if first_upper in (".MESH", "MESH", "LOOP"):
            loop_items = [tok.rstrip(",") for tok in tokens[1:] if tok.rstrip(",")]
            if len(loop_items) < 2:
                raise ParseError(
                    "A .MESH loop directive must list at least 2 component names.",
                    line_number=index,
                )
            mesh_loops.append(loop_items)
            continue

        name = tokens[0]
        kind = name[0].upper()

        if kind not in SUPPORTED_TYPES:
            raise ParseError(
                f"Unsupported component '{name}'. Only DC resistors (R), "
                f"independent voltage sources (V), and independent current sources (I) "
                f"are supported.",
                line_number=index,
            )

        if len(tokens) != 4:
            raise ParseError(
                f"Expected 4 fields (<Name> <Node1> <Node2> <Value>), "
                f"but found {len(tokens)} in '{clean_line}'.",
                line_number=index,
            )

        _, node1, node2, raw_val = tokens
        node1 = node_spelling.setdefault(node1.upper(), node1)
        node2 = node_spelling.setdefault(node2.upper(), node2)
        upper_name = name.upper()
        if upper_name in seen_names:
            prev_line = seen_names[upper_name]
            raise ParseError(
                f"Duplicate component name '{name}' (already defined on line {prev_line}).",
                line_number=index,
            )
        seen_names[upper_name] = index

        try:
            numeric_value = parse_value(raw_val)
        except ValueError as exc:
            raise ParseError(
                f"Component '{name}': {exc}",
                line_number=index,
            ) from exc

        if kind == "R" and numeric_value <= 0.0:
            raise ValidationError(
                f"Line {index}: Resistor '{name}' has invalid resistance {raw_val} "
                f"({numeric_value} Ohm). Resistance must be strictly greater than zero."
            )

        if node1 == node2:
            if kind == "V" and abs(numeric_value) > 1e-12:
                raise ValidationError(
                    f"Line {index}: Conflicting voltage source '{name}' connects node "
                    f"'{node1}' to itself with a non-zero voltage ({numeric_value} V)."
                )
            raise ValidationError(
                f"Line {index}: Component '{name}' has both terminals connected to "
                f"the same node ('{node1}')."
            )

        comp = Component(
            name=name,
            kind=kind,
            node1=node1,
            node2=node2,
            value=numeric_value,
            raw_value=raw_val,
            line_number=index,
        )
        components.append(comp)

    if not components:
        raise ParseError("Netlist is empty. Add at least one circuit component.")

    sorted_nodes = _sort_node_names(set(node_spelling.values()))
    circuit = Circuit(components=components, nodes=sorted_nodes, mesh_loops=mesh_loops)
    validate_circuit(circuit)
    return circuit


def _bfs_reachable(start: str, adjacency: dict[str, list[str]]) -> set[str]:
    """Return all nodes reachable from `start` using Breadth-First Search (BFS)."""
    visited: set[str] = {start}
    queue: deque[str] = deque([start])
    while queue:
        current = queue.popleft()
        for neighbor in adjacency.get(current, []):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)
    return visited


def _find_voltage_difference(
    start_node: str,
    target_node: str,
    v_adjacency: dict[str, list[tuple[str, float]]],
) -> float | None:
    """Find V(target_node) - V(start_node) along existing voltage sources using BFS.

    Returns None if target_node is not yet connected to start_node via voltage sources.
    """
    potentials: dict[str, float] = {start_node: 0.0}
    queue: deque[str] = deque([start_node])
    while queue:
        curr = queue.popleft()
        if curr == target_node:
            return potentials[curr]
        for neighbor, delta_v in v_adjacency.get(curr, []):
            if neighbor not in potentials:
                potentials[neighbor] = potentials[curr] + delta_v
                queue.append(neighbor)
    return None


def validate_circuit(circuit: Circuit) -> None:
    """Check physical rules: ground exists, no conflicting V loops, no floating nodes."""
    # 1. Check that ground node '0' is present.
    if "0" not in circuit.nodes:
        raise ValidationError(
            "Missing ground node: every circuit must include node '0' as the "
            "0 V ground reference."
        )

    # 2. Check full graph connectivity (no completely disconnected subcircuits).
    all_adj: dict[str, list[str]] = {n: [] for n in circuit.nodes}
    rv_adj: dict[str, list[str]] = {n: [] for n in circuit.nodes}

    for comp in circuit.components:
        all_adj[comp.node1].append(comp.node2)
        all_adj[comp.node2].append(comp.node1)
        if comp.kind in ("R", "V"):
            rv_adj[comp.node1].append(comp.node2)
            rv_adj[comp.node2].append(comp.node1)

    reachable_all = _bfs_reachable("0", all_adj)
    disconnected = [n for n in circuit.nodes if n not in reachable_all]
    if disconnected:
        joined = ", ".join(f"'{n}'" for n in disconnected)
        raise ValidationError(
            f"Floating node(s) detected: node(s) {joined} have no electrical path "
            f"to ground (node '0')."
        )

    # 3. Check voltage source loops for KVL conflicts or parallel ideal voltage sources.
    # For V source (node1='+', node2='-'): V(node1) - V(node2) = value,
    # so walking from node2 to node1 increases potential by +value.
    v_adj: dict[str, list[tuple[str, float]]] = {n: [] for n in circuit.nodes}
    for comp in circuit.components:
        if comp.kind != "V":
            continue
        existing_diff = _find_voltage_difference(comp.node2, comp.node1, v_adj)
        if existing_diff is not None:
            if abs(existing_diff - comp.value) > 1e-9:
                raise ValidationError(
                    f"Conflicting voltage sources: '{comp.name}' (line {comp.line_number}) "
                    f"requires V({comp.node1}) - V({comp.node2}) = {comp.value:g} V, "
                    f"which contradicts another voltage source path requiring "
                    f"{existing_diff:g} V (violates KVL)."
                )
            raise ValidationError(
                f"Conflicting / parallel ideal voltage sources: '{comp.name}' "
                f"(line {comp.line_number}) forms a loop of ideal voltage sources with "
                f"the same voltage ({comp.value:g} V), so individual source currents "
                f"cannot be uniquely determined."
            )
        v_adj[comp.node2].append((comp.node1, comp.value))
        v_adj[comp.node1].append((comp.node2, -comp.value))

    # 4. Check that every node has a voltage/resistive reference path to ground.
    # Nodes connected ONLY through ideal current sources have floating voltage.
    reachable_rv = _bfs_reachable("0", rv_adj)
    floating_voltage_nodes = [n for n in circuit.nodes if n not in reachable_rv]
    if floating_voltage_nodes:
        joined = ", ".join(f"'{n}'" for n in floating_voltage_nodes)
        raise ValidationError(
            f"Floating node(s) detected: node(s) {joined} are connected only via "
            f"ideal current sources with no resistor or voltage source path to ground, "
            f"so their node voltages cannot be uniquely determined."
        )
