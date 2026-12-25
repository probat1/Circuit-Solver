"""SPICE-style netlist parser and upfront circuit validator."""

import cmath
from collections import deque
import math

from circuit_solver.branches import build_branches
from circuit_solver.errors import ParseError, ValidationError
from circuit_solver.models import Circuit, Component, Sweep
from circuit_solver.units import format_with_unit, parse_value

VALUE_UNITS = {"R": "Ohm", "C": "F", "L": "H", "V": "V", "I": "A"}
PASSIVE_NAMES = {"R": "Resistor", "C": "Capacitor", "L": "Inductor"}
IGNORED_DIRECTIVES = {".OP", ".TITLE", ".OPTIONS"}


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


def _parse_source(tokens: list[str], unit: str) -> tuple[float, complex | None]:
    """Parse what follows the nodes of a V or I source.

    Accepts '10', 'DC 10', 'AC 10 30' (magnitude and phase in degrees), or 'DC 5 AC 10 30'.
    Returns (dc_value, ac_phasor), where ac_phasor is None if no AC value was given.
    """
    rest = list(tokens)
    dc_value = 0.0
    if rest and rest[0].upper() != "AC":
        if rest[0].upper() == "DC":
            rest.pop(0)
        if not rest:
            raise ValueError("'DC' must be followed by a value, for example 'DC 10'.")
        dc_value = parse_value(rest.pop(0), unit)
    if not rest:
        return dc_value, None

    if rest[0].upper() != "AC" or not 2 <= len(rest) <= 3:
        raise ValueError(
            f"Cannot read '{' '.join(tokens)}'. Write a source value as '10', 'DC 10', "
            f"or 'AC 10 30' (magnitude, then phase in degrees)."
        )
    magnitude = parse_value(rest[1], unit)
    degrees = parse_value(rest[2]) if len(rest) == 3 else 0.0
    return dc_value, cmath.rect(magnitude, math.radians(degrees))


def _parse_ac_line(tokens: list[str], line_number: int) -> float | Sweep:
    """Parse one frequency ('.AC 50') or a sweep ('.AC DEC 20 10 100k')."""
    args = tokens[1:]
    is_sweep = len(args) == 4 and args[0].upper() in ("LIN", "DEC", "OCT")
    if len(args) != 1 and not is_sweep:
        raise ParseError(
            "Write one frequency, for example '.AC 50', or a sweep, for example "
            "'.AC DEC 20 10 100k' (20 points per decade from 10 Hz to 100 kHz).",
            line_number=line_number,
        )
    try:
        frequencies = [parse_value(arg, "Hz") for arg in (args[2:] if is_sweep else args)]
    except ValueError as exc:
        raise ParseError(str(exc), line_number=line_number) from exc
    if min(frequencies) <= 0.0:
        raise ParseError(
            "The AC frequency must be greater than zero. Remove the .AC line for DC analysis.",
            line_number=line_number,
        )
    if len(set(frequencies)) == 1:
        return frequencies[0]

    if frequencies[0] > frequencies[1]:
        raise ParseError(
            "The sweep must go from the lower frequency to the higher one.",
            line_number=line_number,
        )
    if not (args[1].isascii() and args[1].isdigit()) or int(args[1]) < 1:
        raise ParseError(
            f"The number of points in a sweep must be a whole number of 1 or more, "
            f"but got '{args[1]}'.",
            line_number=line_number,
        )
    return Sweep(args[0].upper(), int(args[1]), frequencies[0], frequencies[1])


def parse_netlist(text: str) -> Circuit:
    """Parse a SPICE-style netlist string into a validated Circuit object.

    Supported lines:
      - R, C, L:  <Name> <Node1> <Node2> <Value>            R1 1 2 2k
      - V, I:     <Name> <Node1> <Node2> [DC] <Value>       V1 1 0 DC 10
                  <Name> <Node1> <Node2> AC <Mag> [<Phase>] V1 1 0 AC 10 30
      - E, G:     <Name> <Node1> <Node2> <Ctrl+> <Ctrl-> <Gain>
      - F, H:     <Name> <Node1> <Node2> <VSource> <Gain>
      - .AC <Frequency>: switch from DC to AC (phasor) analysis
      - .AC DEC|OCT|LIN <Points> <Start> <Stop>: frequency range for a Bode plot
      - .MESH <Comp1> <Comp2> ...: optional mesh loop
      - .END: ignore everything after this line
      - Comments starting with '*', '#', or ';' and blank lines are ignored.

    Component and node names are case-insensitive, as in SPICE: 'In' and 'in' are the
    same node, shown with whichever spelling appears first.
    """
    components: list[Component] = []
    mesh_loops: list[list[str]] = []
    frequency: float | None = None
    sweep: Sweep | None = None
    seen_names: dict[str, int] = {}  # UPPERCASE name -> line number
    node_spelling: dict[str, str] = {}  # UPPERCASE node -> first spelling seen

    lines = text.splitlines()
    for index, raw_line in enumerate(lines, start=1):
        clean_line = _strip_comments(raw_line)
        if not clean_line:
            continue

        tokens = clean_line.split()
        first_upper = tokens[0].upper()

        if first_upper == ".END":
            break
        if first_upper in IGNORED_DIRECTIVES:
            continue
        if first_upper == ".AC":
            parsed = _parse_ac_line(tokens, index)
            if isinstance(parsed, Sweep):
                sweep = parsed
            else:
                frequency = parsed
            continue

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

        if kind == ".":
            raise ParseError(
                f"Unsupported directive '{name}'. Only .AC, .MESH, .OP and .END are supported.",
                line_number=index,
            )
        if kind not in "RCLVIEGFH":
            raise ParseError(
                f"Unsupported component '{name}'. Only resistors (R), capacitors (C), "
                f"inductors (L), independent sources (V, I), and controlled sources "
                f"(E, G, F, H) are supported.",
                line_number=index,
            )

        # Number of fields: exactly 6 for E/G, 5 for F/H, 4 for R/C/L, and 4 or more for V/I
        needed, layout = 4, "<Name> <Node1> <Node2> <Value>"
        if kind in "EG":
            needed, layout = 6, "<Name> <Node1> <Node2> <Ctrl+> <Ctrl-> <Gain>"
        elif kind in "FH":
            needed, layout = 5, "<Name> <Node1> <Node2> <VSource> <Gain>"
        if len(tokens) < needed or (len(tokens) > needed and kind not in "VI"):
            raise ParseError(
                f"Expected {needed} fields ({layout}), "
                f"but found {len(tokens)} in '{clean_line}'.",
                line_number=index,
            )

        upper_name = name.upper()
        if upper_name in seen_names:
            prev_line = seen_names[upper_name]
            raise ParseError(
                f"Duplicate component name '{name}' (already defined on line {prev_line}).",
                line_number=index,
            )
        seen_names[upper_name] = index

        raw_val = tokens[-1] if kind not in "VI" else " ".join(tokens[3:])
        ac_value: complex | None = None
        try:
            if kind in "VI":
                numeric_value, ac_value = _parse_source(tokens[3:], VALUE_UNITS[kind])
            else:
                numeric_value = parse_value(raw_val, VALUE_UNITS.get(kind, ""))
        except ValueError as exc:
            raise ParseError(
                f"Component '{name}': {exc}",
                line_number=index,
            ) from exc

        if kind in PASSIVE_NAMES and (
            numeric_value <= 0.0 or not math.isfinite(1.0 / numeric_value)
        ):
            quantity = {"R": "resistance", "C": "capacitance", "L": "inductance"}[kind]
            raise ValidationError(
                f"Line {index}: {PASSIVE_NAMES[kind]} '{name}' has invalid {quantity} {raw_val}. "
                f"{quantity.capitalize()} must be strictly greater than zero."
            )

        node1 = node_spelling.setdefault(tokens[1].upper(), tokens[1])
        node2 = node_spelling.setdefault(tokens[2].upper(), tokens[2])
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

        components.append(
            Component(
                name=name,
                kind=kind,
                node1=node1,
                node2=node2,
                value=numeric_value,
                raw_value=raw_val,
                line_number=index,
                ac_value=ac_value,
                control=tuple(tokens[3:-1]) if kind in "EGFH" else (),
            )
        )

    if not components:
        raise ParseError("Netlist is empty. Add at least one circuit component.")

    if frequency is None and sweep is not None:
        frequency = sweep.middle

    circuit = Circuit(
        components=components,
        nodes=_sort_node_names(set(node_spelling.values())),
        mesh_loops=mesh_loops,
        frequency=frequency,
        sweep=sweep,
    )
    _resolve_controls(circuit, node_spelling)
    _check_ac_values(circuit)
    validate_circuit(circuit)
    return circuit


def _resolve_controls(circuit: Circuit, node_spelling: dict[str, str]) -> None:
    """Check what each controlled source refers to, and use the spelling shown elsewhere."""
    for comp in circuit.components:
        if comp.kind in "EG":
            for node in comp.control:
                if node.upper() not in node_spelling:
                    raise ValidationError(
                        f"Line {comp.line_number}: '{comp.name}' is controlled by node "
                        f"'{node}', but no component is connected to that node."
                    )
            comp.control = tuple(node_spelling[node.upper()] for node in comp.control)
            if comp.control[0] == comp.control[1]:
                raise ValidationError(
                    f"Line {comp.line_number}: '{comp.name}' is controlled by the voltage "
                    f"between node '{comp.control[0]}' and itself, which is always 0 V."
                )
        elif comp.kind in "FH":
            source = circuit.get_component(comp.control[0])
            if source is None or source.kind != "V":
                raise ValidationError(
                    f"Line {comp.line_number}: '{comp.name}' must be controlled by the current "
                    f"of a voltage source (V), but '{comp.control[0]}' is not one. To sense the "
                    f"current in another branch, add a 0 V source in series with it."
                )
            comp.control = (source.name,)


def _check_ac_values(circuit: Circuit) -> None:
    """Catch netlists that mix up AC sources and DC analysis."""
    sources = [comp for comp in circuit.components if comp.kind in "VI"]
    if circuit.frequency is None:
        for comp in sources:
            if comp.ac_value is not None and comp.raw_value.upper().startswith("AC"):
                raise ValidationError(
                    f"Line {comp.line_number}: '{comp.name}' has an AC value, but the netlist "
                    f"has no frequency. Add a line such as '.AC 50'."
                )
    elif sources and all(comp.ac_value is None for comp in sources):
        raise ValidationError(
            "AC analysis needs at least one source with an AC value, "
            "for example 'V1 1 0 AC 10' or 'V1 1 0 AC 10 30'."
        )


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
    v_adjacency: dict[str, list[tuple[str, float | complex]]],
) -> float | complex | None:
    """Find V(target_node) - V(start_node) along existing voltage sources using BFS.

    Returns None if target_node is not yet connected to start_node via voltage sources.
    """
    potentials: dict[str, float | complex] = {start_node: 0.0}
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
    # A current source (or a capacitor at DC) does not fix a voltage, so also keep a map
    # of only the branches that do.
    branches = build_branches(circuit)
    all_adj: dict[str, list[str]] = {n: [] for n in circuit.nodes}
    fixed_adj: dict[str, list[str]] = {n: [] for n in circuit.nodes}

    for branch in branches:
        comp = branch.comp
        all_adj[comp.node1].append(comp.node2)
        all_adj[comp.node2].append(comp.node1)
        if branch.law != "I":
            fixed_adj[comp.node1].append(comp.node2)
            fixed_adj[comp.node2].append(comp.node1)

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
    # A controlled source has no fixed value, so it is marked as 'not a number'.
    v_adj: dict[str, list[tuple[str, float | complex]]] = {n: [] for n in circuit.nodes}
    for branch in branches:
        comp = branch.comp
        if branch.law != "V":
            continue
        value = math.nan if comp.control else branch.value
        existing_diff = _find_voltage_difference(comp.node2, comp.node1, v_adj)
        if existing_diff is not None:
            hint = " (an inductor is a short circuit at DC)" if comp.kind == "L" else ""
            difference = abs(existing_diff - value)
            if math.isnan(difference):
                continue  # a controlled source can make this solvable, so let the solver decide
            if difference > 1e-9:
                raise ValidationError(
                    f"Conflicting voltage sources: '{comp.name}' (line {comp.line_number}) "
                    f"requires V({comp.node1}) - V({comp.node2}) = "
                    f"{format_with_unit(value, 'V')}{hint}, "
                    f"which contradicts another voltage source path requiring "
                    f"{format_with_unit(existing_diff, 'V')} (violates KVL)."
                )
            raise ValidationError(
                f"Conflicting / parallel ideal voltage sources: '{comp.name}' "
                f"(line {comp.line_number}) forms a loop of ideal voltage sources with "
                f"the same voltage ({format_with_unit(value, 'V')}){hint}, so individual "
                f"source currents cannot be uniquely determined."
            )
        v_adj[comp.node2].append((comp.node1, value))
        v_adj[comp.node1].append((comp.node2, -value))

    # 4. Check that every node has a voltage/resistive reference path to ground.
    # Nodes connected ONLY through ideal current sources have floating voltage. A controlled
    # current source can still fix a node's voltage (it may act like a resistor), so those
    # circuits are left for the solver to decide.
    reachable = _bfs_reachable("0", fixed_adj)
    floating = [n for n in circuit.nodes if n not in reachable]
    has_controlled = any(
        branch.law == "I"
        and branch.comp.control
        and (branch.comp.node1 in floating or branch.comp.node2 in floating)
        for branch in branches
    )
    if floating and not has_controlled:
        joined = ", ".join(f"'{n}'" for n in floating)
        raise ValidationError(
            f"Floating node(s) detected: node(s) {joined} are connected only via "
            f"ideal current sources (or capacitors, which are open at DC) with no resistor "
            f"or voltage source path to ground, so their node voltages cannot be uniquely "
            f"determined."
        )
