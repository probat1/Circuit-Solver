"""Draw a circuit as an SVG schematic, laid out the way textbooks do.

Layout (Viva summary):
  - Ground is a wire along the bottom. Every other node is a wire along the top.
  - A component from a node to ground hangs down from its node.
  - A component between two neighbouring nodes sits in the gap between them.
  - Every other component arches over the top, on its own level.
  - The left-to-right order of the nodes is chosen so that as few wires cross as possible.
  - Wires join only where there is a dot. Wires that cross without a dot do not touch.
"""

from dataclasses import dataclass, field
from xml.sax.saxutils import escape

from circuit_solver.models import Circuit, Component, SolutionResult
from circuit_solver.units import format_with_unit

INK = "#191919"
MUTED = "#666666"
ACCENT = "#1b64be"
SURFACE = "#ffffff"
DARK_COLORS = {INK: "#efefef", MUTED: "#a8b0ba", ACCENT: "#6aabf1", SURFACE: "#1c222b"}

MARGIN = 28
LEVEL_HEIGHT = 64  # vertical distance between arches
DROP = 150  # distance from the node wires down to ground
SYMBOL = 30  # half the length of a component symbol, with its leads
CHAR_WIDTH = 7.4  # approximate width of one 13 px character


@dataclass
class _Arch:
    """A component between two non-ground nodes; left and right are node positions."""

    comp: Component
    left: int
    right: int
    level: int = 0  # 0 = in the gap between two neighbours
    left_x: float = 0.0
    right_x: float = 0.0


@dataclass
class _Node:
    """The horizontal wire of one node, and the places where something joins it."""

    name: str
    label: str
    start: float = 0.0
    joins: list[float] = field(default_factory=list)


def _text_width(text: str) -> float:
    return len(text) * CHAR_WIDTH


def component_value(circuit: Circuit, comp: Component) -> str:
    """Write a component's value the way it is written next to a symbol."""
    if comp.control:
        nodes = [node for node in comp.control if node != "0"]
        if comp.control[0] == "0":  # V(0) - V(n) = -V(n)
            nodes = list(comp.control)
        letter = "V" if comp.kind in "EG" else "I"
        control = f"{letter}({','.join(nodes)})"
        return f"{comp.value:g}\u00b7{control}"
    if comp.kind in ("V", "I"):
        value = comp.value if circuit.frequency is None else (comp.ac_value or 0j)
        return format_with_unit(value, "V" if comp.kind == "V" else "A")
    return format_with_unit(comp.value, {"R": "\u03a9", "C": "F", "L": "H"}[comp.kind])


def _order_nodes(circuit: Circuit) -> list[str]:
    """Order the nodes from left to right with few crossings and short arches."""
    pairs = [
        (comp.node1, comp.node2)
        for comp in circuit.components
        if "0" not in (comp.node1, comp.node2)
    ]
    pairs = list(dict.fromkeys(tuple(sorted(pair)) for pair in pairs))

    def cost(order: list[str]) -> int:
        place = {node: idx for idx, node in enumerate(order)}
        spans = [tuple(sorted((place[a], place[b]))) for a, b in pairs]
        crossings = sum(
            1
            for i, (a, b) in enumerate(spans)
            for c, d in spans[i + 1 :]
            if a < c < b < d or c < a < d < b
        )
        return 10 * crossings + sum(b - a for a, b in spans)

    # Start from the order used in the netlist, then move one node at a time while it helps
    order = [
        node
        for node in dict.fromkeys(n for c in circuit.components for n in (c.node1, c.node2))
        if node != "0"
    ]
    best = cost(order)
    tries_left = 3000
    improved = True
    while improved and tries_left > 0:
        improved = False
        for node in list(order):
            rest = [n for n in order if n != node]
            for position in range(len(order)):
                candidate = rest[:position] + [node] + rest[position:]
                tries_left -= 1
                new_cost = cost(candidate)
                if new_cost < best:
                    best, order, improved = new_cost, candidate, True
            if tries_left <= 0:
                break
    return order


def _assign_levels(arches: list[_Arch]) -> None:
    """Put neighbours in the gap between them, and stack all other arches without overlap."""
    gaps_used: set[int] = set()
    placed: list[_Arch] = []
    for arch in sorted(arches, key=lambda a: (a.right - a.left, a.left)):
        if arch.right - arch.left == 1 and arch.left not in gaps_used:
            gaps_used.add(arch.left)
            continue
        below = [p.level for p in placed if p.left < arch.right and arch.left < p.right]
        arch.level = 1 + max(below, default=0)
        placed.append(arch)


def _line(x1: float, y1: float, x2: float, y2: float) -> str:
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}"/>'


def _text(x: float, y: float, text: str, anchor: str = "start", style: str = "") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" {style}>{escape(text)}</text>'
    )


def _symbol(comp: Component, x: float, y: float, angle: int) -> str:
    """Draw a component centered at (x, y). At angle 0, node1 is left and node2 is right."""
    lead = {"R": 21, "L": 20, "C": 4}.get(comp.kind, 16)
    parts = [_line(-SYMBOL, 0, -lead, 0), _line(lead, 0, SYMBOL, 0)]
    upright = ""  # drawn without rotation, so + and - always read normally
    if comp.kind == "R":
        parts.append('<path d="M-21 0 l3.5 -8 l7 16 l7 -16 l7 16 l7 -16 l7 16 l3.5 -8"/>')
    elif comp.kind == "L":
        parts.append('<path d="M-20 0 a5 6 0 0 1 10 0 a5 6 0 0 1 10 0 a5 6 0 0 1 10 0 a5 6 0 0 1 10 0"/>')
    elif comp.kind == "C":
        parts += [_line(-4, -12, -4, 12), _line(4, -12, 4, 12)]
    else:
        if comp.control:  # controlled sources are drawn as a diamond
            parts.append('<path d="M-16 0 L0 -16 L16 0 L0 16 Z"/>')
        else:
            parts.append('<circle cx="0" cy="0" r="16"/>')
        if comp.kind in "IGF":  # current source: arrow from node1 to node2
            parts.append('<path d="M-9 0 H8 M2 -5 L8 0 L2 5"/>')
        else:  # voltage source: + at node1, - at node2
            dx, dy = {0: (-7, 0), 90: (0, -7), 180: (7, 0), 270: (0, 7)}[angle]
            upright = (
                _line(x + dx - 3.5, y + dy, x + dx + 3.5, y + dy)
                + _line(x + dx, y + dy - 3.5, x + dx, y + dy + 3.5)
                + _line(x - dx - 3.5, y - dy, x - dx + 3.5, y - dy)
            )
    return f'<g transform="translate({x:.1f} {y:.1f}) rotate({angle})">{"".join(parts)}</g>{upright}'


def _clear_center(arch: _Arch, arches: list[_Arch]) -> float:
    """Find the middle of the widest stretch of an arch that no other wire passes through."""
    blocked = [
        x
        for other in arches
        if other.level > arch.level
        for x in (other.left_x, other.right_x)
        if arch.left_x < x < arch.right_x
    ]
    edges = sorted([arch.left_x, *blocked, arch.right_x])
    width, left = max((b - a, a) for a, b in zip(edges, edges[1:]))
    return left + width / 2


def render_schematic(
    circuit: Circuit, result: SolutionResult | None = None, dark: bool = False
) -> str:
    """Return an SVG drawing of the circuit, with node voltages if a result is given."""
    order = _order_nodes(circuit)
    place = {name: idx for idx, name in enumerate(order)}
    nodes = []
    for name in order:
        label = name
        if result is not None:
            label += f": {format_with_unit(result.node_voltages[name], 'V')}"
        nodes.append(_Node(name, label))

    arches: list[_Arch] = []
    hanging: dict[str, list[Component]] = {name: [] for name in order}
    for comp in circuit.components:
        if comp.node1 == "0":
            hanging[comp.node2].append(comp)
        elif comp.node2 == "0":
            hanging[comp.node1].append(comp)
        else:
            left, right = sorted((place[comp.node1], place[comp.node2]))
            arches.append(_Arch(comp, left, right))
    _assign_levels(arches)

    values = {comp.name: component_value(circuit, comp) for comp in circuit.components}
    node_y = MARGIN + 26 + LEVEL_HEIGHT * max((a.level for a in arches), default=0)
    ground_y = node_y + DROP
    wires: list[str] = []
    symbols: list[str] = []
    labels: list[str] = []
    dots: list[tuple[float, float]] = []

    # 1. Walk from left to right, giving every connection its own x position
    cursor = float(MARGIN)
    ground_joins: list[float] = []
    for idx, node in enumerate(nodes):
        node.start = cursor
        gap_left = any(a.level == 0 and a.right == idx for a in arches)
        gap_right = next((a for a in arches if a.level == 0 and a.left == idx), None)

        # Hanging components, each with room for its label on the right
        below = cursor + 20
        for comp in hanging[node.name]:
            node.joins.append(below)
            ground_joins.append(below)
            middle = (node_y + ground_y) / 2
            symbols.append(_symbol(comp, below, middle, 90 if comp.node2 == "0" else 270))
            wires += [
                _line(below, node_y, below, middle - SYMBOL),
                _line(below, middle + SYMBOL, below, ground_y),
            ]
            labels.append(_text(below + 23, middle - 3, comp.name, style='font-weight="600"'))
            labels.append(_text(below + 23, middle + 14, values[comp.name], style=f'fill="{MUTED}"'))
            text = max(_text_width(comp.name), _text_width(values[comp.name]))
            below += 23 + text + 34
        below_end = below - 34 if hanging[node.name] else cursor + 20

        # Arches: those going left come first (inner ones first), then those going right
        # (outer ones first), so arches that share this node never cross each other
        above = cursor + _text_width(node.label) + 18
        going_left = sorted((a for a in arches if a.level and a.right == idx), key=lambda a: a.level)
        going_right = sorted((a for a in arches if a.level and a.left == idx), key=lambda a: -a.level)
        for arch in going_left:
            arch.right_x = above
            node.joins.append(above)
            above += 16
        for arch in going_right:
            arch.left_x = above
            node.joins.append(above)
            above += 16

        # The wire itself reaches from its first connection to its last
        wire_end = max(node.joins, default=node.start)
        block_end = max(below_end, above - 16, wire_end)
        if gap_left:
            node.joins.append(node.start)
        if gap_right is not None:
            wire_end = block_end
            node.joins.append(wire_end)
            gap_right.left_x = wire_end
        wire_start = min([*node.joins, wire_end])
        wires.append(_line(wire_start, node_y, wire_end, node_y))
        labels.append(
            _text(node.start, node_y - 9, node.label, style=f'fill="{ACCENT}" font-weight="600"')
        )
        inner = [x for x in node.joins if wire_start < x < wire_end]
        ends = [x for x in (wire_start, wire_end) if node.joins.count(x) > 1]
        dots += [(x, node_y) for x in {*inner, *ends}]
        if len(node.joins) == 1:  # a dead end: show it as an open terminal
            symbols.append(
                f'<circle cx="{node.joins[0]:.1f}" cy="{node_y:.1f}" r="3.5" fill="{SURFACE}"/>'
            )

        # Leave a gap that fits the component between this node and the next one
        neighbours = [a.comp for a in arches if a.left == idx and a.right == idx + 1]
        widths = [_text_width(f"{c.name}  {values[c.name]}") + 20 for c in neighbours]
        gap = max([*widths, 2 * SYMBOL + 30]) if neighbours else 40
        cursor = block_end + gap
        if gap_right is not None:
            gap_right.right_x = cursor
    right_edge = max([cursor - 40, MARGIN + 60])

    # 2. Draw the components between nodes
    for arch in arches:
        y = node_y - LEVEL_HEIGHT * arch.level
        middle = _clear_center(arch, arches) if arch.level else (arch.left_x + arch.right_x) / 2
        points_right = place[arch.comp.node1] == arch.left
        symbols.append(_symbol(arch.comp, middle, y, 0 if points_right else 180))
        wires += [
            _line(arch.left_x, y, middle - SYMBOL, y),
            _line(middle + SYMBOL, y, arch.right_x, y),
        ]
        if arch.level:
            wires += [
                _line(arch.left_x, node_y, arch.left_x, y),
                _line(arch.right_x, node_y, arch.right_x, y),
            ]
        height = 22 if arch.comp.kind in "VIEGFH" else 17
        labels.append(
            f'<text x="{middle:.1f}" y="{y - height:.1f}" text-anchor="middle">'
            f'<tspan font-weight="600">{escape(arch.comp.name)}</tspan>'
            f'<tspan dx="6" fill="{MUTED}">{escape(values[arch.comp.name])}</tspan></text>'
        )

    # 3. Draw the ground wire and its symbol
    if ground_joins:
        first, last = min(ground_joins), max(ground_joins)
        wires.append(_line(first, ground_y, last, ground_y))
        wires.append(_line(first, ground_y, first, ground_y + 12))
        bars = "".join(
            _line(first - half, ground_y + 12 + 5 * step, first + half, ground_y + 12 + 5 * step)
            for step, half in enumerate((12, 8, 4))
        )
        symbols.append(f'<g class="ground">{bars}</g>')
        labels.append(
            _text(first + 18, ground_y + 22, "0", style=f'fill="{ACCENT}" font-weight="600"')
        )
        dots += [(x, ground_y) for x in ground_joins if x < last]

    width, height = right_edge + MARGIN, ground_y + 22 + MARGIN
    dot_marks = "".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{INK}" stroke="none"/>'
        for x, y in sorted(dots)
    )
    names = ", ".join(comp.name for comp in circuit.components)
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
        f'viewBox="0 0 {width:.0f} {height:.0f}" role="img">'
        f"<title>Circuit diagram with {escape(names)}</title>"
        f'<rect width="100%" height="100%" rx="8" fill="{SURFACE}"/>'
        f'<g fill="none" stroke="{INK}" stroke-width="1.6" stroke-linecap="round" '
        f'stroke-linejoin="round">{"".join(wires)}{"".join(symbols)}{dot_marks}</g>'
        f'<g font-family="Segoe UI, Helvetica, Arial, sans-serif" font-size="13" fill="{INK}">'
        f'{"".join(labels)}</g></svg>'
    )
    if dark:  # names cannot contain these colors, because '#' starts a comment in a netlist
        for light_color, dark_color in DARK_COLORS.items():
            svg = svg.replace(light_color, dark_color)
    return svg
