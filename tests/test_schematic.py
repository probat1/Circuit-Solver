"""Tests for the circuit diagram.

The main test reads a drawing back: it follows the wires and dots of the SVG, works out
which component ends are joined, and checks that this is the same circuit as the netlist.
"""

import random
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from circuit_solver.cli import run_cli
from circuit_solver.models import Circuit
from circuit_solver.nodal import solve_nodal
from circuit_solver.parser import parse_netlist
from circuit_solver.schematic import SYMBOL, render_schematic

SVG = "{http://www.w3.org/2000/svg}"
Point = tuple[float, float]


def _inside(p: Point, a: Point, b: Point) -> bool:
    """Is p on the horizontal or vertical segment a-b, but not at one of its ends?"""
    (x, y), (x1, y1), (x2, y2) = p, a, b
    if p in (a, b):
        return False
    return (x == x1 == x2 and min(y1, y2) < y < max(y1, y2)) or (
        y == y1 == y2 and min(x1, x2) < x < max(x1, x2)
    )


def _read_drawing(svg: str) -> list[tuple[Point, Point]]:
    """Return the (node1 end, node2 end) of every symbol, each replaced by its wire's name."""
    drawing = ET.fromstring(svg).find(f"{SVG}g")
    wires, dots, ends = [], set(), []
    for item in drawing:
        if item.tag == f"{SVG}line":
            x1, y1, x2, y2 = (float(item.get(key)) for key in ("x1", "y1", "x2", "y2"))
            if (x1, y1) != (x2, y2):
                wires.append(((x1, y1), (x2, y2)))
        elif item.tag == f"{SVG}circle" and item.get("r") == "3":
            dots.add((float(item.get("cx")), float(item.get("cy"))))
        elif item.tag == f"{SVG}g" and item.get("class") != "ground":
            found = re.match(r"translate\((\S+) (\S+)\) rotate\((\d+)\)", item.get("transform"))
            x, y, angle = float(found[1]), float(found[2]), int(found[3])
            dx, dy = {0: (1, 0), 90: (0, 1), 180: (-1, 0), 270: (0, -1)}[angle]
            first = (round(x - SYMBOL * dx, 1), round(y - SYMBOL * dy, 1))
            second = (round(x + SYMBOL * dx, 1), round(y + SYMBOL * dy, 1))
            ends.append((first, second))

    parent: dict[Point, Point] = {}

    def find(p: Point) -> Point:
        parent.setdefault(p, p)
        while parent[p] != p:
            p = parent[p]
        return p

    # Segments join at shared ends, and at dots. A wire that touches the middle of another
    # one without a dot would be unclear to a reader, so that is an error.
    for a, b in wires:
        parent[find(a)] = find(b)
        for p in dots:
            if _inside(p, a, b):
                parent[find(p)] = find(a)
    corners = {p for wire in wires for p in wire} | {p for pair in ends for p in pair}
    for p in corners - dots:
        assert not any(_inside(p, a, b) for a, b in wires), f"unmarked junction at {p}"
    return [(find(first), find(second)) for first, second in ends]


def _check_drawing(circuit: Circuit, svg: str) -> None:
    ends = _read_drawing(svg)
    assert len(ends) == len(circuit.components)
    # Symbols and their name labels are drawn in the same order
    names = re.findall(r'font-weight="600">([A-Z]\w*)<', svg)
    assert sorted(names) == sorted(comp.name for comp in circuit.components)
    wire_of_node: dict[str, Point] = {}
    for name, (first, second) in zip(names, ends):
        comp = circuit.get_component(name)
        for node, wire in ((comp.node1, first), (comp.node2, second)):
            assert wire_of_node.setdefault(node, wire) == wire, f"{name} is on the wrong wire"
    assert len(set(wire_of_node.values())) == len(circuit.nodes), "two nodes are joined"


def _random_netlist(rng: random.Random) -> str:
    """A random connected resistor network with one source."""
    nodes = rng.randint(1, 8)
    pairs = [(rng.randrange(n), n) for n in range(1, nodes + 1)]
    pairs += [tuple(rng.sample(range(nodes + 1), 2)) for _ in range(rng.randint(0, 8))]
    lines = [f"R{i} {a} {b} {rng.randint(1, 99)}k" for i, (a, b) in enumerate(pairs, start=1)]
    return "\n".join([f"V1 {rng.randint(1, nodes)} 0 5", *lines])


@pytest.mark.parametrize("seed", range(150))
def test_random_drawings_show_the_same_circuit_as_the_netlist(seed: int) -> None:
    circuit = parse_netlist(_random_netlist(random.Random(seed)))
    _check_drawing(circuit, render_schematic(circuit, solve_nodal(circuit)))


def test_example_drawings_show_the_same_circuit_as_the_netlist() -> None:
    for path in sorted((Path(__file__).parents[1] / "examples").glob("*.cir")):
        circuit = parse_netlist(path.read_text(encoding="utf-8"))
        _check_drawing(circuit, render_schematic(circuit))


def test_polarity_follows_the_node_order() -> None:
    """The + sign must be on the node1 side of a voltage source."""

    def plus_is_above_minus(netlist: str) -> bool:
        svg = render_schematic(parse_netlist(netlist))
        lines = re.findall(r'<line x1="\S+" y1="(\S+)" x2="\S+" y2="(\S+)"/>', svg)
        short = [(float(a), float(b)) for a, b in lines]
        upright = next(a + b for a, b in short if abs(a - b) == 7.0)  # the | of the + sign
        middle = 26 + 28 + 75  # halfway between the node wire and ground
        return upright / 2 < middle

    assert plus_is_above_minus("V1 1 0 5\nR1 1 0 1")
    assert not plus_is_above_minus("V1 0 1 5\nR1 1 0 1")


def test_labels_are_escaped_and_show_values_and_voltages() -> None:
    circuit = parse_netlist("V1 a<b 0 10\nR1 a<b x&y 1k\nR2 x&y 0 1k\nE1 z 0 x&y 0 3\nR3 z 0 1")
    svg = render_schematic(circuit, solve_nodal(circuit))
    texts = [element.text for element in ET.fromstring(svg).iter() if element.text]
    assert {"a<b: 10 V", "x&y: 5 V", "1 k\u03a9", "3\u00b7V(x&y)"} <= set(texts)


def test_all_component_kinds_can_be_drawn() -> None:
    circuit = parse_netlist(
        "V1 1 0 AC 5\nR1 1 2 1k\nC1 2 0 1u\nL1 2 3 1m\nI1 0 3 AC 1m\nE1 4 0 0 2 2\n"
        "G1 4 5 1 2 1m\nR2 4 5 1k\nF1 5 0 V1 3\nH1 6 5 V1 50\nR3 6 0 1k\n.AC 50"
    )
    svg = render_schematic(circuit)
    _check_drawing(circuit, svg)
    for text in ("2\u00b7V(0,2)", "0.001\u00b7V(1,2)", "3\u00b7I(V1)", "50\u00b7I(V1)"):
        assert text in svg


def test_dark_drawing_only_changes_the_colors() -> None:
    circuit = parse_netlist("V1 1 0 5\nR1 1 2 1k\nR2 1 0 1k")
    light, dark = render_schematic(circuit), render_schematic(circuit, dark=True)
    assert "#ffffff" in light and "#ffffff" not in dark
    assert re.sub("#[0-9a-f]{6}", "", light) == re.sub("#[0-9a-f]{6}", "", dark)


def test_cli_saves_the_diagram(tmp_path: Path, capsys) -> None:
    netlist = tmp_path / "divider.cir"
    netlist.write_text("V1 1 0 12\nR1 1 2 2k\nR2 2 0 4k\n")
    target = tmp_path / "out" / "divider.svg"
    assert run_cli([str(netlist), "--diagram", str(target)]) == 0
    assert "2: 8 V" in target.read_text(encoding="utf-8")
    assert "Saved diagram to" in capsys.readouterr().out
