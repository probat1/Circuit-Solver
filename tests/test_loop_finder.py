"""Tests for finding meshes automatically."""

from itertools import combinations

import pytest

from circuit_solver.errors import ValidationError
from circuit_solver.loop_finder import find_dead_ends, find_meshes
from circuit_solver.mesh import solve_mesh
from circuit_solver.nodal import solve_nodal
from circuit_solver.parser import parse_netlist

K5 = list(combinations("01234", 2))  # every node joined to every other: not planar
K33 = [(a, b) for a in "012" for b in "345"]  # the 'three utilities' puzzle: not planar


def _netlist(edges: list[tuple[str, str]]) -> str:
    lines = [f"R{i} {a} {b} {i + 1}" for i, (a, b) in enumerate(edges)]
    return "\n".join(["V1 9 0 10", "R99 9 1 1", *lines])


def test_meshes_match_the_textbook_drawing() -> None:
    circuit = parse_netlist("V1 1 0 20\nR1 1 2 6\nI1 0 2 4\nR2 2 3 10\nR3 3 0 2")
    names = [[comp.name for comp, _ in mesh] for mesh in find_meshes(circuit)]
    assert names == [["V1", "R1", "I1"], ["I1", "R2", "R3"]]


def test_shared_branches_are_crossed_in_opposite_directions() -> None:
    edges = [("0", "1"), ("1", "2"), ("0", "2"), ("2", "3"), ("1", "3"), ("0", "3"), ("1", "0")]
    circuit = parse_netlist(_netlist(edges))
    meshes = find_meshes(circuit)
    assert len(meshes) == len(circuit.components) - len(circuit.nodes) + 1

    signs: dict[str, list[int]] = {}
    for mesh in meshes:
        for comp, sign in mesh:
            signs.setdefault(comp.name, []).append(sign)
    assert set(signs) == {comp.name for comp in circuit.components}
    assert all(len(found) == 1 or sorted(found) == [-1, 1] for found in signs.values())


@pytest.mark.parametrize("edges", [K5, K33], ids=["K5", "K3,3"])
def test_non_planar_circuits_are_refused_but_one_wire_less_works(edges) -> None:
    circuit = parse_netlist(_netlist(edges))
    with pytest.raises(ValidationError, match=r"not planar.*Use Nodal Analysis"):
        solve_mesh(circuit)
    assert solve_nodal(circuit).power_balanced

    circuit = parse_netlist(_netlist(edges[:-1]))
    nodal, mesh = solve_nodal(circuit), solve_mesh(circuit)
    assert mesh.node_voltages == pytest.approx(nodal.node_voltages, rel=1e-9, abs=1e-11)


def test_dead_ends_carry_no_current_and_do_not_stop_mesh() -> None:
    netlist = "V1 1 0 10\nR1 1 2 2k\nR2 2 0 3k\nR3 2 3 5k\nR4 3 4 1k"
    circuit = parse_netlist(netlist)
    assert find_dead_ends(circuit) == {"R3", "R4"}

    for loops in (None, [["V1", "R1", "R2"]]):
        result = solve_mesh(circuit, loops=loops)
        assert result.component_results["R3"].current == 0.0
        assert result.node_voltages["4"] == pytest.approx(6.0)  # no drop along the dead end
        assert any("Dead end: R3, R4" in note for note in result.notes)
