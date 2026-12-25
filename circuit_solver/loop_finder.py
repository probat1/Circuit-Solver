"""Find the window-pane meshes of a planar circuit automatically.

How it works (Viva summary):
  1. Build a spanning tree. Every branch outside the tree closes exactly one loop with it.
     Branches that lie on no loop at all are dead ends and can carry no current.
  2. Loops that share a branch belong to the same block. Blocks are drawn separately.
  3. Draw each block on a flat sheet with the Demoucron-Malgrange-Pertuiset method:
     start with one loop, which splits the sheet into two faces (inside and outside).
     Then repeatedly take a path that is not drawn yet and draw it across a face that
     touches both of its ends, which splits that face in two.
     If some path fits in no face, wires must cross: the circuit is not planar.
  4. The faces are the meshes. One face per block is the outside of the drawing, and is
     dropped, which leaves the B - N + 1 independent meshes.
"""

from collections import deque

from circuit_solver.errors import ValidationError
from circuit_solver.models import Circuit, Component

# A step walks through one component: (component index, from node, to node).
Step = tuple[int, str, str]
Adjacency = dict[str, list[Step]]


def _build_adjacency(components: list[Component], indexes: list[int]) -> Adjacency:
    adjacency: Adjacency = {}
    for idx in indexes:
        comp = components[idx]
        adjacency.setdefault(comp.node1, []).append((idx, comp.node1, comp.node2))
        adjacency.setdefault(comp.node2, []).append((idx, comp.node2, comp.node1))
    return adjacency


def _find_path(
    adjacency: Adjacency,
    start: str,
    targets: set[str],
    blocked_nodes: set[str] = frozenset(),
) -> list[Step]:
    """Return the shortest path from `start` to any target, not passing through blocked nodes."""
    arrived_by: dict[str, Step | None] = {start: None}
    queue: deque[str] = deque([start])
    while queue:
        node = queue.popleft()
        if node in targets and node != start:
            path: list[Step] = []
            step = arrived_by[node]
            while step is not None:
                path.append(step)
                step = arrived_by[step[1]]
            return path[::-1]
        if node in blocked_nodes and node != start:
            continue
        for step in adjacency.get(node, []):
            if step[2] not in arrived_by:
                arrived_by[step[2]] = step
                queue.append(step[2])
    return []


def _find_blocks(components: list[Component]) -> list[tuple[list[int], list[Step]]]:
    """Return every block as (its component indexes, one loop inside it)."""
    # Spanning tree by joining groups of nodes
    group: dict[str, str] = {}

    def find(item: str) -> str:
        while group.setdefault(item, item) != item:
            item = group[item]
        return item

    tree: list[int] = []
    extra: list[int] = []
    for idx, comp in enumerate(components):
        root1, root2 = find(comp.node1), find(comp.node2)
        if root1 == root2:
            extra.append(idx)
        else:
            group[root1] = root2
            tree.append(idx)

    # Close one loop per extra branch, and merge loops that share a branch into blocks
    tree_adjacency = _build_adjacency(components, tree)
    blocks: list[tuple[set[int], list[Step]]] = []
    for idx in extra:
        comp = components[idx]
        loop = [(idx, comp.node1, comp.node2)]
        loop += _find_path(tree_adjacency, comp.node2, {comp.node1})
        members = {step[0] for step in loop}
        separate = []
        for block in blocks:
            if block[0] & members:
                members |= block[0]
            else:
                separate.append(block)
        blocks = separate + [(members, loop)]
    return [(sorted(members), loop) for members, loop in blocks]


def find_dead_ends(circuit: Circuit) -> set[str]:
    """Return the names of components that lie on no closed loop, so carry no current."""
    on_loop = {idx for members, _ in _find_blocks(circuit.components) for idx in members}
    return {comp.name for idx, comp in enumerate(circuit.components) if idx not in on_loop}


def _reverse(path: list[Step]) -> list[Step]:
    return [(idx, end, start) for idx, start, end in reversed(path)]


def _missing_pieces(
    components: list[Component], members: list[int], faces: list[list[Step]]
) -> list[tuple[list[int], set[str]]]:
    """Return the connected pieces not drawn yet, each with the drawn nodes it touches."""
    drawn = {step[0] for face in faces for step in face}
    drawn_nodes = {step[1] for face in faces for step in face}
    pieces: list[tuple[list[int], set[str]]] = []  # (component indexes, nodes)
    for idx in members:
        if idx in drawn:
            continue
        merged, nodes = [idx], {components[idx].node1, components[idx].node2}
        separate = []
        for piece in pieces:
            if (piece[1] & nodes) - drawn_nodes:  # joined at a node that is not drawn yet
                merged = piece[0] + merged
                nodes |= piece[1]
            else:
                separate.append(piece)
        pieces = separate + [(merged, nodes)]
    return [(indexes, nodes & drawn_nodes) for indexes, nodes in pieces]


def _draw_block(
    components: list[Component], members: list[int], first_loop: list[Step]
) -> list[list[Step]]:
    """Draw one block without crossings and return all its faces, including the outside."""
    faces = [first_loop, _reverse(first_loop)]
    while pieces := _missing_pieces(components, members, faces):
        choices = []
        for indexes, contacts in pieces:
            fitting = [
                number
                for number, face in enumerate(faces)
                if contacts <= {step[1] for step in face}
            ]
            choices.append((len(fitting), indexes, contacts, fitting))
        # The piece with the fewest possible faces must be placed first
        count, indexes, contacts, fitting = min(choices, key=lambda choice: choice[0])
        if count == 0:
            raise ValidationError(
                "This circuit is not planar: it cannot be drawn without crossing wires, so "
                "it has no window-pane meshes. Use Nodal Analysis instead."
            )

        start = min(contacts)
        path = _find_path(
            _build_adjacency(components, indexes), start, contacts - {start}, contacts
        )
        end = path[-1][2]

        # Split the face into the part from start to end, and the part from end to start
        face = faces.pop(fitting[0])
        nodes = [step[1] for step in face]
        turn = nodes.index(start)
        face = face[turn:] + face[:turn]
        cut = [step[1] for step in face].index(end)
        faces += [face[:cut] + _reverse(path), path + face[cut:]]
    return faces


def find_meshes(circuit: Circuit) -> list[list[tuple[Component, int]]]:
    """Return the meshes of a planar circuit as lists of (component, sign).

    sign is +1 if the mesh current goes node1 -> node2 through the component, else -1.
    All meshes of a block turn the same way round, so a shared resistor carries the
    difference of its two mesh currents, exactly like the usual textbook drawing.
    """
    components = circuit.components
    source_kinds = "VIEGFH"
    meshes: list[list[Step]] = []

    for members, first_loop in _find_blocks(components):
        faces = _draw_block(components, members, first_loop)

        # Treat the longest face (then the one with most sources) as the outside
        def outside_score(face: list[Step]) -> tuple[int, int]:
            return len(face), sum(components[step[0]].kind in source_kinds for step in face)

        faces.remove(max(faces, key=outside_score))

        # Start each mesh at its first source, or else at its first component
        block_meshes = []
        for face in faces:
            order = [(components[s[0]].kind not in source_kinds, s[0]) for s in face]
            turn = order.index(min(order))
            block_meshes.append(face[turn:] + face[:turn])
        block_meshes.sort(key=lambda mesh: min(step[0] for step in mesh))

        # Choose the direction in which the first voltage source drives its own mesh current
        for idx, start, _ in (step for mesh in block_meshes for step in mesh):
            if components[idx].kind == "V":
                if start == components[idx].node1:
                    block_meshes = [
                        [_reverse(mesh)[-1]] + _reverse(mesh)[:-1] for mesh in block_meshes
                    ]
                break
        meshes += block_meshes

    meshes.sort(key=lambda mesh: min(step[0] for step in mesh))
    return [
        [
            (components[idx], 1 if start == components[idx].node1 else -1)
            for idx, start, _ in mesh
        ]
        for mesh in meshes
    ]
