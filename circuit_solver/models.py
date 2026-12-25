"""Data structures representing circuit components, equations, and solutions."""

from dataclasses import dataclass, field


@dataclass
class Component:
    """A single two-terminal DC component from a SPICE-style netlist.

    Sign rules:
      - Resistor (R): passive; current from node1 to node2 is (V(node1) - V(node2)) / R.
      - Voltage source (V): node1 is the POSITIVE (+) terminal, node2 is NEGATIVE (-).
        Therefore V(node1) - V(node2) = value.
      - Current source (I): current of magnitude `value` flows from node1 to node2
        through the source.
    """

    name: str
    kind: str  # "R", "V", or "I"
    node1: str
    node2: str
    value: float
    raw_value: str
    line_number: int


@dataclass
class Circuit:
    """A validated DC circuit ready to be solved by Nodal or Mesh analysis."""

    components: list[Component]
    nodes: list[str]
    mesh_loops: list[list[str]] = field(default_factory=list)

    @property
    def non_ground_nodes(self) -> list[str]:
        """Return all circuit nodes except ground ('0'), in deterministic order."""
        return [n for n in self.nodes if n != "0"]

    def get_component(self, name: str) -> Component | None:
        """Look up a component by name (case-insensitive)."""
        target = name.upper()
        for comp in self.components:
            if comp.name.upper() == target:
                return comp
        return None


@dataclass
class EliminationStep:
    """One recorded step of hand-written Gaussian elimination."""

    description: str
    augmented_matrix: list[list[float]]


@dataclass
class GaussianResult:
    """Full record and solution of solving Ax = b via Gaussian elimination."""

    solution: list[float]
    initial_augmented: list[list[float]]
    steps: list[EliminationStep]
    back_substitution_steps: list[str]


@dataclass
class ComponentResult:
    """Solved electrical quantities for a single component.

    Uses the Passive Sign Convention:
      - voltage_drop = V(node1) - V(node2)
      - current      = current flowing from node1 to node2 through the component
      - power        = voltage_drop * current
                       (power > 0 means absorbed/dissipated; power < 0 means supplied)
    """

    name: str
    kind: str
    node1: str
    node2: str
    voltage_drop: float
    current: float
    power: float


@dataclass
class SolutionResult:
    """Complete exam-style solution produced by either Nodal or Mesh analysis."""

    method: str
    unknown_names: list[str]
    equations: list[str]
    notes: list[str]
    matrix_a: list[list[float]]
    vector_b: list[float]
    gaussian_result: GaussianResult
    unknown_values: dict[str, float]
    node_voltages: dict[str, float]
    component_results: dict[str, ComponentResult]
    total_power_absorbed: float
    total_power_supplied: float
    net_power_sum: float
    power_balanced: bool
    mesh_currents: dict[str, float] | None = None
    mesh_loop_descriptions: list[str] | None = None
