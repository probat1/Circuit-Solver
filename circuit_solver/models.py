"""Data structures representing circuit components, equations, and solutions."""

from dataclasses import dataclass, field
import math


@dataclass
class Component:
    """A single two-terminal component from a SPICE-style netlist.

    Sign rules:
      - Resistor (R): passive; current from node1 to node2 is (V(node1) - V(node2)) / R.
      - Voltage source (V): node1 is the POSITIVE (+) terminal, node2 is NEGATIVE (-).
        Therefore V(node1) - V(node2) = value.
      - Current source (I): current of magnitude `value` flows from node1 to node2
        through the source.
      - Controlled sources (E, G, F, H) follow the same rules as V and I sources, with
        `value` holding the gain and `control` holding what they depend on:
          E (voltage) and G (current): two nodes, controlled by V(first) - V(second).
          H (voltage) and F (current): the name of a V source whose current controls them.
    """

    name: str
    kind: str  # "R", "C", "L", "V", "I", "E", "G", "F", or "H"
    node1: str
    node2: str
    value: float
    raw_value: str
    line_number: int
    ac_value: complex | None = None  # phasor of a V or I source, if it has an AC value
    control: tuple[str, ...] = ()


@dataclass(frozen=True)
class Sweep:
    """A range of frequencies in Hz, from a line such as '.AC DEC 20 10 100k'."""

    spacing: str  # "DEC" (points per decade), "OCT" (points per octave), or "LIN" (total)
    points: int
    start: float
    stop: float

    @property
    def middle(self) -> float:
        """The frequency used for the step-by-step solution if no other one is given."""
        if self.spacing == "LIN":
            return (self.start + self.stop) / 2
        return math.sqrt(self.start * self.stop)


@dataclass
class Circuit:
    """A validated circuit ready to be solved by Nodal or Mesh analysis.

    `frequency` is None for DC analysis, or the frequency in Hz for AC analysis.
    """

    components: list[Component]
    nodes: list[str]
    mesh_loops: list[list[str]] = field(default_factory=list)
    frequency: float | None = None
    sweep: Sweep | None = None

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
    column: int  # the pivot column this step works on, counted from 0
    augmented_matrix: list[list[float | complex]]


@dataclass
class GaussianResult:
    """Full record and solution of solving Ax = b via Gaussian elimination."""

    solution: list[float | complex]
    initial_augmented: list[list[float | complex]]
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

    In AC analysis these are peak phasors and power is the complex power
    S = P + jQ = 1/2 * voltage_drop * conjugate(current).
    """

    name: str
    kind: str
    node1: str
    node2: str
    voltage_drop: float | complex
    current: float | complex
    power: float | complex

    @property
    def role(self) -> str:
        """Say whether the component absorbs or supplies (real) power."""
        real_power = self.power.real
        if abs(real_power) <= 1e-12 * abs(self.power):
            return "Idle (0 W)"
        return "Absorbed" if real_power > 0 else "Supplied"


@dataclass
class SolutionResult:
    """Complete exam-style solution produced by either Nodal or Mesh analysis."""

    method: str
    unknown_names: list[str]
    equations: list[str]
    notes: list[str]
    matrix_a: list[list[float | complex]]
    vector_b: list[float | complex]
    gaussian_result: GaussianResult
    unknown_values: dict[str, float | complex]
    node_voltages: dict[str, float | complex]
    component_results: dict[str, ComponentResult]
    total_power_absorbed: float
    total_power_supplied: float
    net_power_sum: float | complex
    power_balanced: bool
    mesh_currents: dict[str, float | complex] | None = None
    mesh_loop_descriptions: list[str] | None = None
    frequency: float | None = None
