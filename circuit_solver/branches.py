"""Reduce every component to one of three simple branch laws.

Both solvers only need to know these laws (current flows from node1 to node2):

    "Z": V(node1) - V(node2) = value * current          (impedance)
    "V": V(node1) - V(node2) = value + gain * control   (voltage source)
    "I": current             = value + gain * control   (current source)

  Component   DC analysis            AC analysis at w = 2*pi*f
  ---------   --------------------   -------------------------
  R           Z = R                  Z = R
  L           short: 0 V source      Z = j*w*L
  C           open: 0 A source       Z = 1 / (j*w*C)
  V, I        DC value               AC phasor
  E, H        controlled "V"         controlled "V"
  G, F        controlled "I"         controlled "I"
"""

from dataclasses import dataclass
import math
import re

from circuit_solver.models import Circuit, Component, ComponentResult
from circuit_solver.units import format_number, format_with_unit


@dataclass
class Branch:
    """One component written as a branch law."""

    comp: Component
    law: str  # "Z", "V", or "I"
    value: float | complex
    label: str = ""  # how an impedance is written in equations: '2k' or 'Z(C1)'

    @property
    def gain(self) -> float:
        """Return the gain of a controlled source, or 0 for every other component."""
        return self.comp.value if self.comp.control else 0.0


def build_branches(circuit: Circuit) -> list[Branch]:
    """Return the branch law of every component, in netlist order."""
    ac = circuit.frequency is not None
    zero = 0j if ac else 0.0
    omega = 2.0 * math.pi * (circuit.frequency or 0.0)

    branches: list[Branch] = []
    for comp in circuit.components:
        if comp.kind == "R":
            value = complex(comp.value) if ac else comp.value
            label = re.sub("(ohms?|\u03a9|\u2126)$", "", comp.raw_value, flags=re.IGNORECASE)
            branches.append(Branch(comp, "Z", value, label))
        elif comp.kind == "L" and ac:
            branches.append(Branch(comp, "Z", 1j * omega * comp.value, f"Z({comp.name})"))
        elif comp.kind == "C" and ac:
            branches.append(Branch(comp, "Z", 1 / (1j * omega * comp.value), f"Z({comp.name})"))
        elif comp.kind in ("V", "I"):
            value = (comp.ac_value or 0j) if ac else comp.value
            branches.append(Branch(comp, comp.kind, value))
        elif comp.kind in ("L", "E", "H"):
            branches.append(Branch(comp, "V", zero))
        else:  # C at DC, G, F
            branches.append(Branch(comp, "I", zero))
    return branches


def describe_branches(circuit: Circuit, branches: list[Branch]) -> list[str]:
    """Explain how capacitors, inductors, and AC sources were treated."""
    notes: list[str] = []
    if circuit.frequency is not None:
        omega = 2.0 * math.pi * circuit.frequency
        notes.append(
            f"AC analysis at f = {format_with_unit(circuit.frequency, 'Hz')} "
            f"(w = 2*pi*f = {omega:.6g} rad/s). Voltages and currents are peak phasors, so "
            f"complex power is S = P + jQ = 1/2 * V * conjugate(I)."
        )
        if circuit.sweep is not None and circuit.frequency == circuit.sweep.middle:
            notes.append(
                "This is the middle of the frequency sweep in the netlist. Add a line such as "
                "'.AC 1k' to choose another frequency for these steps."
            )
    for branch in branches:
        comp = branch.comp
        if comp.kind in ("L", "C") and branch.law == "Z":
            formula = "j*w*L" if comp.kind == "L" else "1/(j*w*C)"
            notes.append(f"Z({comp.name}) = {formula} = {format_number(branch.value)} Ohm")
        elif comp.kind == "L":
            notes.append(f"{comp.name} is an inductor: at DC it is a short circuit (0 V).")
        elif comp.kind == "C":
            notes.append(f"{comp.name} is a capacitor: at DC it is an open circuit (0 A).")
        elif comp.kind in ("V", "I") and circuit.frequency is not None and comp.ac_value is None:
            notes.append(f"{comp.name} has no AC value, so it counts as 0 in AC analysis.")
    return notes


def gain_term(sign: float, gain: float, control_text: str) -> tuple[float, str]:
    """Write sign * gain * control as an equation term."""
    return (-sign if gain < 0 else sign), f"{abs(gain):g}*{control_text}"


def clean_dust(values: dict[str, float | complex]) -> dict[str, float | complex]:
    """Set values that are only rounding error (next to the largest one) to exactly 0."""
    limit = 1e-14 * max((abs(val) for val in values.values()), default=0.0)
    return {key: (val * 0.0 if abs(val) <= limit else val) for key, val in values.items()}


def _current_noise(branches: list[Branch], largest_voltage: float) -> float:
    """Estimate the current that rounding error alone can create in a circuit."""
    admittances = [1 / abs(b.value) for b in branches if b.law == "Z"]
    admittances += [abs(b.gain) for b in branches if b.comp.kind == "G"]
    source_gain = max([1.0] + [abs(b.gain) for b in branches if b.comp.kind in "EF"])
    return 2e-15 * largest_voltage * max(admittances, default=0.0) * source_gain


def build_power_and_component_results(
    circuit: Circuit,
    branches: list[Branch],
    node_voltages: dict[str, float | complex],
    branch_currents: dict[str, float | complex],
    power_tolerance: float = 1e-7,
) -> tuple[dict[str, ComponentResult], float, float, float | complex, bool]:
    """Compute voltage drop, current, and power for every component using Passive Sign Convention.

    Passive Sign Convention:
      - voltage_drop = V(node1) - V(node2)
      - current      = current flowing from node1 to node2 through the component
      - power        = voltage_drop * current   (AC: 1/2 * V * conjugate(I))
        * power > 0 : component ABSORBS (dissipates) power
        * power < 0 : component SUPPLIES (delivers) power
      - By Tellegen's Theorem / conservation of energy, sum(power) == 0.
    """
    largest_voltage = max(abs(volts) for volts in node_voltages.values())
    currents = clean_dust(branch_currents)
    noise = _current_noise(branches, largest_voltage)
    has_current_source = any(b.comp.kind == "I" and b.value != 0 for b in branches)
    if not has_current_source and max(abs(val) for val in currents.values()) <= noise:
        currents = {name: val * 0.0 for name, val in currents.items()}  # no real current flows

    powers: dict[str, float | complex] = {}
    drops: dict[str, float | complex] = {}
    for comp in circuit.components:
        drop = node_voltages[comp.node1] - node_voltages[comp.node2]
        if abs(drop) <= 1e-14 * largest_voltage:
            drop = drop * 0.0
        drops[comp.name] = drop
        current = currents[comp.name]
        if circuit.frequency is None:
            powers[comp.name] = drop * current
        else:
            powers[comp.name] = 0.5 * drop * current.conjugate()
    powers = clean_dust(powers)

    results = {
        comp.name: ComponentResult(
            name=comp.name,
            kind=comp.kind,
            node1=comp.node1,
            node2=comp.node2,
            voltage_drop=drops[comp.name],
            current=currents[comp.name],
            power=powers[comp.name],
        )
        for comp in circuit.components
    }

    absorbed = sum(p.real for p in powers.values() if p.real > 0)
    supplied = sum(-p.real for p in powers.values() if p.real < 0)
    net_sum = sum(powers.values())

    # The tolerance follows the size of the circuit, so a nanowatt circuit is judged as
    # strictly as a kilowatt one. The second limit is the power that rounding error alone
    # can create, and matters only when almost no current flows.
    total = sum(abs(p) for p in powers.values()) / 2
    is_balanced = abs(net_sum) <= max(power_tolerance * total, noise * largest_voltage)
    if abs(net_sum) <= 1e-12 * total:
        net_sum = net_sum * 0.0  # only rounding error is left
    return results, absorbed, supplied, net_sum, is_balanced
