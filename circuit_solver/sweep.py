"""Frequency sweeps and Bode data for AC circuits.

How it works (Viva summary):
  - A Bode plot shows how the size (in decibels) and the phase of an output change with
    frequency. We solve the same circuit with Nodal Analysis at many frequencies.
  - Gain in decibels is 20 * log10(|H|), where H = V(output) / V(source).
  - The frequencies are evenly spaced on a logarithmic scale, as on Bode paper.
  - The cutoff frequency is where the gain is 3.01 dB below its highest value, which means
    the output has fallen to 1/sqrt(2) (70.7%) of it, and so carries half the power.
"""

import cmath
from dataclasses import dataclass, replace
import math

from circuit_solver.errors import SingularMatrixError, ValidationError
from circuit_solver.models import Circuit, Sweep
from circuit_solver.nodal import solve_nodal
from circuit_solver.units import format_with_unit

HALF_POWER_DB = 10.0 * math.log10(2.0)  # 3.0103 dB
MAX_SWEEP_POINTS = 2000


@dataclass
class BodePoint:
    """The output at one frequency. Gain and phase are None where the output is zero."""

    frequency: float
    gain_db: float | None
    phase: float | None  # degrees


@dataclass
class BodeResult:
    """The frequency response of one node voltage."""

    output: str
    label: str
    points: list[BodePoint]
    peak: BodePoint | None  # None if the gain has no limit (a resonance without resistance)
    cutoffs: list[float]


def sweep_frequencies(sweep: Sweep) -> list[float]:
    """List the frequencies of a sweep, from start to stop."""
    if sweep.spacing == "LIN":
        intervals = max(sweep.points - 1, 1)
    else:
        base = 10.0 if sweep.spacing == "DEC" else 2.0
        intervals = max(math.ceil(sweep.points * math.log(sweep.stop / sweep.start, base) - 1e-9), 1)
    if intervals >= MAX_SWEEP_POINTS:
        raise ValidationError(
            f"This sweep has {intervals + 1} frequencies. The limit is {MAX_SWEEP_POINTS}."
        )
    if sweep.spacing == "LIN":
        step = (sweep.stop - sweep.start) / intervals
        inner = [sweep.start + step * k for k in range(1, intervals)]
    else:
        ratio = sweep.stop / sweep.start
        inner = [sweep.start * ratio ** (k / intervals) for k in range(1, intervals)]
    return [sweep.start, *inner, sweep.stop]


def default_sweep(circuit: Circuit) -> Sweep:
    """Use the sweep in the netlist, or two decades on each side of its frequency."""
    if circuit.sweep is not None:
        return circuit.sweep
    if circuit.frequency is None:
        raise ValidationError(
            "A Bode plot needs an AC circuit. Give a source an AC value and add a line "
            "such as '.AC 50' or '.AC DEC 20 10 100k'."
        )
    return Sweep("DEC", 50, circuit.frequency / 100.0, circuit.frequency * 100.0)


def solve_bode(circuit: Circuit, output: str, sweep: Sweep | None = None) -> BodeResult:
    """Solve the circuit over a range of frequencies and return the response of one node."""
    sweep = sweep or default_sweep(circuit)
    node = next((n for n in circuit.non_ground_nodes if n.upper() == output.upper()), None)
    if node is None:
        raise ValidationError(
            f"'{output}' cannot be the output of a Bode plot. "
            f"Choose one of these nodes: {', '.join(circuit.non_ground_nodes)}."
        )

    # With a single source the output is compared with that source. Otherwise there is no
    # single input to compare with, so the output is compared with 1 V.
    active = [c for c in circuit.components if c.kind in "VI" and c.ac_value]
    if not active:
        raise ValidationError(
            "A Bode plot needs a source with an AC value, for example 'V1 1 0 AC 1'."
        )
    reference, label = 1.0 + 0j, f"V({node}) relative to 1 V"
    if len(active) == 1 and active[0].kind == "V":
        reference, label = active[0].ac_value, f"V({node}) / {active[0].name}"

    def solve_at(frequency: float) -> BodePoint:
        try:
            result = solve_nodal(replace(circuit, frequency=frequency))
        except SingularMatrixError:  # exactly on a resonance that has no resistance
            return BodePoint(frequency, None, None)
        ratio = result.node_voltages[node] / reference
        if ratio == 0:
            return BodePoint(frequency, None, None)
        return BodePoint(frequency, 20.0 * math.log10(abs(ratio)), math.degrees(cmath.phase(ratio)))

    points = [solve_at(f) for f in sweep_frequencies(sweep)]
    if all(p.gain_db is None for p in points):
        raise ValidationError(f"V({node}) is zero at every frequency, so there is nothing to plot.")

    peak = _find_peak(points, solve_at)
    cutoffs: list[float] = []
    if peak is not None:
        points = sorted({p.frequency: p for p in [*points, peak]}.values(), key=lambda p: p.frequency)
        cutoffs = _find_cutoffs(points, peak.gain_db - HALF_POWER_DB, solve_at)
    _unwrap_phase(points)
    return BodeResult(node, label, points, peak, cutoffs)


def _find_peak(points: list[BodePoint], solve_at) -> BodePoint | None:
    """Find the highest gain, searching between the points next to the highest one."""
    top = max(p.gain_db for p in points if p.gain_db is not None)
    index = next(
        i for i, p in enumerate(points) if p.gain_db is not None and p.gain_db >= top - 1e-9
    )
    best = points[index]
    if index in (0, len(points) - 1):
        return best

    low = math.log(points[index - 1].frequency)
    high = math.log(points[index + 1].frequency)
    for _ in range(60):  # each round removes a third of the range
        left, right = low + (high - low) / 3, high - (high - low) / 3
        at_left, at_right = solve_at(math.exp(left)), solve_at(math.exp(right))
        if at_left.gain_db is None or at_right.gain_db is None:
            break
        best = max(best, at_left, at_right, key=lambda p: p.gain_db)
        if best.gain_db > top + 60.0:
            return None  # it keeps growing: nothing in the circuit limits this resonance
        if abs(at_left.gain_db - at_right.gain_db) < 1e-10:
            break
        if at_left.gain_db < at_right.gain_db:
            low = left
        else:
            high = right
    return best if best.gain_db > top + 1e-9 else points[index]


def _find_cutoffs(points: list[BodePoint], limit: float, solve_at) -> list[float]:
    """Find every frequency where the gain crosses `limit`, by halving the interval."""
    cutoffs = []
    for first, second in zip(points, points[1:]):
        if first.gain_db is None or second.gain_db is None:
            continue
        starts_above = first.gain_db > limit
        if starts_above == (second.gain_db > limit):
            continue
        low, high = math.log(first.frequency), math.log(second.frequency)
        for _ in range(40):
            middle = (low + high) / 2
            gain = solve_at(math.exp(middle)).gain_db
            if gain is not None and (gain > limit) == starts_above:
                low = middle
            else:
                high = middle
        cutoffs.append(math.exp((low + high) / 2))
    return cutoffs


def _unwrap_phase(points: list[BodePoint]) -> None:
    """Remove jumps of 360 degrees, so the phase is drawn as one continuous curve."""
    previous = None
    for point in points:
        if point.phase is None:
            continue
        if previous is not None:
            point.phase -= 360.0 * round((point.phase - previous) / 360.0)
        previous = point.phase


def describe_bode(bode: BodeResult) -> list[str]:
    """Say in words what the plot shows: the highest gain and the cutoff frequencies."""
    if bode.peak is None:
        return ["The gain has no limit: this circuit has a resonance with no resistance to limit it."]
    lines = [
        f"Highest gain: {_fixed(bode.peak.gain_db)} dB at {_frequency_text(bode.peak.frequency)}"
    ]
    if bode.cutoffs:
        found = ", ".join(_frequency_text(f) for f in bode.cutoffs)
        lines.append(f"Cutoff (3 dB below the highest gain): {found}")
    else:
        lines.append("Cutoff: the gain never falls 3 dB below its highest value in this range")
    return lines


def _frequency_text(frequency: float) -> str:
    """Write a frequency with 4 significant digits, which is all a plotted curve supports."""
    return format_with_unit(float(f"{frequency:.4g}"), "Hz")


def _fixed(value: float) -> str:
    """Round to 2 decimals without ever printing '-0.00'."""
    return f"{round(value, 2) + 0.0:.2f}"


def format_bode_report(bode: BodeResult, max_rows: int = 25) -> str:
    """Format the frequency response as a text table, with at most about `max_rows` rows."""
    lines = ["=" * 72, f"  FREQUENCY RESPONSE — {bode.label}", "=" * 72]
    lines += [f"  * {text}" for text in describe_bode(bode)]
    lines.append(f"\n    {'Frequency':<16}{'Gain (dB)':>12}{'Phase (deg)':>14}")
    lines.append("    " + "-" * 42)
    step = max(1, math.ceil((len(bode.points) - 1) / (max_rows - 1)))
    shown = bode.points[::step]
    if shown[-1] is not bode.points[-1]:
        shown.append(bode.points[-1])
    for point in shown:
        gain = "-" if point.gain_db is None else _fixed(point.gain_db)
        phase = "-" if point.phase is None else _fixed(point.phase)
        lines.append(f"    {_frequency_text(point.frequency):<16}{gain:>12}{phase:>14}")
    return "\n".join([*lines, ""])
