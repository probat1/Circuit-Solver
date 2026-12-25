# circuit-solver

**An exam-style Python circuit solver for DC and AC that reads a SPICE netlist, draws the circuit, and shows every KCL/KVL equation, matrix row operation, branch current, and power-balance check step by step.**

**[Try the live demo](https://web-circuit-solver.streamlit.app/)** in your browser, with nothing to install. If it has been asleep, it can take a minute to wake up.

[![The web page with the diagram and answer of a Wheatstone bridge](docs/screenshot.png)](https://web-circuit-solver.streamlit.app/)

---

## Quick Start

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# 2. Install dependencies and package
pip install -r requirements.txt
pip install -e .

# 3. Solve an example circuit from the CLI with full exam steps
python -m circuit_solver examples/wheatstone_bridge.cir --method both --steps

# 4. Save an exam report to a file
python -m circuit_solver examples/supermesh.cir --method mesh --steps --save report.txt

# 5. Solve an AC circuit
python -m circuit_solver examples/series_rlc_ac.cir --method both --steps

# 6. Print the frequency response (Bode data) of node 3
python -m circuit_solver examples/rlc_bandpass_sweep.cir --bode 3

# 7. Save a drawing of the circuit
python -m circuit_solver examples/supermesh.cir --diagram supermesh.svg

# 8. Launch the web page on your own computer
streamlit run app.py

# 9. Run the full pytest test suite
pytest -v
```

---

## Netlist Format & Sign Conventions

Each component is written on its own line in SPICE-style format:

```text
<Name> <Node1> <Node2> <Value>
```

- **Ground node**: Node `0` is always the `0 V` ground reference. Every valid circuit must include node `0`.
- **Names are case-insensitive**, as in SPICE: `In` and `in` are the same node, and `R1` and `r1` are the same component.
- **Components**:
  - `R...` — **Resistor** (`Value > 0` in Ohms). Current from `Node1` to `Node2` is `(V(Node1) - V(Node2)) / R`.
  - `V...` — **Independent DC Voltage Source** (in Volts). **`Node1` is the positive (`+`) terminal** and **`Node2` is the negative (`-`) terminal**, so `V(Node1) - V(Node2) = Value`.
  - `I...` — **Independent DC Current Source** (in Amperes). **Current flows from `Node1` to `Node2` through the source.**
  - `C...` — **Capacitor** (Farads) and `L...` — **Inductor** (Henries). In DC analysis a capacitor is an open circuit and an inductor is a short circuit.
- **Controlled sources**, with the same direction rules as `V` and `I`:
  | Line | Output |
  | :--- | :--- |
  | `E1 <n+> <n-> <c+> <c-> <gain>` | Voltage = gain × (V(c+) - V(c-)) |
  | `G1 <n1> <n2> <c+> <c-> <gain>` | Current = gain × (V(c+) - V(c-)) |
  | `F1 <n1> <n2> <Vname> <gain>` | Current = gain × I(Vname) |
  | `H1 <n+> <n-> <Vname> <gain>` | Voltage = gain × I(Vname) |

  To sense the current in a branch that has no voltage source, add a `0 V` source in series.
- **Source values** can be written `10`, `DC 10`, or `AC 10 30` (peak value, then phase in degrees). Units are optional: `10V`, `2kohm`, `1mA`, `10uF`.
- **AC analysis**: add a line with the frequency, such as `.AC 50`. The single-point SPICE form `.AC LIN 1 50 50` also works.
- **Frequency sweep**: `.AC DEC 20 10 100k` means 20 points per decade from 10 Hz to 100 kHz (`OCT` is per octave, `LIN` is the total number of points). The step-by-step solution uses the middle of the sweep, unless you also give one frequency such as `.AC 1k`.
- **`.END`** stops reading, and `.OP` is accepted and ignored.
- **Engineering suffixes** (case-insensitive):
  | Suffix | Multiplier | Meaning |
  | :--- | :--- | :--- |
  | `p` | `1e-12` | pico |
  | `n` | `1e-9` | nano |
  | `u` | `1e-6` | micro |
  | `m` | `1e-3` | milli |
  | `k` | `1e3` | kilo |
  | `meg` | `1e6` | mega |
  | `g` | `1e9` | giga |
- **Comments**: Lines starting with `*`, `#`, or `;` (and inline `#` or `;` comments) are ignored.
- **Mesh loops are found automatically.** To choose your own, add `.MESH <Comp1> <Comp2> ...` lines (or pass `--loops "V1 R1 R2; R2 I1"` on the CLI).

---

## Fully Solved Example

Consider this mixed voltage- and current-source circuit:

```spice
V1 1 0 10
R1 1 2 2k
R2 2 0 3k
I1 0 2 1m
```

### 1. KCL & Voltage Equations (Modified Nodal Analysis)
Unknowns: `x = [V(1), V(2), I(V1)]^T`, where `I(V1)` is defined flowing from `+` (`1`) to `-` (`0`) inside `V1`:

1. **KCL at node 1** (currents leaving = 0):
   `(V(1) - V(2)) / 2000 + I(V1) = 0`
2. **KCL at node 2** (currents leaving = 0):
   `(V(2) - V(1)) / 2000 + V(2) / 3000 - 1 mA = 0`
3. **Voltage constraint (`V1`)**:
   `V(1) = 10 V`

### 2. Augmented Matrix `[A | b]` and Gaussian Elimination
```text
      V(1)       V(2)   I(V1)  |  RHS (b)
  [  0.0005    -0.0005       1  |        0 ]
  [ -0.0005  0.0008333       0  |    0.001 ]
  [       1          0       0  |       10 ]
```
With partial pivoting, Row 1 and Row 3 swap first (`|1| > |0.0005|`), entries below each pivot are eliminated, and back-substitution yields:
- `V(1) = 10 V`
- `V(2) = 7.2 V`
- `I(V1) = -1.4 mA` (meaning `1.4 mA` flows out of the `+` terminal of `V1`)

### 3. Branch Currents & Power Conservation Check (Passive Sign Convention)
Using `P = (V(Node1) - V(Node2)) * I(Node1 -> Node2)` (`P > 0` absorbed, `P < 0` supplied):

| Component | Nodes (`n1 -> n2`) | Voltage Drop | Current (`n1 -> n2`) | Power | Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `V1` | `1 -> 0` | `10 V` | `-1.4 mA` | `-14 mW` | Supplied |
| `R1` | `1 -> 2` | `2.8 V` | `1.4 mA` | `3.92 mW` | Absorbed |
| `R2` | `2 -> 0` | `7.2 V` | `2.4 mA` | `17.28 mW` | Absorbed |
| `I1` | `0 -> 2` | `-7.2 V` | `1 mA` | `-7.2 mW` | Supplied |

- **Total Power Absorbed**: `3.92 mW + 17.28 mW = 21.2 mW`
- **Total Power Supplied**: `14 mW + 7.2 mW = 21.2 mW`
- **Net Power Sum**: `0 W` (**PASS — Power conserved!**)

---

## How Nodal and Mesh Analysis Work Here

### Modified Nodal Analysis (`circuit_solver/nodal.py`)
Standard Nodal Analysis struggles with voltage sources because an ideal voltage source has no `I = V / R` formula. **Modified Nodal Analysis (MNA)** solves this cleanly:
1. Assign one unknown node voltage `V(n)` to each of the `N - 1` non-ground nodes.
2. Assign one unknown current `I(Vk)` (from `+` to `-`) to each of the `K` independent voltage sources.
3. Write `N - 1` KCL equations (sum of currents leaving each node = 0) and `K` voltage constraint equations `V(n+) - V(n-) = Vk`. When a voltage source connects two non-ground nodes, this automatically represents a **Supernode**.
4. A controlled source works the same way, but its value depends on another unknown, so it adds entries to the matrix `A` instead of to `b`.

### Mesh & Supermesh Analysis (`circuit_solver/mesh.py`)
> **Planar Circuits Only:** Classical Mesh Analysis only works on **planar circuits** (circuits that can be drawn on a flat sheet of paper without any wires crossing). A connected circuit with `B` branches and `N` nodes has `M = B - N + 1` independent meshes.

1. The meshes are found by drawing the circuit on a flat sheet, one path at a time (`circuit_solver/loop_finder.py`). If a path cannot be added without crossing a wire, the circuit is not planar and Nodal Analysis is suggested instead. If you list your own loops, each one (e.g., `V1 R1 R2`) is traced node-to-node to verify that it forms a single closed simple loop and that all `M` loops are linearly independent and cover the circuit.
2. **Shared resistors** automatically receive both self-resistance (`+R * I_m1`) and mutual-resistance (`±R * I_m2`) terms based on relative loop directions.
3. **Current sources**:
   - An outer-branch current source belonging to a single mesh fixes that mesh current directly (`±I_m = I_source`).
   - A current source shared between two meshes produces one **current constraint equation** (`±I_ma ± I_mb = I_source`) and combines the two meshes into a **Supermesh KVL equation** so the unknown voltage across the current source cancels out.
4. **Controlled sources** add one extra unknown each for the voltage or current that controls them, with one extra equation that writes it in terms of the mesh currents.
5. **Dead ends** (components on no closed loop) carry no current, so they are left out of the meshes and still get their node voltage.
6. Once mesh currents are found, branch currents are summed, node voltages are reconstructed by walking from ground (`V(0) = 0 V`) across resistors and voltage sources, and power conservation is verified.

### AC Analysis (`circuit_solver/branches.py`)
At a frequency `f`, every resistor, inductor, and capacitor becomes an impedance: `Z = R`, `Z = jwL`, and `Z = 1/(jwC)`, with `w = 2*pi*f`. The same KCL and KVL equations are then solved with complex numbers. Voltages and currents are **peak** phasors, so the complex power is `S = P + jQ = 1/2 * V * conjugate(I)`, and both `P` and `Q` must balance to zero.

### Frequency Response (`circuit_solver/sweep.py`)
![Bode plot of a band-pass filter](docs/bode-plot.png)

The circuit is solved again at many frequencies. The gain in decibels is `20 * log10(|V(output) / V(source)|)`. The highest gain and the cutoff frequencies (3 dB below it) are then found by searching between the plotted points, so they are more precise than the spacing of the points.

### Circuit Diagrams (`circuit_solver/schematic.py`)
Ground is drawn along the bottom and the other nodes along the top. The nodes are ordered so that few wires cross. Wires join only where there is a dot. The tests read the drawings back and check that they show the same circuit as the netlist.

### Hand-Written Gaussian Elimination (`circuit_solver/linear_algebra.py`)
All `A * x = b` linear systems are solved by pure-Python Gaussian elimination with **partial pivoting** (swapping in the row with the largest absolute pivot value in each column to prevent division by zero on MNA voltage-source rows and minimize floating-point error). `numpy` is **never** imported inside `circuit_solver/` — it is only used in `tests/` to double-check our hand-written solver.

Row operations are grouped by pivot column, with one matrix per column. Systems with more than 5 unknowns show only the first and the final matrix. Use `--full-matrices` (or turn on **Show the matrix after every single step** on the web page) to print the matrix after every row operation.

---

## Limitations

- **Linear steady state only**: DC and AC. There is no transient (time-domain) analysis, and there are no diodes, transistors, or coupled inductors.
- **Planar Requirement for Mesh Analysis**: Non-planar graphs (like `K_{3,3}` or `K_5`) have no planar window-pane meshes; use `--method nodal` for non-planar circuits.
- **Ideal Source Conflicts**: Parallel ideal voltage sources or pure current-source cutsets without a voltage reference path to ground have no unique physical solution and are rejected with a plain-English error message.

---

## Roadmap

- [x] **Controlled sources**: `E` (VCVS), `G` (VCCS), `H` (CCVS), `F` (CCCS).
- [x] **Capacitors and inductors** in DC steady state and AC.
- [x] **AC phasor analysis** with complex power.
- [x] **Automatic mesh detection** for planar circuits.
- [x] **Frequency sweeps** with Bode plots.
- [x] **Circuit diagrams** drawn from the netlist.
- [ ] **Transient analysis** of capacitors and inductors.

---

## License

Released under the [MIT License](LICENSE).
