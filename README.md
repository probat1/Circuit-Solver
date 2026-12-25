# circuit-solver

**An exam-style Python DC circuit solver that reads a SPICE netlist and shows every KCL/KVL equation, matrix row operation, branch current, and power-balance check step by step.**

![Streamlit UI Screenshot Placeholder](docs/screenshot-placeholder.png)
> *Screenshot placeholder: replace `docs/screenshot-placeholder.png` with a screenshot of `streamlit run app.py`.*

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

# 5. Launch the interactive Streamlit web page
streamlit run app.py

# 6. Run the full pytest test suite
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
- **Supported components**:
  - `R...` — **Resistor** (`Value > 0` in Ohms). Current from `Node1` to `Node2` is `(V(Node1) - V(Node2)) / R`.
  - `V...` — **Independent DC Voltage Source** (in Volts). **`Node1` is the positive (`+`) terminal** and **`Node2` is the negative (`-`) terminal**, so `V(Node1) - V(Node2) = Value`.
  - `I...` — **Independent DC Current Source** (in Amperes). **Current flows from `Node1` to `Node2` through the source.**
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
- **Optional Mesh Loops in Netlists**: Add `.MESH <Comp1> <Comp2> ...` lines (or pass `--loops "V1 R1 R2; R2 I1"` on the CLI).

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

### Mesh & Supermesh Analysis (`circuit_solver/mesh.py`)
> **Planar Circuits Only:** Classical Mesh Analysis only works on **planar circuits** (circuits that can be drawn on a flat sheet of paper without any wires crossing). For a connected circuit with `B` branches and `N` nodes, you provide `M = B - N + 1` independent ordered component loops.

1. Each user-listed loop (e.g., `V1 R1 R2`) is traced node-to-node to verify that it forms a single closed simple loop and that all `M` loops are linearly independent and cover the circuit.
2. **Shared resistors** automatically receive both self-resistance (`+R * I_m1`) and mutual-resistance (`±R * I_m2`) terms based on relative loop directions.
3. **Current sources**:
   - An outer-branch current source belonging to a single mesh fixes that mesh current directly (`±I_m = I_source`).
   - A current source shared between two meshes produces one **current constraint equation** (`±I_ma ± I_mb = I_source`) and combines the two meshes into a **Supermesh KVL equation** so the unknown voltage across the current source cancels out.
4. Once mesh currents are found, branch currents are summed, node voltages are reconstructed by walking from ground (`V(0) = 0 V`) across resistors and voltage sources, and power conservation is verified.

### Hand-Written Gaussian Elimination (`circuit_solver/linear_algebra.py`)
All `A * x = b` linear systems are solved by pure-Python Gaussian elimination with **partial pivoting** (swapping in the row with the largest absolute pivot value in each column to prevent division by zero on MNA voltage-source rows and minimize floating-point error). `numpy` is **never** imported inside `circuit_solver/` — it is only used in `tests/` to double-check our hand-written solver.

---

## Limitations

- **DC Steady-State Only**: Only linear DC resistors (`R`) and independent DC voltage (`V`) and current (`I`) sources are supported.
- **Planar Requirement for Mesh Analysis**: Non-planar graphs (like `K_{3,3}` or `K_5`) have no planar window-pane meshes; use `--method nodal` for non-planar circuits.
- **Ideal Source Conflicts**: Parallel ideal voltage sources or pure current-source cutsets without a voltage reference path to ground have no unique physical solution and are rejected with a plain-English error message.

---

## Roadmap

Future extensions planned beyond 2nd-year DC network analysis:
- [ ] **Dependent sources**: Voltage-Controlled and Current-Controlled sources (`E` / VCVS, `G` / VCCS, `H` / CCVS, `F` / CCCS).
- [ ] **Capacitors (`C`) and Inductors (`L`)**: DC steady-state open/short replacement and transient analysis.
- [ ] **AC Phasor Steady-State Analysis**: Complex impedance (`Z = R + jX`), complex Gaussian elimination, magnitude/phase steps, and complex power (`S = P + jQ`).
- [ ] **Automatic Planar Mesh Detection**: Graph planarity testing and automatic facial cycle extraction so users do not have to list loops manually.
- [ ] **Circuit Schematic Renderer**: Automatic clean SVG diagram generation alongside the solved report.

---

## License

Released under the [MIT License](LICENSE).
