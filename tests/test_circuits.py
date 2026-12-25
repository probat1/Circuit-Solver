"""Hand-worked DC circuits testing Nodal Analysis and Mesh Analysis.

Every expected answer below was derived by hand using KCL, KVL, Ohm's Law,
and power conservation, never copied from program output.
"""

from dataclasses import dataclass

import pytest

from circuit_solver.errors import ValidationError
from circuit_solver.mesh import parse_loops_text, solve_mesh
from circuit_solver.nodal import solve_nodal
from circuit_solver.parser import parse_netlist


@dataclass
class HandWorkedCircuit:
    """A test circuit with hand-calculated expected voltages, currents, and mesh loops."""

    name: str
    netlist: str
    expected_node_voltages: dict[str, float]
    expected_branch_currents: dict[str, float]  # current from node1 -> node2
    mesh_loops: list[list[str]]


HAND_WORKED_CIRCUITS: list[HandWorkedCircuit] = [
    # 1. Single-loop Ohm's Law: V1=10V, R1=5 Ohm => I=2A, P_V1=-20W, P_R1=+20W
    HandWorkedCircuit(
        name="01_single_loop_ohms_law",
        netlist="""
        V1 1 0 10
        R1 1 0 5
        """,
        expected_node_voltages={"0": 0.0, "1": 10.0},
        expected_branch_currents={"V1": -2.0, "R1": 2.0},
        mesh_loops=[["V1", "R1"]],
    ),
    # 2. Classic Voltage Divider: V1=12V, R1=2k, R2=4k => I=2mA, V(2)=8V
    HandWorkedCircuit(
        name="02_voltage_divider",
        netlist="""
        V1 1 0 12
        R1 1 2 2k
        R2 2 0 4k
        """,
        expected_node_voltages={"0": 0.0, "1": 12.0, "2": 8.0},
        expected_branch_currents={"V1": -0.002, "R1": 0.002, "R2": 0.002},
        mesh_loops=[["V1", "R1", "R2"]],
    ),
    # 3. Current Divider: I1=6mA (0 -> 1), R1=2k, R2=4k in parallel
    # R_eq = (2k * 4k)/(6k) = 4/3 kOhm => V(1) = 6mA * 4/3 kOhm = 8 V
    # I(R1) = 8 / 2k = 4 mA, I(R2) = 8 / 4k = 2 mA
    HandWorkedCircuit(
        name="03_current_divider",
        netlist="""
        I1 0 1 6m
        R1 1 0 2k
        R2 1 0 4k
        """,
        expected_node_voltages={"0": 0.0, "1": 8.0},
        expected_branch_currents={"I1": 0.006, "R1": 0.004, "R2": 0.002},
        mesh_loops=[["I1", "R1"], ["R1", "R2"]],
    ),
    # 4. Prompt Example Circuit (Mixed V and I sources):
    # KCL at 2: (V2 - 10)/2000 + V2/3000 - 0.001 = 0 => 3(V2 - 10) + 2*V2 = 6 => 5*V2 = 36 => V2 = 7.2 V
    # I(R1) = (10 - 7.2)/2000 = 1.4 mA; I(R2) = 7.2/3000 = 2.4 mA; I(V1) = -1.4 mA
    HandWorkedCircuit(
        name="04_prompt_mixed_v_and_i",
        netlist="""
        V1 1 0 10
        R1 1 2 2k
        R2 2 0 3k
        I1 0 2 1m
        """,
        expected_node_voltages={"0": 0.0, "1": 10.0, "2": 7.2},
        expected_branch_currents={
            "V1": -0.0014,
            "R1": 0.0014,
            "R2": 0.0024,
            "I1": 0.001,
        },
        mesh_loops=[["V1", "R1", "R2"], ["R2", "I1"]],
    ),
    # 5. Balanced Wheatstone Bridge:
    # V1=12V at node 1. Top-left R1=1k (1->2), Bottom-left R2=2k (2->0) => V(2) = 12 * 2/3 = 8 V.
    # Top-right R3=3k (1->3), Bottom-right R4=6k (3->0) => V(3) = 12 * 6/9 = 8 V.
    # Bridge resistor R5=5k (2->3) has V(2)-V(3)=0 => I(R5)=0 A!
    # I(R1)=I(R2)=4mA, I(R3)=I(R4)=4/3 mA, I(V1) = -(4 + 4/3) mA = -16/3 mA.
    HandWorkedCircuit(
        name="05_balanced_wheatstone_bridge",
        netlist="""
        V1 1 0 12
        R1 1 2 1k
        R2 2 0 2k
        R3 1 3 3k
        R4 3 0 6k
        R5 2 3 5k
        """,
        expected_node_voltages={"0": 0.0, "1": 12.0, "2": 8.0, "3": 8.0},
        expected_branch_currents={
            "V1": -16.0 / 3000.0,
            "R1": 4.0 / 1000.0,
            "R2": 4.0 / 1000.0,
            "R3": 4.0 / 3000.0,
            "R4": 4.0 / 3000.0,
            "R5": 0.0,
        },
        mesh_loops=[
            ["V1", "R1", "R2"],
            ["R1", "R3", "R5"],
            ["R5", "R4", "R2"],
        ],
    ),
    # 6. Unbalanced Wheatstone Bridge:
    # V1=10V at node 1. R1=100 (1->2), R2=200 (2->0), R3=200 (1->3), R4=100 (3->0), R5=100 (2->3).
    # KCL at 2: (V2-10)/100 + V2/200 + (V2-V3)/100 = 0  => (*200): 2*V2 - 20 + V2 + 2*V2 - 2*V3 = 0 => 5*V2 - 2*V3 = 20
    # KCL at 3: (V3-10)/200 + V3/100 + (V3-V2)/100 = 0  => (*200): V3 - 10 + 2*V3 + 2*V3 - 2*V2 = 0 => -2*V2 + 5*V3 = 10
    # Solve: 25*V2 - 4*V2 = 100 + 20 => 21*V2 = 120 => V2 = 40/7 V; 5*V3 = 10 + 80/7 = 150/7 => V3 = 30/7 V.
    # I(R5) = (40/7 - 30/7)/100 = 10/(700) = 1/70 A.
    # I(R1) = (10 - 40/7)/100 = (30/7)/100 = 3/70 A; I(R3) = (10 - 30/7)/200 = (40/7)/200 = 2/70 A.
    # I(V1) = -(3/70 + 2/70) = -5/70 = -1/14 A.
    # I(R2) = (40/7)/200 = 2/70 A; I(R4) = (30/7)/100 = 3/70 A.
    HandWorkedCircuit(
        name="06_unbalanced_wheatstone_bridge",
        netlist="""
        V1 1 0 10
        R1 1 2 100
        R2 2 0 200
        R3 1 3 200
        R4 3 0 100
        R5 2 3 100
        """,
        expected_node_voltages={
            "0": 0.0,
            "1": 10.0,
            "2": 40.0 / 7.0,
            "3": 30.0 / 7.0,
        },
        expected_branch_currents={
            "V1": -1.0 / 14.0,
            "R1": 3.0 / 70.0,
            "R2": 2.0 / 70.0,
            "R3": 2.0 / 70.0,
            "R4": 3.0 / 70.0,
            "R5": 1.0 / 70.0,
        },
        mesh_loops=[
            ["V1", "R1", "R2"],
            ["R1", "R3", "R5"],
            ["R5", "R4", "R2"],
        ],
    ),
    # 7. Two-Voltage-Source T-Network:
    # V1=28V at node 1, V2=7V at node 3, R1=4 (1->2), R2=2 (2->0), R3=1 (3->2)
    # KCL at 2: (V2-28)/4 + V2/2 + (V2-7)/1 = 0 => (*4): (V2-28) + 2*V2 + 4*(V2-7) = 0
    # => 7*V2 = 28 + 28 = 56 => V2 = 8 V!
    # I(R1) = (28-8)/4 = 5 A; I(R2) = 8/2 = 4 A; I(R3, 3->2) = (7-8)/1 = -1 A.
    # Check KCL at 2: 5 + (-1) entering = 4 leaving through R2. Exact!
    # I(V1) = -5 A; I(V2) = -(-1) = +1 A (V2 absorbs 7W because 1A enters its '+' terminal!).
    HandWorkedCircuit(
        name="07_two_voltage_source_t_network",
        netlist="""
        V1 1 0 28
        R1 1 2 4
        R2 2 0 2
        R3 3 2 1
        V2 3 0 7
        """,
        expected_node_voltages={"0": 0.0, "1": 28.0, "2": 8.0, "3": 7.0},
        expected_branch_currents={
            "V1": -5.0,
            "R1": 5.0,
            "R2": 4.0,
            "R3": -1.0,
            "V2": 1.0,
        },
        mesh_loops=[
            ["V1", "R1", "R2"],
            ["R2", "R3", "V2"],
        ],
    ),
    # 8. Classic Supernode Circuit (Floating Voltage Source between two non-ground nodes):
    # I1=2A (0->1), R1=2 (1->0), R2=4 (2->0), R3=10 (1->2), V1=2V (+ at 1, - at 2 => V(1)-V(2)=2)
    # Supernode (1, 2) KCL: V1/2 + V2/4 = 2  (note R3 is parallel to V1 so internal to supernode!)
    # Substitute V1 = V2 + 2: (V2 + 2)/2 + V2/4 = 2 => (*4): 2*V2 + 4 + V2 = 8 => 3*V2 = 4 => V2 = 4/3 V, V1 = 10/3 V.
    # Currents:
    # I(R1) = (10/3)/2 = 5/3 A
    # I(R2) = (4/3)/4 = 1/3 A
    # I(R3, 1->2) = (10/3 - 4/3)/10 = 2/10 = 1/5 A
    # At node 1: I1(2A entering) = I(R1) + I(R3) + I(V1) => 2 = 5/3 + 1/5 + I(V1) => I(V1) = 2 - 28/15 = 2/15 A.
    # Check node 2: I(R3) + I(V1) = 1/5 + 2/15 = 5/15 = 1/3 A = I(R2)! Exact!
    HandWorkedCircuit(
        name="08_supernode_floating_vsource",
        netlist="""
        I1 0 1 2
        R1 1 0 2
        R2 2 0 4
        R3 1 2 10
        V1 1 2 2
        """,
        expected_node_voltages={"0": 0.0, "1": 10.0 / 3.0, "2": 4.0 / 3.0},
        expected_branch_currents={
            "I1": 2.0,
            "R1": 5.0 / 3.0,
            "R2": 1.0 / 3.0,
            "R3": 0.2,
            "V1": 2.0 / 15.0,
        },
        mesh_loops=[
            ["I1", "R1"],
            ["R1", "V1", "R2"],
            ["V1", "R3"],
        ],
    ),
    # 9. Classic Supermesh Circuit (Shared Current Source between two meshes):
    # V1=20V (+ at 1, - at 0), R1=6 (1->2), I1=4A (0->2, shared between left and right meshes!),
    # R2=10 (2->3), R3=2 (3->0).
    # Let's solve by hand!
    # Mesh 1 (left, clockwise 0->1->2->0): I_m1; Mesh 2 (right, clockwise 0->2->3->0): I_m2.
    # Shared current source I1 goes 0->2 (upward): I_m2 - I_m1 = 4 => I_m2 = I_m1 + 4.
    # Supermesh KVL around outer loop (0->1->2->3->0): -20 + 6*I_m1 + 10*I_m2 + 2*I_m2 = 0
    # => 6*I_m1 + 12*(I_m1 + 4) = 20 => 18*I_m1 + 48 = 20 => 18*I_m1 = -28 => I_m1 = -14/9 A!
    # I_m2 = -14/9 + 36/9 = 22/9 A!
    # Node voltages:
    # V(1) = 20 V
    # V(3) = 2 * I_m2 = 44/9 V
    # V(2) = (10 + 2) * I_m2 = 12 * 22/9 = 88/3 V!
    # Check V(2) from left side: V(1) - 6*I_m1 = 20 - 6*(-14/9) = 20 + 28/3 = 88/3 V! Exact!
    # Branch currents: I(V1, 1->0) = -I_m1 = +14/9 A; I(R1, 1->2) = I_m1 = -14/9 A;
    # I(R2, 2->3) = I_m2 = 22/9 A; I(R3, 3->0) = 22/9 A; I(I1, 0->2) = 4 A.
    HandWorkedCircuit(
        name="09_supermesh_shared_current_source",
        netlist="""
        V1 1 0 20
        R1 1 2 6
        I1 0 2 4
        R2 2 3 10
        R3 3 0 2
        """,
        expected_node_voltages={
            "0": 0.0,
            "1": 20.0,
            "2": 88.0 / 3.0,
            "3": 44.0 / 9.0,
        },
        expected_branch_currents={
            "V1": 14.0 / 9.0,
            "R1": -14.0 / 9.0,
            "I1": 4.0,
            "R2": 22.0 / 9.0,
            "R3": 22.0 / 9.0,
        },
        mesh_loops=[
            ["V1", "R1", "I1"],
            ["I1", "R2", "R3"],
        ],
    ),
    # 10. Two-Mesh Circuit with Outer-Branch Current Source (non-shared current source):
    # V1=15V (1->0), R1=3 (1->2), R2=6 (2->0), R3=4 (2->3), I1=2A (3->0, outer right branch).
    # Right mesh current clockwise (0->2->3->0) is fixed by I1(3->0): I_m2 = 2 A!
    # KCL at node 2: (V2-15)/3 + V2/6 + 2 = 0 => (*6): 2*V2 - 30 + V2 + 12 = 0 => 3*V2 = 18 => V2 = 6 V!
    # V(3) = V(2) - I(R3)*4 = 6 - 2*4 = -2 V!
    # I(R1) = (15-6)/3 = 3 A; I(R2) = 6/6 = 1 A; Check KCL at 2: 3 A in = 1 A (R2) + 2 A (R3) out!
    # I(V1) = -3 A.
    HandWorkedCircuit(
        name="10_outer_branch_current_source",
        netlist="""
        V1 1 0 15
        R1 1 2 3
        R2 2 0 6
        R3 2 3 4
        I1 3 0 2
        """,
        expected_node_voltages={"0": 0.0, "1": 15.0, "2": 6.0, "3": -2.0},
        expected_branch_currents={
            "V1": -3.0,
            "R1": 3.0,
            "R2": 1.0,
            "R3": 2.0,
            "I1": 2.0,
        },
        mesh_loops=[
            ["V1", "R1", "R2"],
            ["R2", "R3", "I1"],
        ],
    ),
    # 11. Three-Mesh R-2R Ladder Network:
    # Working backward from rightmost branch!
    # Let rightmost node 4 have R4=2 (4->0) and R5=2 (4->0) in parallel => 1 Ohm.
    # Add series R3=1 (3->4) => 2 Ohm from node 3 to 0.
    # Parallel with R2=2 (3->0) => 1 Ohm from node 3 to 0.
    # Add series R1=1 (2->3) => 2 Ohm from node 2 to 0.
    # Parallel with R0=2 (2->0) => 1 Ohm from node 2 to 0.
    # Add series Rs=1 (1->2) => total R_in = 2 Ohm driven by V1=16V (1->0)!
    # Total current = 16 / 2 = 8 A => V(2) = 16 - 8*1 = 8 V; V(3) = 4 V; V(4) = 2 V!
    HandWorkedCircuit(
        name="11_three_mesh_r2r_ladder",
        netlist="""
        V1 1 0 16
        Rs 1 2 1
        R0 2 0 2
        R1 2 3 1
        R2 3 0 2
        R3 3 4 1
        R4 4 0 2
        R5 4 0 2
        """,
        expected_node_voltages={
            "0": 0.0,
            "1": 16.0,
            "2": 8.0,
            "3": 4.0,
            "4": 2.0,
        },
        expected_branch_currents={
            "V1": -8.0,
            "Rs": 8.0,
            "R0": 4.0,
            "R1": 4.0,
            "R2": 2.0,
            "R3": 2.0,
            "R4": 1.0,
            "R5": 1.0,
        },
        mesh_loops=[
            ["V1", "Rs", "R0"],
            ["R0", "R1", "R2"],
            ["R2", "R3", "R4"],
            ["R4", "R5"],
        ],
    ),
    # 12. Connected 3-Mesh Double Supermesh (two shared current sources chained across 3 meshes):
    # V1=18V (1->0), R1=2 (1->2), I1=3A (0->2, shared by Mesh 1 & Mesh 2),
    # R2=4 (2->3), I2=1A (3->0, shared by Mesh 2 & Mesh 3), R3=3 (3->0).
    # Let clockwise mesh currents be I_m1 (0->1->2->0), I_m2 (0->2->3->0), I_m3 (0->3(via I2)->3(via R3)->0).
    # Wait: let's make R3 go 3->4 and R4 go 4->0 so Mesh 3 is a 3-branch triangle/quad (0->3->4->0)!
    # Let R3=1 (3->4), R4=2 (4->0) => R3+R4 = 3 Ohm!
    # Let's solve by hand:
    # I1 (0->2): I_m2 - I_m1 = 3  => I_m1 = I_m2 - 3
    # I2 (3->0): I_m2 - I_m3 = 1  => I_m3 = I_m2 - 1
    # Grand Supermesh KVL around outer boundary (0->1->2->3->4->0):
    # -18 + 2*I_m1 + 4*I_m2 + (1 + 2)*I_m3 = 0
    # => 2*(I_m2 - 3) + 4*I_m2 + 3*(I_m2 - 1) = 18
    # => 9*I_m2 - 9 = 18 => 9*I_m2 = 27 => I_m2 = 3 A!
    # Then I_m1 = 3 - 3 = 0 A! And I_m3 = 3 - 1 = 2 A!
    # Check every node voltage & KCL!
    # V(1) = 18 V. Since I_m1 = 0, I(R1)=0 => V(2) = 18 V!
    # At node 2: I1(3A entering) = I(R2, 2->3) = 3 A => V(3) = 18 - 4*3 = 6 V!
    # At node 3: 3 A enters from R2; I2 takes 1 A to ground, leaving 2 A through R3+R4 (6V / 3 Ohm = 2A)!
    # V(4) = 2 A * 2 Ohm = 4 V! Everything checks out to exact integers!
    HandWorkedCircuit(
        name="12_double_supermesh_three_loops",
        netlist="""
        V1 1 0 18
        R1 1 2 2
        I1 0 2 3
        R2 2 3 4
        I2 3 0 1
        R3 3 4 1
        R4 4 0 2
        """,
        expected_node_voltages={
            "0": 0.0,
            "1": 18.0,
            "2": 18.0,
            "3": 6.0,
            "4": 4.0,
        },
        expected_branch_currents={
            "V1": 0.0,
            "R1": 0.0,
            "I1": 3.0,
            "R2": 3.0,
            "I2": 1.0,
            "R3": 2.0,
            "R4": 2.0,
        },
        mesh_loops=[
            ["V1", "R1", "I1"],
            ["I1", "R2", "I2"],
            ["I2", "R3", "R4"],
        ],
    ),
    # 13. Reversed Polarity Source + Supernode Chain:
    # V1 0 1 15  ('+' at ground 0, '-' at node 1 => V(1) = -15 V!)
    # V2 2 1 5   ('+' at node 2, '-' at node 1 => V(2) = V(1) + 5 = -10 V!)
    # R1 1 0 5   => I(R1, 1->0) = (-15 - 0)/5 = -3 A
    # R2 2 0 10  => I(R2, 2->0) = (-10 - 0)/10 = -1 A
    # KCL at node 2: I(R2, 2->0) + I(V2, 2->1) = 0 => -1 + I(V2) = 0 => I(V2) = +1 A
    # KCL at node 1: I(R1, 1->0) - I(V1, 0->1) - I(V2, 2->1) = 0 => -3 - I(V1) - 1 = 0 => I(V1) = -4 A
    HandWorkedCircuit(
        name="13_reversed_polarity_and_chained_vsources",
        netlist="""
        V1 0 1 15
        V2 2 1 5
        R1 1 0 5
        R2 2 0 10
        """,
        expected_node_voltages={"0": 0.0, "1": -15.0, "2": -10.0},
        expected_branch_currents={
            "V1": -4.0,
            "V2": 1.0,
            "R1": -3.0,
            "R2": -1.0,
        },
        mesh_loops=[
            ["V1", "R1"],
            ["R1", "V2", "R2"],
        ],
    ),
    # 14. Engineering Suffixes Micro/Mega Circuit:
    # I1 = 10uA (0 -> 1), R1 = 2meg (1 -> 2), R2 = 3meg (2 -> 0)
    # Series total R = 5 MOhm => V(1) = 10e-6 * 5e6 = 50 V, V(2) = 10e-6 * 3e6 = 30 V
    HandWorkedCircuit(
        name="14_micro_mega_suffix_circuit",
        netlist="""
        I1 0 1 10u
        R1 1 2 2meg
        R2 2 0 3meg
        """,
        expected_node_voltages={"0": 0.0, "1": 50.0, "2": 30.0},
        expected_branch_currents={
            "I1": 10e-6,
            "R1": 10e-6,
            "R2": 10e-6,
        },
        mesh_loops=[["I1", "R1", "R2"]],
    ),
]


@pytest.mark.parametrize("case", HAND_WORKED_CIRCUITS, ids=lambda c: c.name)
def test_nodal_solver_matches_hand_calculations(case: HandWorkedCircuit) -> None:
    circuit = parse_netlist(case.netlist)
    result = solve_nodal(circuit)

    # Check every node voltage
    assert set(result.node_voltages.keys()) == set(case.expected_node_voltages.keys())
    for node, expected_v in case.expected_node_voltages.items():
        assert result.node_voltages[node] == pytest.approx(
            expected_v, rel=1e-9, abs=1e-11
        ), f"Node V({node}) mismatch in {case.name}"

    # Check every component branch current (from node1 to node2) and V = I*R
    for comp_name, expected_i in case.expected_branch_currents.items():
        comp_res = result.component_results[comp_name]
        assert comp_res.current == pytest.approx(
            expected_i, rel=1e-9, abs=1e-11
        ), f"Current I({comp_name}) mismatch in {case.name}"

    # Check total power balance to zero
    assert result.power_balanced is True
    assert result.net_power_sum == pytest.approx(0.0, abs=1e-9)
    assert result.total_power_absorbed == pytest.approx(
        result.total_power_supplied, rel=1e-9, abs=1e-11
    )


@pytest.mark.parametrize("case", HAND_WORKED_CIRCUITS, ids=lambda c: c.name)
def test_mesh_solver_matches_hand_calculations_and_agrees_with_nodal(
    case: HandWorkedCircuit,
) -> None:
    circuit = parse_netlist(case.netlist)
    nodal_res = solve_nodal(circuit)
    mesh_res = solve_mesh(circuit, loops=case.mesh_loops)

    # 1. Mesh node voltages match hand calculations AND Nodal solver
    assert set(mesh_res.node_voltages.keys()) == set(case.expected_node_voltages.keys())
    for node, expected_v in case.expected_node_voltages.items():
        assert mesh_res.node_voltages[node] == pytest.approx(
            expected_v, rel=1e-9, abs=1e-11
        ), f"Mesh V({node}) mismatch in {case.name}"
        assert mesh_res.node_voltages[node] == pytest.approx(
            nodal_res.node_voltages[node], rel=1e-9, abs=1e-11
        )

    # 2. Mesh branch currents and powers match hand calculations AND Nodal solver
    for comp_name, expected_i in case.expected_branch_currents.items():
        m_comp = mesh_res.component_results[comp_name]
        n_comp = nodal_res.component_results[comp_name]
        assert m_comp.current == pytest.approx(
            expected_i, rel=1e-9, abs=1e-11
        ), f"Mesh I({comp_name}) mismatch in {case.name}"
        assert m_comp.current == pytest.approx(n_comp.current, rel=1e-9, abs=1e-11)
        assert m_comp.power == pytest.approx(n_comp.power, rel=1e-9, abs=1e-11)

    # 3. The automatically found meshes give the same answer as the hand-listed loops
    auto_res = solve_mesh(circuit)
    assert len(auto_res.mesh_currents) == len(case.mesh_loops)
    for node, expected_v in case.expected_node_voltages.items():
        assert auto_res.node_voltages[node] == pytest.approx(expected_v, rel=1e-9, abs=1e-11)

    # 4. Total power balances to zero in Mesh solver too
    assert mesh_res.power_balanced is True
    assert mesh_res.net_power_sum == pytest.approx(0.0, abs=1e-9)
    # Planar note is always included in mesh notes
    assert any("planar" in note.lower() for note in mesh_res.notes)


def test_invalid_mesh_loops_produce_plain_english_errors() -> None:
    circuit = parse_netlist(
        """
        V1 1 0 10
        R1 1 2 2k
        R2 2 0 3k
        R3 2 0 6k
        """
    )
    # Unknown component in loop
    with pytest.raises(ValidationError, match=r"component 'R99' does not exist"):
        solve_mesh(circuit, loops=[["V1", "R1", "R99"], ["R2", "R3"]])

    # Duplicate component inside same loop
    with pytest.raises(ValidationError, match=r"listed more than once"):
        solve_mesh(circuit, loops=[["V1", "R1", "R2", "R1"], ["R2", "R3"]])

    # Disconnected 2-component pair (not in parallel)
    with pytest.raises(ValidationError, match=r"share both nodes"):
        solve_mesh(circuit, loops=[["V1", "R2"], ["R1", "R3"]])

    # Wrong count of loops (only 1 loop when B - N + 1 = 4 - 3 + 1 = 2)
    with pytest.raises(ValidationError, match=r"requires B - N \+ 1 = 2"):
        solve_mesh(circuit, loops=[["V1", "R1", "R2"]])

    # Uncovered branch (R3 missing if duplicate loop given)
    with pytest.raises(ValidationError, match=r"not included in any mesh loop"):
        solve_mesh(circuit, loops=[["V1", "R1", "R2"], ["R2", "R1", "V1"]])

    # 3-component non-connecting / broken loop on a bridge circuit
    bridge_circuit = parse_netlist(
        """
        V1 1 0 12
        R1 1 2 1k
        R2 2 0 2k
        R3 1 3 3k
        R4 3 0 6k
        R5 2 3 5k
        """
    )
    with pytest.raises(ValidationError, match=r"do not connect consecutively"):
        solve_mesh(
            bridge_circuit,
            loops=[
                ["V1", "R5", "R2"],
                ["R1", "R3", "R5"],
                ["R5", "R4", "R2"],
            ],
        )
    # Loop 1: V1-R1-R2, Loop 2: V1-R3-R4, Loop 3: R1-R2-R4-R3 (note R5 not covered -> uncovered error)
    with pytest.raises(ValidationError, match=r"not included in any mesh loop"):
        solve_mesh(
            bridge_circuit,
            loops=[
                ["V1", "R1", "R2"],
                ["V1", "R3", "R4"],
                ["R1", "R2", "R4", "R3"],
            ],
        )

    # All 5 components covered, yet the 4 loops are linearly dependent (Loop 3 = Loop 1 + Loop 2)!
    parallel4 = parse_netlist(
        """
        V1 1 0 10
        R1 1 0 100
        R2 1 0 200
        R3 1 0 300
        R4 1 0 400
        """
    )
    with pytest.raises(ValidationError, match=r"linearly dependent"):
        solve_mesh(
            parallel4,
            loops=[["V1", "R1"], ["R1", "R2"], ["V1", "R2"], ["R3", "R4"]],
        )


def test_parse_loops_text_formats() -> None:
    loops = parse_loops_text("Mesh 1: V1, R1, R2; Mesh 2: R2 R3 I1")
    assert loops == [["V1", "R1", "R2"], ["R2", "R3", "I1"]]

