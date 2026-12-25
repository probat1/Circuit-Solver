"""Tests for Part 1: SPICE suffix parsing, netlist parser, and error handling."""

import pytest

from circuit_solver.errors import ParseError, ValidationError
from circuit_solver.nodal import solve_nodal
from circuit_solver.parser import parse_netlist
from circuit_solver.units import format_with_unit, parse_value


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("10", 10.0),
        ("-5.5", -5.5),
        ("2.2p", 2.2e-12),
        ("100n", 100e-9),
        ("4.7u", 4.7e-6),
        ("1m", 1e-3),
        ("25M", 25e-3),       # SPICE is case-insensitive: M is milli, MEG is mega
        ("2k", 2e3),
        ("3.3K", 3.3e3),
        ("1.5meg", 1.5e6),
        ("10MEG", 10e6),
        ("2g", 2e9),
        ("1G", 1e9),
    ],
)
def test_parse_value_suffixes(raw: str, expected: float) -> None:
    assert parse_value(raw) == pytest.approx(expected)


@pytest.mark.parametrize("bad_value", ["", "abc", "10x", "2km", "meg", "nan", "inf"])
def test_parse_value_rejects_invalid(bad_value: str) -> None:
    with pytest.raises(ValueError):
        parse_value(bad_value)


def test_format_with_unit() -> None:
    assert format_with_unit(0.0, "A") == "0 A"
    assert format_with_unit(-1e-16, "W") == "0 W"
    assert format_with_unit(7.2, "V") == "7.2 V"
    assert format_with_unit(0.0025, "A") == "2.5 mA"
    assert format_with_unit(2000.0, "Ohm") == "2 kOhm"


def test_parse_valid_netlist_with_comments_and_mesh_directives() -> None:
    netlist = """
    * Example circuit from prompt
    V1 1 0 10
    R1 1 2 2k   # series resistor
    R2 2 0 3k   ; load resistor
    I1 0 2 1m
    .MESH V1 R1 R2
    .MESH R2 I1
    """
    circuit = parse_netlist(netlist)
    assert len(circuit.components) == 4
    assert circuit.nodes == ["0", "1", "2"]
    assert circuit.non_ground_nodes == ["1", "2"]
    assert circuit.mesh_loops == [["V1", "R1", "R2"], ["R2", "I1"]]
    r1 = circuit.get_component("R1")
    assert r1 is not None
    assert r1.value == pytest.approx(2000.0)
    assert r1.line_number == 4


def test_parser_reports_line_numbers_on_syntax_errors() -> None:
    bad_tokens = "V1 1 0 10\nR1 1 2\nR2 2 0 1k"
    with pytest.raises(ParseError, match=r"Line 2:.*Expected 4 fields"):
        parse_netlist(bad_tokens)

    bad_component = "V1 1 0 10\nR1 1 0 1k\nD1 1 0 10u"
    with pytest.raises(ParseError, match=r"Line 3:.*Unsupported component 'D1'"):
        parse_netlist(bad_component)

    bad_number = "V1 1 0 10\nR1 1 0 2z"
    with pytest.raises(ParseError, match=r"Line 2:.*Invalid numeric value '2z'"):
        parse_netlist(bad_number)


def test_duplicate_component_name_error() -> None:
    netlist = "V1 1 0 10\nR1 1 2 1k\nr1 2 0 2k"
    with pytest.raises(ParseError, match=r"Line 3:.*Duplicate component name 'r1'.*line 2"):
        parse_netlist(netlist)


def test_zero_and_negative_resistance_errors() -> None:
    with pytest.raises(ValidationError, match=r"Line 2:.*strictly greater than zero"):
        parse_netlist("V1 1 0 10\nR1 1 0 0")

    with pytest.raises(ValidationError, match=r"Line 2:.*strictly greater than zero"):
        parse_netlist("V1 1 0 10\nR1 1 0 -50")


def test_missing_ground_error() -> None:
    with pytest.raises(ValidationError, match=r"Missing ground node"):
        parse_netlist("V1 1 2 10\nR1 1 2 1k")


def test_floating_disconnected_node_error() -> None:
    netlist = """
    V1 1 0 10
    R1 1 0 1k
    R2 3 4 2k
    """
    with pytest.raises(ValidationError, match=r"Floating node\(s\) detected.*'3'.*'4'"):
        parse_netlist(netlist)


def test_floating_current_source_only_node_error() -> None:
    netlist = """
    I1 0 1 2m
    R1 1 2 1k
    """
    # Nodes 1 and 2 only connect to ground via ideal current source I1!
    with pytest.raises(ValidationError, match=r"Floating node\(s\) detected"):
        parse_netlist(netlist)


def test_conflicting_voltage_sources_parallel_and_loop() -> None:
    # Direct parallel conflict: 10 V vs 5 V across nodes 1 and 0
    with pytest.raises(ValidationError, match=r"Conflicting voltage sources"):
        parse_netlist("V1 1 0 10\nV2 1 0 5\nR1 1 0 1k")

    # Three-source KVL loop conflict: V(1)=10, V(2)-V(1)=5 => V(2)=15, but V3 says V(2)=12
    netlist_loop = """
    V1 1 0 10
    V2 2 1 5
    V3 2 0 12
    R1 2 0 1k
    """
    with pytest.raises(ValidationError, match=r"Conflicting voltage sources"):
        parse_netlist(netlist_loop)

    # Identical parallel ideal voltage sources -> indeterminate branch currents
    with pytest.raises(ValidationError, match=r"parallel ideal voltage sources"):
        parse_netlist("V1 1 0 10\nV2 1 0 10\nR1 1 0 1k")


def test_node_names_are_case_insensitive_like_spice() -> None:
    circuit = parse_netlist("V1 In 0 10\nR1 in 0 1k")
    assert circuit.nodes == ["0", "In"]  # the first spelling is the one shown
    result = solve_nodal(circuit)
    assert result.component_results["R1"].current == pytest.approx(0.01)

    with pytest.raises(ValidationError, match=r"both terminals connected to the same node"):
        parse_netlist("V1 a 0 10\nR1 a A 1k")


@pytest.mark.parametrize(
    ("raw", "unit", "expected"),
    [
        ("10V", "V", 10.0),
        ("5mV", "V", 5e-3),
        ("2.5mA", "A", 2.5e-3),
        ("2kOhm", "Ohm", 2e3),
        ("1megohms", "Ohm", 1e6),
        ("47\u03a9", "Ohm", 47.0),
        ("10uF", "F", 10e-6),
        ("4.7\u00b5F", "F", 4.7e-6),
        ("100mH", "H", 0.1),
        ("1kHz", "Hz", 1e3),
    ],
)
def test_parse_value_accepts_the_right_unit(raw: str, unit: str, expected: float) -> None:
    assert parse_value(raw, unit) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("raw", "unit"), [("10A", "V"), ("10V", "Ohm"), ("V", "V"), ("1_0", "V"), ("10F", "F")]
)
def test_parse_value_rejects_wrong_or_unclear_unit(raw: str, unit: str) -> None:
    with pytest.raises(ValueError):
        parse_value(raw, unit)


def test_common_spice_lines_are_accepted() -> None:
    circuit = parse_netlist(
        "V1 1 0 DC 10\nR1 1 2 2kohm\nR2 2 0 3k\nI1 0 2 dc 1mA\n.op\n.end\nanything after .end"
    )
    assert [comp.value for comp in circuit.components] == [10.0, 2000.0, 3000.0, 0.001]
    assert solve_nodal(circuit).node_voltages["2"] == pytest.approx(7.2)


@pytest.mark.parametrize(
    ("netlist", "message"),
    [
        ("V1 1 0 DC\nR1 1 0 1", r"Line 1:.*'DC' must be followed by a value"),
        ("V1 1 0 SIN 0 1\nR1 1 0 1", r"Line 1:.*Invalid numeric value 'SIN'"),
        ("V1 1 0 1\nR1 1 0 1\n.tran 1 2", r"Line 3:.*Unsupported directive '.tran'"),
        ("V1 1 0 AC 1\nR1 1 0 1", r"no frequency.*\.AC 50"),
        ("V1 1 0 1\nR1 1 0 1\n.AC 50", r"at least one source with an AC value"),
        ("V1 1 0 AC 1\nR1 1 0 1\n.AC DEC 10 1", r"Write one frequency"),
        ("V1 1 0 AC 1\nR1 1 0 1\n.AC DEC 10 1k 1", r"lower frequency to the higher"),
        ("V1 1 0 AC 1\nR1 1 0 1\n.AC DEC 1.5 1 1k", r"whole number.*'1.5'"),
        ("V1 1 0 AC 1\nR1 1 0 1\n.AC DEC 0 1 1k", r"whole number.*'0'"),
        ("V1 1 0 AC 1\nR1 1 0 1\n.AC 0", r"greater than zero"),
        ("V1 1 0 1\nR1 1 0 1\nE1 2 0 1 5", r"Line 3:.*Expected 6 fields"),
        ("V1 1 0 1\nR1 1 0 1\nE1 2 0 9 0 5\nR2 2 0 1", r"controlled by node '9'"),
        ("V1 1 0 1\nR1 1 0 1\nF1 2 0 R1 5\nR2 2 0 1", r"'R1' is not one"),
        ("V1 1 0 1\nR1 1 2 1\nC1 2 3 1u", r"Floating node.*open at DC"),
        ("V1 1 0 1\nL1 1 0 1m", r"Conflicting voltage sources.*short circuit at DC"),
    ],
)
def test_new_syntax_errors_are_plain_english(netlist: str, message: str) -> None:
    with pytest.raises((ParseError, ValidationError), match=message):
        parse_netlist(netlist)
