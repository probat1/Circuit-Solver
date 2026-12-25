"""Tests for the Streamlit web page."""

import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import EXAMPLE_CIRCUITS, FIRST_EXAMPLE, HELP_TEXT, add_part  # noqa: E402
from circuit_solver.parser import parse_netlist  # noqa: E402

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"

# 1 mOhm in series with 10 GOhm: too extreme for Nodal in floating point, exact for Mesh.
STIFF_NETLIST = "I1 0 1 1\nR1 1 2 1m\nR2 2 0 10g"


def _open(**query: str) -> AppTest:
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    for key, value in query.items():
        at.query_params[key] = value
    return at.run()


def _write(at: AppTest, netlist: str) -> AppTest:
    return at.text_area(key="netlist_box").set_value(netlist).run()


def _load(at: AppTest, example: str) -> AppTest:
    return at.menu_button(key="example").click(example).run()


def _code(at: AppTest) -> str:
    return "\n".join(block.value for block in at.code)


def test_first_visit_shows_a_solved_circuit() -> None:
    at = _open()
    assert not at.exception and not at.error and not at.warning
    assert at.text_area(key="netlist_box").value == EXAMPLE_CIRCUITS[FIRST_EXAMPLE]
    assert [tab.label for tab in at.tabs] == ["Answer", "Step-by-step working", "Save or share"]
    assert len(at.get("image")) == 1
    assert "8 V" in at.table[0].value.to_string()
    assert "Nodal and Mesh Analysis agree" in at.success[0].value


def test_every_example_solves_with_both_methods() -> None:
    at = _open()
    for name in EXAMPLE_CIRCUITS:
        _load(at, name)
        for method in ("Nodal Analysis", "Mesh Analysis"):
            at.radio(key="method").set_value(method).run()
            assert not at.exception and not at.error and not at.warning, (name, method)
            assert "agree" in at.success[0].value, name
            assert ("KVL" in _code(at)) == (method == "Mesh Analysis"), name


def test_mistakes_are_explained_and_can_be_corrected() -> None:
    at = _write(_open(), "V1 1 0 10\nR1 1 0 0")
    assert not at.exception and len(at.error) == 1
    assert "strictly greater than zero" in at.error[0].value

    _write(at, "")
    assert not at.exception and not at.error and at.info

    # Any example can be loaded to start over
    _load(at, FIRST_EXAMPLE)
    assert not at.error and at.success


def test_clicking_solve_right_after_typing_keeps_the_circuit() -> None:
    """Typing and the click reach the page together, after an example was loaded."""
    at = _load(_open(), "Wheatstone bridge")
    at.text_area(key="netlist_box").set_value("V1 1 0 9\nR1 1 0 3k")
    at.button[0].click().run()
    assert at.text_area(key="netlist_box").value == "V1 1 0 9\nR1 1 0 3k"
    assert "9 V" in at.table[0].value.to_string()


def test_real_disagreement_between_the_methods_is_reported() -> None:
    at = _write(_open(), STIFF_NETLIST)
    assert not at.exception and not at.success
    assert "do not agree" in at.warning[0].value


def test_circuit_that_mesh_cannot_solve_still_gets_an_answer() -> None:
    # K5: every node is joined to every other one, so it cannot be drawn without crossings
    pairs = [(a, b) for a in range(5) for b in range(a + 1, 5)]
    lines = [f"R{i} {a} {b} 1k" for i, (a, b) in enumerate(pairs, start=1)]
    at = _write(_open(), "\n".join(["V1 1 0 5", *lines]))
    assert not at.exception and not at.error
    assert at.success and "agree" not in at.success[0].value
    at.radio(key="method").set_value("Mesh Analysis").run()
    assert not at.exception and "Nodal Analysis instead" in at.error[0].value


def test_custom_loops_are_kept_when_switching_methods() -> None:
    at = _write(_open(), "V1 1 0 9\nRa 1 2 1k\nRb 2 0 2k")
    at.radio(key="method").set_value("Mesh Analysis").run()
    at.text_area(key="loops_box").set_value("V1 Ra Rb").run()

    at.radio(key="method").set_value("Nodal Analysis").run()
    at.run()  # an extra rerun while the loops box is hidden must not lose it either
    at.radio(key="method").set_value("Mesh Analysis").run()
    assert at.text_area(key="loops_box").value == "V1 Ra Rb"
    assert not at.error

    # A wrong loop is explained in the working, and the answer itself stays
    at.text_area(key="loops_box").set_value("V1 Ra").run()
    assert "Invalid loop" in at.error[0].value and at.success

    # Picking an example clears the loops typed for the last circuit
    _load(at, "Wheatstone bridge")
    assert at.text_area(key="loops_box").value == "" and not at.error


def test_every_matrix_can_be_shown() -> None:
    at = _open()
    few = _code(at).count("RHS (b)")
    at.toggle(key="full_matrices").set_value(True).run()
    assert _code(at).count("RHS (b)") > few


def test_frequency_plot_is_only_there_for_ac_circuits() -> None:
    at = _open()
    assert not at.get("vega_lite_chart")
    _load(at, "AC: band-pass filter")
    assert not at.exception and not at.error
    assert "Frequency plot" in [tab.label for tab in at.tabs]
    assert len(at.get("vega_lite_chart")) == 2
    assert any("4.3 kHz, 5.891 kHz" in item.value for item in at.markdown)
    # Markdown must not turn the * signs of a formula into italics
    assert any(r"2\*pi\*f" in item.value for item in at.caption)

    start = next(box for box in at.text_input if box.label == "From frequency")
    start.set_value("abc").run()
    assert not at.exception and "abc" in at.error[0].value


def test_shared_link_opens_the_same_circuit() -> None:
    netlist = "V1 1 0 9\nR1 1 0 3k"
    at = _open(circuit=netlist)
    assert at.text_area(key="netlist_box").value == netlist
    assert at.success

    _write(at, netlist + "\nR2 1 0 6k")
    assert at.query_params["circuit"] == netlist + "\nR2 1 0 6k"
    _load(at, FIRST_EXAMPLE)
    assert "circuit" not in at.query_params


def test_add_part_form() -> None:
    at = _open()
    at.selectbox(key="part_kind").set_value("Resistor")
    at.text_input(key="part_node1").set_value("2")
    at.text_input(key="part_node2").set_value("0")
    at.text_input(key="part_value").set_value("4k")
    at.button[1].click().run()
    assert not at.exception and not at.error
    assert at.text_area(key="netlist_box").value.endswith("R2 2 0 4k\nR3 2 0 4k")
    assert "6 V" in at.table[0].value.to_string()

    at.text_input(key="part_value").set_value("lots")
    at.button[1].click().run()
    assert not at.exception and "lots" in at.error[0].value
    assert "lots" not in at.text_area(key="netlist_box").value


def test_add_part_names_and_places_the_line() -> None:
    assert add_part("", "Voltage source", " 1 ", "0", "10") == "V1 1 0 10"
    ac = "V1 1 0 AC 5\nr1 1 0 1k\n.AC 50\n.end\n"
    assert add_part(ac, "Resistor", "1", "2", "1k").splitlines()[2:] == [
        "R2 1 2 1k",
        ".AC 50",
        ".end",
    ]
    assert "I1 0 1 AC 2m" in add_part(ac, "Current source", "0", "1", "2m")


@pytest.mark.parametrize(
    ("node1", "node2", "value", "message"),
    [
        ("", "0", "1k", "short name"),
        ("a b", "0", "1k", "short name"),
        ("x", "X", "1k", "must be different"),
        ("1", "0", " ", "for example 1k"),
        ("1", "0", "1 k 2", "1 k 2"),
    ],
)
def test_add_part_explains_mistakes(node1: str, node2: str, value: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        add_part("V1 1 0 5", "Resistor", node1, node2, value)


def test_lines_in_the_help_text_are_valid() -> None:
    """Everything a beginner can copy from the help must work."""
    code = [part for part in HELP_TEXT.split("`")[1::2] if len(part.split()) >= 4 and part[0] != "."]
    assert len(code) == 8
    for line in code:
        extra = "\n.AC 50" if " AC " in line else ""
        support = "\n".join(f"Rx{n} {n} 0 1k" for n in (1, 2, 3))
        source = "" if line.startswith("V1") else "\nV1 9 0 1\nRx9 9 0 1"
        parse_netlist(f"{line}\n{support}{source}{extra}")
