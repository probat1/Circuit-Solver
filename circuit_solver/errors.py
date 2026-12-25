"""Custom plain-English exceptions for circuit-solver.

All user-facing errors inherit from CircuitError so the CLI and Streamlit app
can catch them cleanly and display helpful messages instead of raw tracebacks.
"""


class CircuitError(Exception):
    """Base exception for any problem with a circuit netlist or solution."""


class ParseError(CircuitError):
    """Raised when a netlist line has invalid syntax or an invalid value."""

    def __init__(self, message: str, line_number: int | None = None) -> None:
        self.line_number = line_number
        self.raw_message = message
        if line_number is not None:
            full_message = f"Line {line_number}: {message}"
        else:
            full_message = message
        super().__init__(full_message)


class ValidationError(CircuitError):
    """Raised when a parsed circuit violates physical or topological rules."""


class SingularMatrixError(CircuitError):
    """Raised when the circuit matrix cannot be uniquely solved."""
