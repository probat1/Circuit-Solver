"""SPICE value parser and human-friendly formatting of numbers, units, and equation terms.

Supported SPICE suffixes (case-insensitive):
    p   = 1e-12 (pico)
    n   = 1e-9  (nano)
    u   = 1e-6  (micro, also written with the micro sign)
    m   = 1e-3  (milli)
    k   = 1e3   (kilo)
    meg = 1e6   (mega)  -- checked before 'm' and 'g'
    g   = 1e9   (giga)

In DC analysis every quantity is a float. In AC analysis every quantity is a complex
phasor, printed as magnitude and angle.
"""

import cmath
import math

# Ordered so 'meg' is checked before single-letter 'g' or 'm'.
SUFFIX_LIST: list[tuple[str, float]] = [
    ("meg", 1e6),
    ("p", 1e-12),
    ("n", 1e-9),
    ("u", 1e-6),
    ("m", 1e-3),
    ("k", 1e3),
    ("g", 1e9),
]

# Unit words that may follow a value, longest first (compared in lower case).
UNIT_WORDS: dict[str, tuple[str, ...]] = {
    "V": ("volts", "volt", "v"),
    "A": ("amps", "amp", "a"),
    "Ohm": ("ohms", "ohm", "\u03c9"),  # lower-case omega is the lower case of the Ohm sign
    "F": ("farads", "farad", "f"),
    "H": ("henrys", "henry", "h"),
    "Hz": ("hz",),
}


def _parse_number(lowered: str) -> float | None:
    """Parse a lower-case number with an optional suffix, or return None if it is not one."""
    candidates = [(lowered, 1.0)]
    for suffix, multiplier in SUFFIX_LIST:
        if lowered.endswith(suffix):
            candidates.append((lowered[: -len(suffix)].strip(), multiplier))
            break
    for number_part, multiplier in candidates:
        try:
            result = float(number_part) * multiplier
        except ValueError:
            continue
        if math.isfinite(result):
            return result
    return None


def parse_value(text: str, unit: str = "") -> float:
    """Convert a number string with an optional SPICE suffix (and unit) into a float.

    Examples:
        "10"         -> 10.0
        "2k"         -> 2000.0
        "4.7u"       -> 4.7e-6
        "2meg"       -> 2000000.0
        "10mV", "V"  -> 0.01      (a unit is accepted only when it is the expected one)
    """
    lowered = text.strip().lower().replace("\u00b5", "u").replace("\u03bc", "u")
    if not lowered:
        raise ValueError("Empty numeric value.")

    if "_" not in lowered:  # Python would accept 1_000, but SPICE does not
        result = _parse_number(lowered)
        if result is not None:
            return result
        for word in UNIT_WORDS.get(unit, ()):
            if lowered.endswith(word):
                number_part = lowered[: -len(word)].strip()
                result = _parse_number(number_part)
                if result is not None and word == "f" and number_part[-1].isdigit():
                    raise ValueError(
                        f"'{text}' is unclear: SPICE reads a lone 'f' as femto, not farad. "
                        f"Write the value without it, or use uF, nF or pF."
                    )
                if result is not None:
                    return result
                break

    raise ValueError(
        f"Invalid numeric value '{text}'. Use a number with an optional suffix "
        f"(p, n, u, m, k, meg, g), for example '10', '2k', or '1m'."
    )


def phase_degrees(value: complex) -> float:
    """Return the angle of a phasor in degrees, rounded to 2 decimals, in (-180, 180]."""
    degrees = round(math.degrees(cmath.phase(value)), 2)
    return 180.0 if degrees == -180.0 else degrees + 0.0  # + 0.0 turns -0.0 into 0.0


def format_with_unit(value: float | complex, unit: str, decimals: int = 4) -> str:
    """Format a physical quantity using clean engineering prefixes.

    Values smaller than 1e-12 (1e-15 for power) are shown as 0 to hide floating-point
    rounding dust. Complex phasors are shown as magnitude and angle.
    """
    if isinstance(value, complex):
        magnitude = format_with_unit(abs(value), unit, decimals)
        if magnitude.startswith("0 "):
            return magnitude
        return f"{magnitude} \u2220 {phase_degrees(value):g}\u00b0"

    abs_val = abs(value)
    if abs_val < (1e-15 if unit in ("W", "var") else 1e-12):
        return f"0 {unit}"

    prefixes = [
        (1e9, "G"),
        (1e6, "M"),
        (1e3, "k"),
        (1.0, ""),
        (1e-3, "m"),
        (1e-6, "u"),
        (1e-9, "n"),
        (1e-12, "p"),
        (1e-15, "f"),
    ]
    for scale, prefix in prefixes:
        if abs_val >= scale * 0.999999:
            break

    formatted_num = f"{value / scale:.{decimals}f}".rstrip("0").rstrip(".")
    return f"{formatted_num} {prefix}{unit}"


def format_number(value: float | complex) -> str:
    """Format a plain matrix number: '0.005', or '0.1-0.2j' when it is complex."""
    if isinstance(value, complex):
        size = abs(value)
        real = 0.0 if abs(value.real) < 1e-13 * size else value.real
        imag = 0.0 if abs(value.imag) < 1e-13 * size else value.imag
        if imag == 0.0:
            return format_number(real)
        if real == 0.0:
            return f"{imag:.6g}j"
        return f"{real:.6g}{imag:+.6g}j"
    return "0" if value == 0 else f"{value:.6g}"


def signed_amount(sign: float, value: float | complex, unit: str) -> tuple[float, str]:
    """Turn sign * value into an equation term, so -(-2 A) prints as '+ 2 A'."""
    if isinstance(value, complex):
        return sign, f"({format_with_unit(value, unit)})"
    return (-sign if value < 0 else sign), format_with_unit(abs(value), unit)


def join_terms(terms: list[tuple[float, str]]) -> str:
    """Join (sign, text) terms into a tidy sum such as 'a - b + c'."""
    pieces: list[str] = []
    for sign, text in terms:
        if not pieces:
            pieces.append(f"-{text}" if sign < 0 else text)
        else:
            pieces.append(f"- {text}" if sign < 0 else f"+ {text}")
    return " ".join(pieces) if pieces else "0"
