"""SPICE engineering suffix parser and human-friendly unit formatter.

Supported SPICE suffixes (case-insensitive):
    p   = 1e-12 (pico)
    n   = 1e-9  (nano)
    u   = 1e-6  (micro)
    m   = 1e-3  (milli)
    k   = 1e3   (kilo)
    meg = 1e6   (mega)  -- checked before 'm' and 'g'
    g   = 1e9   (giga)
"""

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


def parse_value(text: str) -> float:
    """Convert a number string with an optional SPICE suffix into a float.

    Examples:
        "10"   -> 10.0
        "2k"   -> 2000.0
        "1m"   -> 0.001
        "4.7u" -> 4.7e-6
        "2meg" -> 2000000.0
    """
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Empty numeric value.")

    # First, try plain float or scientific notation (e.g. "10", "-2.5", "1e-3").
    try:
        plain_val = float(cleaned)
        if not math.isfinite(plain_val):
            raise ValueError(f"Non-finite value '{text}'.")
        return plain_val
    except ValueError:
        pass

    lowered = cleaned.lower()
    for suffix, multiplier in SUFFIX_LIST:
        if lowered.endswith(suffix):
            number_part = lowered[: -len(suffix)].strip()
            if not number_part:
                break
            try:
                base_val = float(number_part)
            except ValueError:
                break
            result = base_val * multiplier
            if not math.isfinite(result):
                raise ValueError(f"Value '{text}' is out of range.")
            return result

    raise ValueError(
        f"Invalid numeric value '{text}'. Use a number with an optional suffix "
        f"(p, n, u, m, k, meg, g), for example '10', '2k', or '1m'."
    )


def format_with_unit(value: float, unit: str, decimals: int = 4) -> str:
    """Format a physical quantity using clean engineering prefixes.

    Values smaller than 1e-12 in magnitude are shown as 0 to hide floating-point
    rounding dust (such as -1.1e-16 A in a balanced bridge).
    """
    if abs(value) < 1e-12:
        return f"0 {unit}"

    abs_val = abs(value)
    prefixes = [
        (1e9, "G"),
        (1e6, "M"),
        (1e3, "k"),
        (1.0, ""),
        (1e-3, "m"),
        (1e-6, "u"),
        (1e-9, "n"),
        (1e-12, "p"),
    ]

    chosen_scale = 1.0
    chosen_prefix = ""
    for scale, prefix in prefixes:
        if abs_val >= scale * 0.999999:
            chosen_scale = scale
            chosen_prefix = prefix
            break
    else:
        chosen_scale = 1e-12
        chosen_prefix = "p"

    scaled = value / chosen_scale
    formatted_num = f"{scaled:.{decimals}f}".rstrip("0").rstrip(".")
    if formatted_num == "-0":
        formatted_num = "0"
    return f"{formatted_num} {chosen_prefix}{unit}"
