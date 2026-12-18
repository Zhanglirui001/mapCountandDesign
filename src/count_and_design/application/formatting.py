"""Bounded decimals for measurements the application layer computes.

Agent3 derives lengths in feet, row crossings, and box positions from pixel
geometry.  Those quotients are irrational in practice, so printing them with
str(float) leaks fifteen significant digits into the review UI and into the
statistics tables ("120.53000000000001ft", "4.523809523809524").  Every
measured value the user reads -- and can therefore type back -- is quantized
here to a fixed number of decimals.

The rounding is half-up on the decimal representation of the value, matching
what a user expects from a hand calculation (1.005 -> 1.01); it never formats
the raw binary float, which would repeat 0.30000000000000004-style noise.

Drawing scales use three decimals in feet per inch.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from math import isfinite

#: Decimals shown for measured values: lengths in feet, row crossings, box positions.
MEASUREMENT_DECIMALS = 2

#: Decimals used for recognized drawing scales in feet per inch.
SCALE_DECIMALS = 3


def _quantum(digits: int) -> Decimal:
    return Decimal(1).scaleb(-digits)


def _round_half_up(value: object, digits: int) -> Decimal | None:
    """Return *value* quantized to *digits* decimals, or None when unusable."""

    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not isfinite(number):
        return None
    try:
        rounded = Decimal(str(number)).quantize(
            _quantum(digits), rounding=ROUND_HALF_UP
        )
    except InvalidOperation:
        return None
    if rounded == 0:
        # Drop the sign of "-0.00" so a zero measurement never reads as negative.
        return abs(rounded)
    return rounded


def quantize_measurement(
    value: float | None, digits: int = MEASUREMENT_DECIMALS
) -> float | None:
    """Round a computed measurement to the precision the review UI displays."""

    if value is None:
        return value
    rounded = _round_half_up(value, digits)
    return float(rounded) if rounded is not None else value


def format_measurement(
    value: float | None,
    digits: int = MEASUREMENT_DECIMALS,
    *,
    keep_trailing_zeros: bool = False,
) -> str:
    """Format a rounded measurement, optionally retaining trailing zeros."""

    if value is None:
        return ""
    rounded = _round_half_up(value, digits)
    if rounded is None:
        return str(value)
    text = format(rounded, "f")
    if not keep_trailing_zeros and "." in text:
        text = text.rstrip("0").rstrip(".")
    return text
