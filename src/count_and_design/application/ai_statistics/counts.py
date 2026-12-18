"""Non-negative drawing counts with decimal-safe arithmetic and JSON numbers."""

from collections.abc import Iterable
from decimal import Decimal, InvalidOperation
import math
import re


Count = int | float
_NUMBER = re.compile(
    r"\+?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
)


def _number(value: Decimal) -> Count:
    return int(value) if value == value.to_integral_value() else float(value)


def parse_count(value: object) -> Count | None:
    """Keep finite, non-negative counts; missing/invalid values stay unknown."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        return None
    text = str(value).strip()
    if not _NUMBER.fullmatch(text):
        return None
    try:
        number = Decimal(text.replace(",", ""))
    except InvalidOperation:
        return None
    if not number.is_finite() or number < 0:
        return None
    result = _number(number)
    if isinstance(result, float) and (not math.isfinite(result) or result == 0 and number != 0):
        return None
    return result


def sum_counts(values: Iterable[Count]) -> Count:
    """Sum decimal representations without binary-float accumulation errors."""
    return _number(sum((Decimal(str(value)) for value in values), Decimal(0)))


def count_difference(left: Count, right: Count) -> Count:
    return _number(Decimal(str(left)) - Decimal(str(right)))


def format_count(value: Count) -> str:
    text = format(Decimal(str(value)), ",f")
    return text.rstrip("0").rstrip(".") if "." in text else text
