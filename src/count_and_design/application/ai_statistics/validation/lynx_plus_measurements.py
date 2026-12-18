"""Normalize Agent3 and LYNX Plus layout CAB length fields for Agent4."""

from __future__ import annotations

from decimal import Decimal

from ....models.length import DimensionError, Length, LengthError
from ..models import AutoMetric, NodeDraft


def parse_cab_length_to_feet(expression: str) -> float | None:
    """Parse any Agent3 length expression to feet (same rules as ``Length`` / CAB UI)."""

    text = expression.strip()
    if not text:
        return None
    try:
        return Length(text).to_ft()
    except (LengthError, DimensionError, ValueError):
        return None


def format_cab_measurement_display(measurement: str | AutoMetric | None) -> str:
    """Show Agent3 length expressions unchanged; format AutoMetric like Agent3 ``_feet``."""

    if measurement is None or measurement == "":
        return ""
    if isinstance(measurement, str):
        return measurement.strip()
    if isinstance(measurement, AutoMetric):
        text = format(Decimal(f"{measurement.value:.12g}"), "f")
        normalized = text.rstrip("0").rstrip(".") if "." in text else text
        return normalized + "ft"
    return ""


def cab_field_shows_auto(node: NodeDraft, field_name: str) -> bool:
    """True when Agent4 may show the Auto badge on one CAB column."""

    if field_name in node.manual_fields:
        return False
    if node.cab_status != "auto":
        return False
    return True


def cab_metric_value(
    measurement: str | AutoMetric | None,
    *,
    cab_auto: bool,
) -> tuple[float | None, bool]:
    """Return (feet, is_auto) for layout validation and export."""

    if measurement is None or measurement == "":
        return None, cab_auto
    if isinstance(measurement, AutoMetric):
        return measurement.value, measurement.is_auto and cab_auto
    if isinstance(measurement, str):
        parsed = parse_cab_length_to_feet(measurement)
        if parsed is not None:
            return parsed, cab_auto
    return None, False


def format_special_row_display(value: float | str) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, float):
        text = f"{value:.12g}"
        return text.rstrip("0").rstrip(".") if "." in text else text
    return str(value)


def node_has_lynx_plus_layout(node: NodeDraft) -> bool:
    return bool(
        node.associated_box
        or node.total_cab_length
        or node.total_horizontal_cab_length
        or node.total_vertical_cab_length
        or node.rows_crossed is not None
    )
