"""Parse and serialize ``{ value, is_auto }`` measurement fields."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..models import AutoMetric


class AutoMetricError(ValueError):
    """Malformed auto metric object in an Agent4 structure payload."""


def auto_metric_to_dict(metric: AutoMetric) -> dict[str, Any]:
    return {
        "value": metric.value,
        "is_auto": metric.is_auto,
    }


def parse_auto_metric(data: object, label: str) -> AutoMetric | None:
    if data is None:
        return None
    if isinstance(data, (int, float)) and not isinstance(data, bool):
        return AutoMetric(value=float(data), is_auto=False)
    if not isinstance(data, Mapping):
        raise AutoMetricError(f"{label} must be an object with value and is_auto")
    if "value" not in data:
        raise AutoMetricError(f"{label}.value is required")
    try:
        value = float(data["value"])
    except (TypeError, ValueError) as exc:
        raise AutoMetricError(f"{label}.value must be a number") from exc
    is_auto = bool(data.get("is_auto", False))
    return AutoMetric(value=value, is_auto=is_auto)
