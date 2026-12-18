"""Parse and serialize Agent4 ``scale`` objects."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dataclasses import dataclass

from ....models.drawing_scale import ScalePpiUnavailable


@dataclass(frozen=True)
class LynxPlusLayoutScale:
    """Legacy LYNX Plus ``scale`` object (single drawing, no page anchor)."""

    pixels_per_inch: float
    feet_per_pixel: float
    feet_per_inch: float


class DrawingScaleError(ValueError):
    """Malformed ``scale`` object in an Agent4 structure payload."""


def drawing_scale_to_dict(scale: LynxPlusLayoutScale) -> dict[str, float]:
    if scale.pixels_per_inch is None:
        # A bare PNG has no physical page size: writing null here would push an
        # invented scale past the Agent4 contract, which requires a positive PPI.
        raise ScalePpiUnavailable(
            "drawing scale has no page PPI; the Agent4 contract needs a real one"
        )
    return {
        "pixels_per_inch": scale.pixels_per_inch,
        "feet_per_pixel": scale.feet_per_pixel,
        "feet_per_inch": scale.feet_per_inch,
    }


def parse_drawing_scale(data: object) -> LynxPlusLayoutScale | None:
    """Return ``None`` when ``scale`` is omitted; reject legacy string values."""

    if data is None:
        return None
    if isinstance(data, str):
        if not data.strip():
            return None
        raise DrawingScaleError(
            "scale must be an object with pixels_per_inch, feet_per_pixel, "
            "and feet_per_inch."
        )
    if not isinstance(data, Mapping):
        raise DrawingScaleError("scale must be an object")

    return LynxPlusLayoutScale(
        pixels_per_inch=_positive_float(data.get("pixels_per_inch"), "pixels_per_inch"),
        feet_per_pixel=_positive_float(data.get("feet_per_pixel"), "feet_per_pixel"),
        feet_per_inch=_positive_float(data.get("feet_per_inch"), "feet_per_inch"),
    )


def _positive_float(value: object, label: str) -> float:
    if value is None or value == "":
        raise DrawingScaleError(f"scale.{label} is required")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise DrawingScaleError(f"scale.{label} must be a number") from exc
    if parsed <= 0:
        raise DrawingScaleError(f"scale.{label} must be greater than zero")
    return parsed


def format_drawing_scale_summary(scale: LynxPlusLayoutScale) -> str:
    return (
        f"PPI {scale.pixels_per_inch:g} · "
        f"{scale.feet_per_pixel:g} ft/px · "
        f"{scale.feet_per_inch:g} ft/in"
    )
