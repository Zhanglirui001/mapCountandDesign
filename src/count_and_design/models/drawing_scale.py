"""A physical scale tied to the pixels of one rendered drawing page."""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose, isfinite


class ScalePpiUnavailable(ValueError):
    """Raised when a feet-per-inch value is requested without a page PPI.

    A bare PNG has no physical page size, so its PPI cannot be known. Guessing
    one (for example 250) would present an invented physical scale as measured
    data, so the conversion fails instead.
    """


@dataclass(frozen=True)
class DrawingScale:
    page_number: int
    feet_per_pixel: float
    image_width: int = 0
    image_height: int = 0
    pixels_per_inch: float | None = None
    feet_per_inch: float | None = None
    source: str = "auto"
    reference_ticks: tuple[tuple[float, float], ...] = ()
    zero_inferred: bool = False

    def __post_init__(self) -> None:
        if self.page_number <= 0:
            raise ValueError("Scale requires a positive page number.")
        if not isfinite(self.feet_per_pixel) or self.feet_per_pixel <= 0:
            raise ValueError("feet_per_pixel must be finite and positive.")
        if self.image_width < 0 or self.image_height < 0:
            raise ValueError("Scale image dimensions cannot be negative.")
        if any(len(tick) != 2 or any(not isfinite(value) for value in tick) for tick in self.reference_ticks):
            raise ValueError("Scale reference ticks must contain finite pixel/value pairs.")
        if self.pixels_per_inch is not None and (
            not isfinite(self.pixels_per_inch) or self.pixels_per_inch <= 0
        ):
            raise ValueError("pixels_per_inch must be finite and positive.")
        if self.feet_per_inch is not None and (
            not isfinite(self.feet_per_inch) or self.feet_per_inch <= 0
        ):
            raise ValueError("feet_per_inch must be finite and positive.")

    def scale_ratio_denominator(self) -> float | None:
        """Denominator for drawing scale labels such as Excel ``1:N``."""

        if self.feet_per_inch is not None:
            return self.feet_per_inch
        if self.pixels_per_inch is not None:
            return self.feet_per_pixel * self.pixels_per_inch
        return None

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "page": self.page_number,
            "feet_per_pixel": self.feet_per_pixel,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "source": self.source,
        }
        if self.pixels_per_inch is not None:
            result["pixels_per_inch"] = self.pixels_per_inch
        ratio = self.scale_ratio_denominator()
        if ratio is not None:
            result["feet_per_inch"] = ratio
        if self.reference_ticks:
            result["reference_ticks"] = [list(tick) for tick in self.reference_ticks]
            result["zero_inferred"] = self.zero_inferred
        return result

    def to_scale_dict(self) -> dict[str, float]:
        """Return the AI-statistics scale object required by the design docs.

        A stored feet-per-inch value can preserve decimal precision when it
        agrees with the pixel ratio to floating-point precision. A page without
        a PDF physical size has no PPI and cannot be converted.
        """

        if self.pixels_per_inch is None:
            raise ScalePpiUnavailable(
                f"Page {self.page_number} has no PDF page size; "
                "feet per inch cannot be derived without a page PPI."
            )
        pixels_per_inch = self.pixels_per_inch
        feet_per_inch = self.feet_per_pixel * pixels_per_inch
        if self.feet_per_inch is not None and isclose(
            self.feet_per_inch, feet_per_inch, rel_tol=1e-15
        ):
            feet_per_inch = self.feet_per_inch
        return {
            "pixels_per_inch": pixels_per_inch,
            "feet_per_pixel": self.feet_per_pixel,
            "feet_per_inch": feet_per_inch,
        }

    @classmethod
    def from_dict(cls, data: dict) -> DrawingScale:
        return cls(
            page_number=int(data.get("page", data.get("page_number", 0))),
            feet_per_pixel=float(data["feet_per_pixel"]),
            image_width=int(data.get("image_width", 0)),
            image_height=int(data.get("image_height", 0)),
            pixels_per_inch=(
                float(data["pixels_per_inch"])
                if data.get("pixels_per_inch") is not None
                else None
            ),
            feet_per_inch=(
                float(data["feet_per_inch"])
                if data.get("feet_per_inch") is not None
                else None
            ),
            source=str(data.get("source", "auto")),
            reference_ticks=tuple(tuple(map(float, tick)) for tick in data.get("reference_ticks", ())),
            zero_inferred=bool(data.get("zero_inferred", False)),
        )
