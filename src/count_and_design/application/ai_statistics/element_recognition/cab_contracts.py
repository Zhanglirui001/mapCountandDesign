"""Integration boundary for Cluster/Label-Box, CAB and per-page scale providers.

All coordinates are in the original rendered page, never crop-local pixels.
Label-Box providers own geometric association and OCR, returning matched text
to the CAB pipeline. Missing providers leave reviewable issues.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import hypot, isfinite
from typing import Protocol, TYPE_CHECKING

from ...ai.types import BoundingBox
from ....models.drawing_scale import DrawingScale

if TYPE_CHECKING:
    from .contracts import ArrayLayoutPageInput

Point = tuple[float, float]


@dataclass(frozen=True)
class LynxDiagnostic:
    component: str
    detail: str
    error_type: str = "service"
    status_code: int | None = None

    @classmethod
    def from_exception(cls, component: str, error: Exception) -> "LynxDiagnostic":
        return cls(
            component,
            str(error),
            str(getattr(error, "error_type", "service")),
            getattr(error, "status_code", None),
        )


@dataclass(frozen=True)
class CabSegment:
    start: Point
    end: Point

    def __post_init__(self) -> None:
        if any(
            not isfinite(value) for point in (self.start, self.end) for value in point
        ):
            raise ValueError("CAB coordinates must be finite.")
        if self.length <= 1e-9:
            raise ValueError("CAB segments must have positive length.")

    @property
    def length(self) -> float:
        return hypot(self.end[0] - self.start[0], self.end[1] - self.start[1])


@dataclass(frozen=True)
class MatchedBox:
    box_id: str
    bbox: BoundingBox
    label: str = ""
    label_bbox: BoundingBox | None = None
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if (
            any(
                not isfinite(value)
                for value in (self.bbox.x1, self.bbox.y1, self.bbox.x2, self.bbox.y2)
            )
            or self.bbox.x2 <= self.bbox.x1
            or self.bbox.y2 <= self.bbox.y1
        ):
            raise ValueError("Box coordinates must be finite and have positive area.")
        if not isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("Box confidence must be between zero and one.")


@dataclass(frozen=True)
class PageRegionImage:
    """Preview pixels with a placement in the original page scene."""

    region_id: str
    bounds: BoundingBox
    image_width: int
    image_height: int
    png_bytes: bytes = field(repr=False, compare=False)


@dataclass(frozen=True)
class LynxPageEvidence:
    page_number: int
    image_width: int
    image_height: int
    boxes: tuple[MatchedBox, ...] = ()
    cluster_regions: tuple[BoundingBox, ...] = ()
    cab_segments: tuple[CabSegment, ...] = ()
    scale: DrawingScale | None = None
    # Region the scale model detected, in original page pixels. The review
    # canvas draws it so the measured scale can be traced back to the drawing.
    scale_region: BoundingBox | None = None
    diagnostics: tuple[LynxDiagnostic, ...] = ()
    region_images: tuple[PageRegionImage, ...] = ()
    debug: dict[str, object] = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.page_number <= 0 or self.image_width <= 0 or self.image_height <= 0:
            raise ValueError("LYNX page number and image dimensions must be positive.")


class LynxPageProvider(Protocol):
    def recognize(self, page: ArrayLayoutPageInput) -> LynxPageEvidence: ...


class ClusterBoxProvider(Protocol):
    def recognize(
        self, page: ArrayLayoutPageInput, *, regions: tuple[BoundingBox, ...] = ()
    ) -> LynxPageEvidence: ...


class ClusterRegionProvider(Protocol):
    def recognize(self, page: ArrayLayoutPageInput) -> tuple[BoundingBox, ...]: ...


class PageScaleProvider(Protocol):
    def recognize(self, page: ArrayLayoutPageInput) -> DrawingScale | None: ...
