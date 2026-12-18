"""Region detection and bounded native PDF crops in original-page coordinates."""

from __future__ import annotations

from count_and_design.application.config import (
    Agent3RuntimeConfig,
)


import math
import os
from dataclasses import dataclass
from io import BytesIO

from PIL import Image

from ...ai.types import BoundingBox
from ...ai.yolo.runtime import OnnxRuntimeYoloDetector


@dataclass
class PageCrop:
    image: Image.Image
    bounds: BoundingBox

    def to_page(self, box: BoundingBox) -> BoundingBox:
        sx = (self.bounds.x2 - self.bounds.x1) / self.image.width
        sy = (self.bounds.y2 - self.bounds.y1) / self.image.height
        return BoundingBox(
            self.bounds.x1 + box.x1 * sx,
            self.bounds.y1 + box.y1 * sy,
            self.bounds.x1 + box.x2 * sx,
            self.bounds.y1 + box.y2 * sy,
        )


def expand_cluster_regions(regions, width: int, height: int):
    """Add 10% of the original width/height on each side, clipped to the page."""
    expanded = []
    for box in regions:
        dx, dy = (box.x2 - box.x1) * 0.1, (box.y2 - box.y1) * 0.1
        bounds = BoundingBox(
            max(0, box.x1 - dx),
            max(0, box.y1 - dy),
            min(width, box.x2 + dx),
            min(height, box.y2 + dy),
        )
        if bounds.x2 <= bounds.x1 or bounds.y2 <= bounds.y1:
            raise ValueError("Cluster region lies outside the rendered page.")
        expanded.append(bounds)
    return tuple(expanded)


def render_page_crop(
    page, bounds: BoundingBox, *, dpi: int | None = None, padding: float | None = None
) -> PageCrop:
    _agent3_runtime_config = Agent3RuntimeConfig.from_env()
    dpi = _agent3_runtime_config.agent3_region_dpi if dpi is None else dpi
    padding = _agent3_runtime_config.agent3_region_padding if padding is None else padding
    if dpi <= 0:
        raise ValueError("Crop DPI must be positive.")
    with Image.open(BytesIO(page.png_bytes)) as preview:
        page_width, page_height = preview.size
        pad = (
            max(2.0, padding * max(bounds.x2 - bounds.x1, bounds.y2 - bounds.y1))
            if padding
            else 0.0
        )
        left, top = (
            max(0, math.floor(bounds.x1 - pad)),
            max(0, math.floor(bounds.y1 - pad)),
        )
        right = min(page_width, math.ceil(bounds.x2 + pad))
        bottom = min(page_height, math.ceil(bounds.y2 + pad))
        if right <= left or bottom <= top:
            raise ValueError("Drawing region lies outside the rendered page.")
        actual_bounds = BoundingBox(left, top, right, bottom)
        if not page.pdf_path:
            return PageCrop(
                preview.crop((left, top, right, bottom)).convert("RGB"), actual_bounds
            )

    import pypdfium2 as pdfium

    from ..pdf_rendering import _RENDER_LOCK

    with _RENDER_LOCK:
        document = pdfium.PdfDocument(page.pdf_path)
        try:
            pdf_page = document[page.page_number - 1]
            try:
                pw, ph = pdf_page.get_width(), pdf_page.get_height()
                px1, py1, px2, py2 = (
                    left * pw / page_width,
                    top * ph / page_height,
                    right * pw / page_width,
                    bottom * ph / page_height,
                )
                render_scale = dpi / 72
                if (px2 - px1) * (py2 - py1) * render_scale ** 2 > 30_000_000:
                    raise ValueError(
                        "Drawing crop exceeds 30 million pixels; reduce crop DPI."
                    )
                bitmap = pdf_page.render(
                    scale=render_scale, crop=(px1, ph - py2, pw - px2, py1)
                )
                try:
                    image = bitmap.to_pil().convert("RGB").copy()
                    # PDFium rounds the full-page canvas and each crop margin
                    # separately. The returned bitmap does not cover exactly
                    # the requested bounds: preserve its actual pixel frame
                    # rather than stretching it back over the requested box.
                    full_width = math.ceil(pw * render_scale)
                    full_height = math.ceil(ph * render_scale)
                    crop_left = math.ceil(px1 * render_scale)
                    crop_top = math.ceil(py1 * render_scale)
                    actual_bounds = BoundingBox(
                        crop_left * page_width / full_width,
                        crop_top * page_height / full_height,
                        (crop_left + image.width) * page_width / full_width,
                        (crop_top + image.height) * page_height / full_height,
                    )
                finally:
                    bitmap.close()
            finally:
                pdf_page.close()
        finally:
            document.close()
    return PageCrop(image, actual_bounds)


class YoloPageRegionProvider:
    def __init__(self, path, *, label: str, detector=None):
        self.label = label
        self.model_path = str(path)
        self.injected_detector = detector is not None
        self.detector = (
            detector
            if detector is not None
            else OnnxRuntimeYoloDetector(
                path,
                labels={0: label},
                confidence=0.25,
            )
        )
        configure = getattr(self.detector, "configure_parallelism", None)
        if callable(configure):
            configure(1, max(1, int(Agent3RuntimeConfig.from_env().agent3_region_threads)))

    def recognize(self, page, *, debug=None) -> tuple[BoundingBox, ...]:
        cached = getattr(page, "preprocessed", {}).get(f"regions:{self.label}")
        if cached is not None:
            if debug is not None:
                debug.update(preprocessed=True, coordinates="original_page_pixels")
            return cached
        with Image.open(BytesIO(page.png_bytes)) as source:
            image = source.convert("RGB")
        try:
            results = self.detector.detect(image)
            if debug is not None:
                debug.update(
                    model_path=self.model_path,
                    coordinates="original_page_pixels",
                    confidence_threshold=None if self.injected_detector else 0.25,
                    detections=[
                        {"bbox": [item.box.x1, item.box.y1, item.box.x2, item.box.y2],
                         "confidence": item.confidence, "class_id": item.class_id}
                        for item in results
                    ],
                )
            return tuple(result.box for result in results)
        finally:
            image.close()
