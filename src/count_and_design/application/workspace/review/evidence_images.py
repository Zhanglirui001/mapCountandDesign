"""Native PDF region evidence in the existing recognition coordinate frame."""

from ctypes import c_int, sizeof
from math import ceil

import pypdfium2 as pdfium

from ...ai.types import BoundingBox
from ...ai_statistics.pdf_rendering import _RENDER_LOCK


def native_pdf_crop(path, page_number, frame, bounds, max_size):
    """Render only the requested PDF region, rather than enlarge raster pixels."""
    with _RENDER_LOCK:
        document = pdfium.PdfDocument(path)
        try:
            page = document[page_number - 1]
            try:
                width, height = page.get_width(), page.get_height()
                x1, x2 = bounds.x1 * width / frame.image_width, bounds.x2 * width / frame.image_width
                y1, y2 = bounds.y1 * height / frame.image_height, bounds.y2 * height / frame.image_height
                scale = max_size / max(x2 - x1, y2 - y1)
                full_width, full_height = ceil(width * scale), ceil(height * scale)
                # PDFium's render dimensions are signed C ints, a protocol bound.
                int_max = (1 << (sizeof(c_int) * 8 - 1)) - 1
                if max(full_width, full_height) > int_max:
                    raise ValueError("PDF crop is below renderable coordinate precision; use a wider bbox")
                bitmap = page.render(scale=scale, crop=(x1, height - y2, width - x2, y1))
                try:
                    image = bitmap.to_pil().convert("RGB").copy()
                finally:
                    bitmap.close()
                left, top = ceil(x1 * scale), ceil(y1 * scale)
                actual = BoundingBox(
                    left * frame.image_width / full_width, top * frame.image_height / full_height,
                    (left + image.width) * frame.image_width / full_width,
                    (top + image.height) * frame.image_height / full_height,
                )
                return image, actual
            finally:
                page.close()
        finally:
            document.close()
