"""Page scale calibration and YOLO-independent graphic scale recognition."""

from dataclasses import replace
from io import BytesIO

from PIL import Image

from ....models.drawing_scale import DrawingScale
from ...ai_statistics.element_recognition.contracts import ArrayLayoutPageInput
from ...ai_statistics.pdf_rendering import page_pixels_per_inch, render_high_resolution_page


def manual_scale(op, page, pdf_path):
    from .correction_schema import SetPageScale

    values = SetPageScale.model_validate(op)
    if (values.feet_per_inch is None) == (values.feet_per_pixel is None):
        raise ValueError("Supply exactly one of feet_per_inch or feet_per_pixel")
    ppi = page_pixels_per_inch(pdf_path, page.page_number - 1, page.image_width) if pdf_path else None
    if values.feet_per_inch is not None and ppi is None:
        raise ValueError("feet_per_inch requires the original PDF page size; use measured feet_per_pixel")
    return DrawingScale(page.page_number,
                        values.feet_per_pixel if values.feet_per_pixel is not None else values.feet_per_inch / ppi,
                        page.image_width, page.image_height, pixels_per_inch=ppi, source="manual:mcp")


def recognize_regions(tasks):
    """Worker-only: immutable page inputs; never access Qt/workflow objects."""
    from ...config import Agent3RuntimeConfig
    from ...ai_statistics.element_recognition.drawing_ocr import DrawingOcr
    from ...ai_statistics.element_recognition.scale_recognition import GraphicScaleProvider

    runtime = Agent3RuntimeConfig.from_env()
    ocr = DrawingOcr()
    results = {}
    for number, pdf_path, width, height, region in tasks:
        data = render_high_resolution_page(pdf_path, number - 1, width=width, height=height)
        with Image.open(BytesIO(data)) as image:
            if image.size != (width, height):
                raise ValueError("Scale recognition dimensions differ from reviewed page")

        class Regions:
            def recognize(self, page):
                return (region,)

        debug = {}
        provider = GraphicScaleProvider(Regions(), ocr, dpi=runtime.agent3_lynx_crop_dpi)
        scale = provider.recognize(ArrayLayoutPageInput(number, data, str(pdf_path)), debug=debug)
        if scale is None:
            raise ValueError("No validated graphic scale found in supplied region")
        results[number] = (replace(scale, source="auto:scale-bar:mcp-region"), region, debug)
    return results
