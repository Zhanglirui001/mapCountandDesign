import pickle
from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw
from PySide6.QtCore import Qt

from count_and_design.application.ai.types import BoundingBox
from count_and_design.application.ai_statistics.element_recognition.cab_contracts import (
    PageRegionImage,
)
from count_and_design.application.ai_statistics.element_recognition.contracts import (
    ArrayLayoutPageInput,
    ElementDetection,
    ElementPageResult,
    ElementRecognitionResult,
)
from count_and_design.application.ai_statistics.element_recognition.drawing_ocr import (
    png_bytes,
)
from count_and_design.application.ai_statistics.element_recognition.lynx_cluster_adapter import (
    RecognizedClusterBoxProvider,
)
from count_and_design.application.ai_statistics.element_recognition.lynx_providers import (
    CompositeLynxPageProvider,
)
from count_and_design.application.ai_statistics.element_recognition.page_regions import (
    expand_cluster_regions,
)
from count_and_design.application.ai_statistics.models import ReviewedTree
from count_and_design.gui.views.ai_statistics.pages.element_recognition import (
    DetectionCanvas,
)

pytestmark = pytest.mark.integration


def test_pdf_region_is_retained_at_native_resolution_even_when_label_provider_fails(
    tmp_path,
):
    import pypdfium2 as pdfium

    path = tmp_path / "native.pdf"
    document = pdfium.PdfDocument.new()
    document.new_page(72, 72).close()
    document.save(path)
    document.close()
    image = png_bytes(Image.new("RGB", (72, 72), "white"))
    region = BoundingBox(10, 10, 20, 20)

    def fail(*args, **kwargs):
        raise ValueError("label service unavailable")

    provider = CompositeLynxPageProvider(
        regions=SimpleNamespace(recognize=lambda _: (region, region)),
        cluster_boxes=SimpleNamespace(recognize=fail),
        region_dpi=600,
    )
    evidence = provider.recognize(ArrayLayoutPageInput(1, image, str(path)))
    assert len(evidence.region_images) == 1  # duplicate ROI rendered once
    patch = evidence.region_images[0]
    # PDFium's crop rounding can trim one native pixel.
    assert patch.image_width == pytest.approx(100, abs=1)
    assert patch.image_height == pytest.approx(100, abs=1)
    assert patch.bounds.x1 == pytest.approx(9)
    assert patch.bounds.y1 == pytest.approx(9)
    # Position the retained pixels at their true PDF extent instead of
    # stretching a rounded bitmap back onto the requested 12-point region.
    assert patch.bounds.x2 == pytest.approx(9 + patch.image_width * 72 / 600)
    assert patch.bounds.y2 == pytest.approx(9 + patch.image_height * 72 / 600)
    with Image.open(BytesIO(patch.png_bytes)) as retained:
        assert retained.size == (patch.image_width, patch.image_height)
    assert any(d.component == "label_box" and d.detail == "label service unavailable"
               for d in evidence.diagnostics)


def test_region_images_survive_worker_pickle_and_json_keeps_only_metadata():
    region = PageRegionImage(
        "roi",
        BoundingBox(10, 20, 30, 40),
        200,
        200,
        png_bytes(Image.new("RGB", (200, 200), "blue")),
    )
    page = ElementPageResult(1, "INV1", 100, 100, region_images=(region,))
    result = pickle.loads(
        pickle.dumps(ElementRecognitionResult(ReviewedTree(), pages=(page,)))
    )
    assert result.pages[0].region_images[0].png_bytes == region.png_bytes
    serialized = result.to_dict()["pages"][0]["region_images"][0]
    assert serialized["image_width"] == 200
    assert "png_bytes" not in serialized


@pytest.mark.parametrize(
    "box,expected",
    [
        (BoundingBox(10, 20, 110, 70), BoundingBox(0, 15, 120, 75)),
        (BoundingBox(0, 0, 20, 10), BoundingBox(0, 0, 22, 11)),
        (BoundingBox(80, 90, 100, 100), BoundingBox(78, 89, 100, 100)),
    ],
)
def test_cluster_margin_is_ten_percent_per_axis_and_clipped_to_page(box, expected):
    width = 200 if box.x2 > 100 else 100
    assert expand_cluster_regions((box,), width, 100) == (expected,)


def test_cluster_inference_and_preview_share_expanded_region_and_keep_edge_box():
    image = Image.new("RGB", (100, 100), "white")
    ImageDraw.Draw(image).rectangle((40, 25, 41, 27), fill="black")
    original = BoundingBox(20, 20, 40, 40)

    def recognize(data):
        with Image.open(BytesIO(data)) as crop:
            assert crop.size == (24, 24)  # one 10% expansion, with no extra padding
            assert crop.getpixel((22, 7)) == (
                0,
                0,
                0,
            )  # Box lies outside the original ROI
        return {
            "model": {"image": {"width": 24, "height": 24}},
            "detections": {"boxes": [{"id": 0, "xyxy": [22, 7, 23, 9]}], "labels": []},
            "relations": [],
        }

    adapter = RecognizedClusterBoxProvider(
        SimpleNamespace(read_labels=lambda *_: pytest.fail("unexpected OCR")),
        recognizer=SimpleNamespace(recognize=recognize),
    )
    provider = CompositeLynxPageProvider(
        regions=SimpleNamespace(recognize=lambda _: (original,)), cluster_boxes=adapter
    )
    evidence = provider.recognize(ArrayLayoutPageInput(1, png_bytes(image)))
    assert evidence.cluster_regions == (BoundingBox(18, 18, 42, 42),)
    assert evidence.boxes[0].bbox == BoundingBox(40, 25, 41, 27)
    assert evidence.region_images[0].bounds == evidence.cluster_regions[0]
    assert evidence.region_images[0].image_width == 24


def test_high_resolution_region_is_placed_under_detections_in_existing_canvas(qapp):
    image = png_bytes(Image.new("RGB", (200, 100), "white"))
    patch = PageRegionImage(
        "roi",
        BoundingBox(20, 30, 120, 80),
        1000,
        500,
        png_bytes(Image.new("RGB", (1000, 500), "red")),
    )
    detection = ElementDetection("box:1", "Box", 1, BoundingBox(30, 40, 50, 60), 1)
    page = ElementPageResult(
        1, "INV1", 200, 100, detections=(detection,), region_images=(patch,)
    )
    canvas = DetectionCanvas()
    canvas.show_page(image, page)
    overlay = next(
        i for i in canvas.scene().items() if i.data(1) == "cluster_region_image"
    )
    assert overlay.pixmap().width() == 1000
    assert overlay.sceneBoundingRect().x() == pytest.approx(20)
    assert overlay.sceneBoundingRect().y() == pytest.approx(30)
    assert overlay.sceneBoundingRect().width() == pytest.approx(100)
    assert overlay.sceneBoundingRect().height() == pytest.approx(50)
    assert overlay.acceptedMouseButtons() == Qt.MouseButton.NoButton
    assert overlay.zValue() < canvas._rects["box:1"].zValue()
    canvas.scale(3, 3)
    transform = canvas.transform()
    canvas.show_page(image, page)
    assert overlay.scene() == canvas.scene()
    assert canvas.transform() == transform
    canvas.select_entity("box:1")
    assert canvas.scene().selectedItems()[0].data(0) == "box:1"
    # New native pixels invalidate the scene even with unchanged boxes/bounds.
    changed = replace(patch, png_bytes=png_bytes(Image.new("RGB", (1000, 500), "blue")))
    canvas.show_page(image, replace(page, region_images=(changed,)))
    current = next(
        i for i in canvas.scene().items() if i.data(1) == "cluster_region_image"
    )
    assert current.pixmap().toImage().pixelColor(0, 0).blue() == 255
    canvas.close()
