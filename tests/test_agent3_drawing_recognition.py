"""Offline contract checks for native crops, measured scales and label OCR."""

from config_fixtures import config_fixture

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image, ImageDraw

from count_and_design.application.ai.llm.providers.openrouter import (
    OpenRouterLlmProvider,
)
from count_and_design.application.ai.llm.types import LlmServiceError
from count_and_design.application.ai.types import BoundingBox
from count_and_design.application.ai_statistics.element_recognition.cab_contracts import (
    CabSegment,
    LynxPageEvidence,
    MatchedBox,
)
from count_and_design.application.ai_statistics.element_recognition.contracts import (
    ArrayLayoutPageInput,
)
from count_and_design.application.ai_statistics.element_recognition.drawing_ocr import (
    DrawingOcr,
    parse_scale_labels,
    png_bytes,
)
from count_and_design.application.ai_statistics.element_recognition.lynx_cluster_adapter import (
    RecognizedClusterBoxProvider,
)
from count_and_design.application.ai_statistics.element_recognition.lynx_providers import (
    CompositeLynxPageProvider,
    default_lynx_provider,
)
from count_and_design.application.ai_statistics.element_recognition.page_regions import (
    expand_cluster_regions,
    render_page_crop,
)
from count_and_design.application.ai_statistics.element_recognition.scale_recognition import (
    GraphicScaleProvider,
    detect_scale_bars,
    fit_scale,
)
from count_and_design.application.config import OpenRouterLlmConfig
from count_and_design.models.drawing_scale import DrawingScale

pytestmark = pytest.mark.unit


def _scale_image():
    image = Image.new("RGB", (600, 160), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((20, 10, 560, 130), outline="green", width=2)
    draw.rectangle((40, 30, 540, 54), outline="black", width=2)
    draw.rectangle((40, 30, 165, 54), fill="black")
    draw.rectangle((290, 30, 540, 54), fill="black")
    return image


def _page(image=None):
    return ArrayLayoutPageInput(
        2, png_bytes(image or Image.new("RGB", (600, 160), "white"))
    )


def _completion(content):
    return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}


def test_scale_bar_measures_pixels_and_verifies_missing_zero():
    image = _scale_image()
    bars = detect_scale_bars(image)
    assert len(bars) == 1
    assert bars[0].ticks == pytest.approx((40.5, 165.5, 289.5, 539.5), abs=1)
    fit = fit_scale(bars[0].ticks, ((165, 40), (290, 80), (540, 160)))
    assert fit.feet_per_pixel == pytest.approx(0.32, rel=0.005)
    assert fit.zero_inferred
    assert fit.references[0][1] == 0


@pytest.mark.parametrize(
    "labels",
    [
        ((0, 0), (100, 40)),  # Fewer than three printed numbers.
        ((0, 0), (100, 60), (200, 80), (400, 160)),  # Inconsistent intermediate tick.
        ((0, 0), (100, 40), (200, 80)),  # Final endpoint not read.
        ((100, 80), (200, 120), (400, 200)),  # Cannot infer initial zero.
        ((0, 0), (100, 80), (200, 40), (400, 160)),  # Nonmonotonic values.
        ((0, 0), (100, 40), (101, 80), (400, 160)),  # Duplicate tick assignment.
    ],
)
def test_scale_rejects_unsupported_or_inconsistent_readings(labels):
    with pytest.raises(ValueError):
        fit_scale((0, 100, 200, 400), labels)


def test_blank_crop_and_unconfirmed_unit_never_invent_scale():
    with pytest.raises(ValueError, match="No graphic scale"):
        detect_scale_bars(Image.new("RGB", (600, 160), "white"))
    with pytest.raises(ValueError, match="explicit feet"):
        parse_scale_labels('{"unit":"m","labels":[]}', 600)


@pytest.mark.parametrize("primary", ["invalid JSON", "", '{"labels":[]}'])
def test_label_ocr_uses_shared_model_and_fallback_on_unusable_content(
    monkeypatch, primary
):
    provider = OpenRouterLlmProvider(
        config_fixture(OpenRouterLlmConfig, api_key="offline", model="primary", fallback_model="backup")
    )
    responses = [
        _completion(primary),
        _completion('{"labels":[{"id":0,"text":"INV1-LBD01"}]}'),
    ]
    calls = []

    async def post(_client, body):
        calls.append(body)
        return responses.pop(0)

    monkeypatch.setattr(provider, "_post", post)
    assert DrawingOcr(provider).read_labels((Image.new("RGB", (80, 20)),)) == (
        "INV1-LBD01",
    )
    assert [body["model"] for body in calls] == ["primary", "backup"]
    assert calls[0]["messages"] == calls[1]["messages"]


def test_scale_semantic_validation_also_triggers_fallback(monkeypatch):
    provider = OpenRouterLlmProvider(
        config_fixture(OpenRouterLlmConfig, api_key="offline", model="primary", fallback_model="backup")
    )
    good = {
        "unit": "ft",
        "labels": [
            {"x": 165, "value": 40},
            {"x": 290, "value": 80},
            {"x": 540, "value": 160},
        ],
    }
    bad = json.loads(json.dumps(good))
    bad["labels"][1]["value"] = 120
    post = AsyncMock(
        side_effect=[_completion(json.dumps(bad)), _completion(json.dumps(good))]
    )
    monkeypatch.setattr(provider, "_post", post)
    ocr = DrawingOcr(provider)
    bars = detect_scale_bars(_scale_image())
    labels = ocr.read_scale(
        _scale_image(), validate=lambda rows: fit_scale(bars[0].ticks, rows)
    )
    assert labels[1] == (290, 80)
    assert post.call_count == 2
    monkeypatch.setattr(provider, "_post", AsyncMock(return_value=_completion("invalid")))
    with pytest.raises(LlmServiceError, match="fallback model"):
        ocr.read_scale(_scale_image())


def test_scale_provider_restores_crop_coordinates_and_roundtrips_provenance(
    monkeypatch,
):
    from count_and_design.application.ai_statistics.element_recognition import (
        scale_recognition,
    )
    from count_and_design.application.ai_statistics.element_recognition.page_regions import (
        PageCrop,
    )

    # A 600-pixel native crop represents 300 pixels of the original rendered page.
    monkeypatch.setattr(
        scale_recognition,
        "render_page_crop",
        lambda *args, **kwargs: PageCrop(
            _scale_image(), BoundingBox(100, 20, 400, 100)
        ),
    )
    ocr = SimpleNamespace(
        read_scale=lambda image, **kwargs: ((165, 40), (290, 80), (540, 160))
    )
    provider = GraphicScaleProvider(
        SimpleNamespace(recognize=lambda page: (BoundingBox(100, 20, 400, 100),)), ocr
    )
    scale = provider.recognize(_page())
    assert scale.feet_per_pixel == pytest.approx(0.64, rel=0.005)
    assert scale.reference_ticks[0][0] == pytest.approx(120.25, abs=1)
    assert scale.zero_inferred
    assert DrawingScale.from_dict(scale.to_dict()) == scale


def test_native_pdf_crop_uses_same_coordinate_frame(tmp_path):
    import pypdfium2 as pdfium

    path = tmp_path / "drawing.pdf"
    document = pdfium.PdfDocument.new()
    pdf_page = document.new_page(600, 300)
    document.save(path)
    pdf_page.close()
    document.close()
    page = replace(
        _page(Image.new("RGB", (1200, 600), "white")), page_number=1, pdf_path=str(path)
    )
    crop = render_page_crop(page, BoundingBox(100, 80, 500, 240), dpi=288, padding=0)
    try:
        assert crop.image.width == pytest.approx(
            2 * (crop.bounds.x2 - crop.bounds.x1), abs=2
        )
        assert (
            crop.to_page(BoundingBox(0, 0, crop.image.width, crop.image.height))
            == crop.bounds
        )
    finally:
        crop.image.close()


@pytest.mark.parametrize("dpi", [300, 600, 1200, 1800])
def test_native_scale_measures_vector_pdf_instead_of_blank_preview(tmp_path, dpi):
    """Rerender a small fractional-size vector bar; preserve ft/in at each DPI."""
    import math
    import pypdfium2 as pdfium
    import pypdfium2.raw as raw

    path = tmp_path / "scale.pdf"
    document = pdfium.PdfDocument.new()
    pdf_page = document.new_page(600.13, 300.27)
    x, y, width, height, stroke = 100.13, 100.21, 72.37, 4.13, 0.2
    rectangles = [
        (x, y, width, stroke), (x, y + height - stroke, width, stroke),
        (x, y, width / 4, height),
        (x + width / 2, y, width / 4, height),
        (x + width - stroke, y, stroke, height),
    ]
    for bounds in rectangles:
        obj = raw.FPDFPageObj_CreateNewRect(*bounds)
        assert raw.FPDFPageObj_SetFillColor(obj, 0, 0, 0, 255)
        assert raw.FPDFPath_SetDrawMode(obj, raw.FPDF_FILLMODE_WINDING, False)
        raw.FPDFPage_InsertObject(pdf_page, obj)
    assert raw.FPDFPage_GenerateContent(pdf_page)
    document.save(path)
    pdf_page.close()
    document.close()

    # Deliberately blank: cropping/upscaling this preview cannot find the bar.
    page = replace(_page(Image.new("RGB", (601, 301), "white")),
                   page_number=1, pdf_path=str(path))
    region = BoundingBox(95, 190, 180, 205)

    def read_scale(image, **kwargs):
        ticks = detect_scale_bars(image)[0].ticks
        assert len(ticks) == 5
        return tuple(zip(ticks, (0, 40, 80, 120, 160)))

    debug = {}
    provider = GraphicScaleProvider(
        SimpleNamespace(recognize=lambda _: (region,)),
        SimpleNamespace(read_scale=read_scale), dpi=dpi,
    )
    scale = provider.recognize(page, debug=debug)
    assert scale.to_scale_dict()["feet_per_inch"] == pytest.approx(
        160 * 72 / width, rel=0.005,
    )
    assert scale.reference_ticks[-1][0] == pytest.approx(
        (x + width) * 601 / 600.13, abs=0.3,
    )
    run = debug["runs"][0]
    assert run["crop_source"] == "native_pdf"
    assert run["crop_dpi"] == dpi
    # The exact transform must follow the rounded PDFium canvas, including
    # independently rounded crop margins, rather than stretch requested bounds.
    assert run["crop_pixels_per_page_pixel"] == pytest.approx(
        math.ceil(600.13 * dpi / 72) / 601, rel=1e-12,
    )
    if dpi == 1800:
        assert run["crop_size"][0] > 2300


def _cluster_result():
    return {
        "model": {"image": {"width": 100, "height": 50}},
        "detections": {
            "labels": [{"id": 4, "xyxy": [10, 5, 40, 15]}],
            "boxes": [
                {"id": 7, "xyxy": [80, 30, 90, 40], "confidence": 0.9},
                {"id": 8, "xyxy": [40, 30, 50, 40], "confidence": 0.8},
            ],
        },
        "relations": [{"status": "matched", "box_id": 7, "label_id": 4}],
    }


def test_cluster_adapter_reads_text_retains_unmatched_boxes_and_restores_pixels():
    ocr = SimpleNamespace(read_labels=lambda images: ("INV1-LBD01",))
    recognizer = Mock()
    recognizer.provider_name, recognizer.config = "bedrock", None
    recognizer.recognize.return_value = _cluster_result()
    provider = RecognizedClusterBoxProvider(ocr, recognizer=recognizer)
    evidence = provider.recognize(
        _page(),
        regions=expand_cluster_regions(
            (BoundingBox(100, 20, 300, 120), BoundingBox(102, 22, 298, 118)),600,160),
    )
    assert (
        recognizer.recognize.call_count == 1
    )  # Nested duplicate region isn't billed twice.
    assert len(evidence.boxes) == 2
    first = evidence.boxes[0]
    assert first.label == "INV1-LBD01"
    # 10% per side: x=80..320; no extra padding in the inference crop.
    assert first.bbox.x1 == pytest.approx(80 + 0.8 * 240)
    assert first.label_bbox is not None
    assert evidence.boxes[1].label == ""
    assert evidence.diagnostics


def test_cluster_debug_records_model_that_returned_result():
    ocr = SimpleNamespace(read_labels=lambda images: ("INV1-LBD01",))
    recognizer = Mock()
    recognizer.provider_name = "bedrock"
    recognizer.config = SimpleNamespace(model="us.openai.gpt-6.1-erra", region="us-east-1")
    recognizer.recognize.return_value = {
        **_cluster_result(),
        "response_model": "us.anthropic.claude-sonnet-5-5",
        "model_fallback": "us.anthropic.claude-sonnet-5-5",
    }
    provider = RecognizedClusterBoxProvider(ocr, recognizer=recognizer)
    evidence = provider.recognize(_page(), regions=(BoundingBox(100, 20, 300, 120),))
    bedrock = evidence.debug["label_box_runs"][0]["bedrock"]
    assert bedrock["requested_model"] == "us.openai.gpt-6.1-erra"
    assert bedrock["model"] == "us.anthropic.claude-sonnet-5-5"


def test_ocr_failure_retains_cluster_geometry_and_missing_regions_make_no_request():
    recognizer = Mock()
    recognizer.provider_name, recognizer.config = "bedrock", None
    recognizer.recognize.return_value = _cluster_result()
    ocr = SimpleNamespace(read_labels=Mock(side_effect=LlmServiceError("offline")))
    provider = RecognizedClusterBoxProvider(ocr, recognizer=recognizer)
    assert provider.recognize(_page()).boxes == ()
    recognizer.recognize.assert_not_called()
    result = provider.recognize(_page(), regions=(BoundingBox(0, 0, 500, 150),))
    assert len(result.boxes) == 2
    assert any(item.component == "label_ocr" and item.detail == "offline" for item in result.diagnostics)


def test_scale_failure_does_not_erase_boxes_or_cab_and_known_scale_skips_ocr():
    scale = Mock()
    scale.recognize.side_effect = ValueError("unreadable scale")
    cab = SimpleNamespace(detect_page=lambda page: (CabSegment((1, 1), (50, 1)),))
    boxes = SimpleNamespace(
        recognize=lambda page, **kwargs: LynxPageEvidence(
            2, 600, 160, boxes=(MatchedBox("one", BoundingBox(40, 30, 50, 40)),)
        )
    )
    provider = CompositeLynxPageProvider(cluster_boxes=boxes, scale=scale, cab=cab)
    result = provider.recognize(_page())
    assert result.boxes and result.cab_segments
    assert result.scale is None and result.diagnostics
    known = DrawingScale(2, 0.5)
    provider = CompositeLynxPageProvider(
        cluster_boxes=boxes, scale=scale, cab=cab, page_scales=(known,)
    )
    assert provider.recognize(_page()).scale == known
    assert scale.recognize.call_count == 1


def test_default_factory_connects_all_providers_without_network(monkeypatch, tmp_path):
    monkeypatch.setenv("ENV_FILE", str(tmp_path / "absent.env"))
    monkeypatch.delenv("AGENT3_LYNX_EVIDENCE_PATH", raising=False)
    for name in ("AGENT3_CLUSTER_CROP_DPI", "AGENT3_LYNX_CROP_DPI"):
        monkeypatch.delenv(name, raising=False)
    provider = default_lynx_provider()
    assert provider.cluster_boxes is not None
    assert provider.scale is not None
    assert provider.regions is not None
    assert provider.cluster_boxes.ocr is provider.scale.ocr
    # Scale measurement needs finer pixels than the paid Cluster VLM input.
    assert provider.cluster_boxes.dpi == 1200
    assert provider.scale.dpi == 1800


def test_default_factory_reads_cluster_and_scale_crop_dpi_separately(monkeypatch, tmp_path):
    monkeypatch.setenv("ENV_FILE", str(tmp_path / "absent.env"))
    monkeypatch.delenv("AGENT3_LYNX_EVIDENCE_PATH", raising=False)
    monkeypatch.setenv("AGENT3_CLUSTER_CROP_DPI", "720")
    monkeypatch.setenv("AGENT3_LYNX_CROP_DPI", "180")
    provider = default_lynx_provider()
    assert provider.cluster_boxes.dpi == 720
    assert provider.scale.dpi == 180


def test_scale_conversion_uses_actual_crop_size_not_configured_dpi(monkeypatch):
    """改变裁剪 DPI 只改变测量分辨率，换算仍按实际裁剪宽回到页面 PPI。

    ``feet_per_pixel`` 由“英尺/裁剪像素”乘“裁剪宽/原图区域宽”得到。裁剪宽随
    DPI 变化时两者互相抵消，因此同一根尺条在 250 与 600 DPI 下必须得到同一个
    ``feet_per_inch``，并四舍五入到 3 位小数。
    """

    from count_and_design.application.ai_statistics.element_recognition import (
        scale_recognition,
    )
    from count_and_design.application.ai_statistics.element_recognition.scale_recognition import (
        ScaleBar,
    )

    page_ppi = 200.0
    page = SimpleNamespace(
        page_number=1,
        png_bytes=png_bytes(Image.new("RGB", (3000, 1000), "white")),
        pdf_path="drawing.pdf",
        image_width=3000,
        image_height=1000,
    )

    class Regions:
        def recognize(self, _page, debug=None):
            return (BoundingBox(0, 0, 1000, 100),)

    class Ocr:
        def read_scale(self, image, **_kwargs):
            return (
                (0.0, 0.0),
                (image.width / 2.0, 40.00165),
                (float(image.width), 80.0033),
            )

    def fake_render_crop(_page, bounds, *, dpi, padding=0.0):
        width = round((bounds.x2 - bounds.x1) * dpi / page_ppi)
        return SimpleNamespace(
            image=Image.new("RGB", (width, 50), "white"),
            bounds=bounds,
        )

    def fake_detect_bars(image):
        width = float(image.width)
        return (ScaleBar((0.0, width / 2.0, width), 0.0, 1.0),)

    monkeypatch.setattr(scale_recognition, "render_page_crop", fake_render_crop)
    monkeypatch.setattr(scale_recognition, "detect_scale_bars", fake_detect_bars)
    monkeypatch.setattr(
        scale_recognition.GraphicScaleProvider,
        "_page_dpi",
        staticmethod(lambda _page, _width: page_ppi),
    )

    measured = {}
    for dpi in (250, 600):
        provider = GraphicScaleProvider(Regions(), Ocr(), dpi=dpi)
        scale, _region = provider.recognize_with_region(page)
        measured[dpi] = scale

    for scale in measured.values():
        assert scale.feet_per_pixel == 16.001 / page_ppi
        assert scale.to_scale_dict()["feet_per_inch"] == 16.001
        assert scale.to_dict()["feet_per_inch"] == 16.001
        assert DrawingScale.from_dict(scale.to_dict()) == scale
