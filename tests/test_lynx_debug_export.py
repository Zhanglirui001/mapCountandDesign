from dataclasses import replace
from io import BytesIO
import json
from types import SimpleNamespace

from PIL import Image
import pytest

from count_and_design.application.ai import BoundingBox, DetectionResult
from count_and_design.application.ai_statistics.element_recognition import (
    Agent3ElementRecognizer, ArrayLayoutPageInput, ElementRecognitionRequest,
    PanelOrientation, TrackerDefinition, build_agent3_debug_payload,
)
from count_and_design.application.ai_statistics.element_recognition.cab_contracts import (
    CabSegment, LynxPageEvidence, MatchedBox, PageRegionImage,
)
from count_and_design.application.ai_statistics.element_recognition.contracts import (
    ElementDetection, ElementPageResult,
)
from count_and_design.application.ai_statistics.models import (
    InvDraft, NodeDraft, RackingEntryDraft, RowDraft, SourceReference,
)
from count_and_design.models.drawing_scale import DrawingScale

pytestmark = pytest.mark.unit


def _recognize(monkeypatch):
    stream = BytesIO()
    Image.new("RGB", (300, 200), "white").save(stream, format="PNG")
    image = stream.getvalue()
    node = NodeDraft(
        "INV1-LBD1", recognition_id="node1", panel_orientation="P-N",
        source=SourceReference(page_number=1, bbox=BoundingBox(0, 0, 80, 100)),
        rows=(RowDraft("Row1", recognition_id="row1"),),
        ocr_string_count=1, has_ocr_string_count=True,
    )
    page = ElementPageResult(1, "INV1", 300, 200, detections=(
        ElementDetection("tracker1", "Tracker", 1, BoundingBox(10, 10, 20, 40), 1, parent_id="node1"),
    ))
    box = MatchedBox("box1", BoundingBox(196, 46, 204, 54), label="INV1-LBD1")
    evidence = LynxPageEvidence(
        1, 300, 200,
        boxes=(box, replace(box, box_id="duplicate", confidence=0.5),
               MatchedBox("unreachable", BoundingBox(206, 6, 214, 14))),
        cluster_regions=(BoundingBox(190, 0, 220, 60),),
        cab_segments=(CabSegment((-10, 50), (200, 50)),),
        scale=DrawingScale(1, 0.5, 300, 200, reference_ticks=((0, 0), (100, 50))),
        region_images=(PageRegionImage("region1", BoundingBox(190, 0, 220, 60), 300, 200, image),),
        debug={"label_box_runs": [{"relations": [{"status": "unmatched", "cost": float("inf")}]}]},
    )
    recognizer = Agent3ElementRecognizer(
        yolo=SimpleNamespace(),
        table_recognizer=SimpleNamespace(recognize=lambda _image: None),
        page_workers=1,
        lynx_provider=SimpleNamespace(recognize=lambda _page: evidence),
    )
    monkeypatch.setattr(recognizer, "_recognize_page", lambda *a, **k: (
        page, InvDraft("INV1", page=1, nodes=(node,)), "LBD", {"page_number": 1},
    ))
    request = ElementRecognitionRequest(
        (ArrayLayoutPageInput(1, image),), (TrackerDefinition("1-STR", 1),),
        project_type="LYNX", default_panel_orientation=PanelOrientation.POSITIVE_NORTH,
    )
    return request, recognizer.recognize(request)


def test_lynx_export_records_actual_inputs_snaps_grouping_and_final_paths(monkeypatch):
    request, result = _recognize(monkeypatch)
    payload = build_agent3_debug_payload(request, result)
    json.dumps(payload, allow_nan=False)
    data = payload["lynx_results"][0]["data"]
    assert data["capture_status"] == "recorded"
    assert data["processing_status"] == "completed"
    assert len(data["input"]["boxes"]) == 3
    process = data["processing"]
    assert process["kept_box_ids"] == ["unreachable", "box1"]
    matches = {item["box_id"]: item for item in process["box_cab_matches"]}
    assert matches["box1"]["accepted"]
    assert matches["box1"]["distance_pixels"] == 0
    assert not matches["unreachable"]["accepted"]
    assert matches["unreachable"]["distance_pixels"] > process["max_snap_pixels"]
    assert process["clustering"]["groups"] == [["unreachable"], ["box1"]]
    assert process["clustering"]["boxes"][0]["nearest_reachable_box_path_pixels"] is None
    assert process["node_box_matches"][0]["method"] == "same_name"
    assert process["node_box_matches"][0]["row_route"]
    node = data["current"]["nodes"][0]
    assert node["associated_box_id"] == process["box_entity_ids"]["box1"]
    assert node["total_cab_length"] == "92.5ft"
    assert node["cab_path"]
    assert data["current"]["scale"]["feet_per_pixel"] == 0.5
    assert data["current"]["cab_segments_ref"] == "input.cab_segments"
    assert "cab_segments" not in data["current"]
    assert data["current"]["trackers"][0]["node_id"] == "node1"
    assert data["region_images"][0]["sha256"]
    assert "png_base64" not in json.dumps(data)
    assert payload["yolo_box_detection_results"][0]["data"]["status"] == "skipped"


def test_lynx_export_keeps_current_review_separate_from_original_processing(monkeypatch):
    request, result = _recognize(monkeypatch)
    inv = result.reviewed_tree.invs[0]
    node = replace(inv.nodes[0], special_row=1.25, total_cab_length="81ft", manual_fields=("rows",),
                   rows=(RowDraft("Edited", racking_entries=(
                       RackingEntryDraft(length_str="-1str", offset_ratio_strings=-1),
                   )),))
    result = replace(
        result,
        reviewed_tree=replace(result.reviewed_tree, invs=(replace(inv, nodes=(node,)),)),
        pages=(replace(result.pages[0], cab_segments=(CabSegment((0, 60), (200, 60)),)),),
    )
    payload = build_agent3_debug_payload(request, result)
    data = payload["lynx_results"][0]["data"]
    assert data["processing_applies_to"] == "original_recognition"
    current = data["current"]["nodes"][0]
    assert current["special_row"] == 1.25
    assert current["total_cab_length"] == "81ft"
    assert current["rows"][0]["racking_entries"][0]["offset_ratio_strings"] == -1
    assert "cab_segments_ref" not in data["current"]
    assert data["current"]["cab_segments"] != data["input"]["cab_segments"]
    assert "png_base64" not in json.dumps(payload)


def test_old_lynx_result_still_exports_existing_geometry_without_fabricating_trace(monkeypatch):
    request, result = _recognize(monkeypatch)
    payload = build_agent3_debug_payload(request, replace(result, raw={}))
    data = payload["lynx_results"][0]["data"]
    assert data["capture_status"] == "not_recorded_in_this_run"
    assert "processing" not in data
    assert data["current"]["cab_segments"]
    assert data["current"]["boxes"]


def test_provider_trace_keeps_raw_region_confidence_relations_and_ocr_fallback():
    from count_and_design.application.ai.llm.types import LlmCompletionResult
    from count_and_design.application.ai_statistics.element_recognition.drawing_ocr import DrawingOcr, png_bytes
    from count_and_design.application.ai_statistics.element_recognition.lynx_cluster_adapter import RecognizedClusterBoxProvider
    from count_and_design.application.ai_statistics.element_recognition.lynx_providers import CompositeLynxPageProvider
    from count_and_design.application.ai_statistics.element_recognition.page_regions import YoloPageRegionProvider

    calls = []
    def complete(*args, **kwargs):
        calls.append(True)
        return LlmCompletionResult(
            '{"labels":[{"id":0,"text":"INV1-LBD1"}]}', model="fallback-model",
            raw={"model_fallback": {"primary_error": "invalid JSON"}},
        )
    ocr = DrawingOcr(SimpleNamespace(complete_with_images=complete))
    output = {
        "model": {"image": {"width": 100, "height": 50}},
        "detections": {"labels": [{"id": 4, "xyxy": [10, 5, 40, 15]}],
                       "boxes": [{"id": 7, "xyxy": [80, 30, 90, 40], "confidence": 0.9}]},
        "relations": [{"status": "matched", "box_id": 7, "label_id": 4}],
    }
    region = YoloPageRegionProvider("local-model.onnx", label="Cluster", detector=SimpleNamespace(
        detect=lambda _: [DetectionResult("Cluster", 0.87, BoundingBox(100, 20, 300, 120))],
    ))
    provider = CompositeLynxPageProvider(
        regions=region,
        cluster_boxes=RecognizedClusterBoxProvider(ocr, recognizer=SimpleNamespace(recognize=lambda _: output)),
    )
    evidence = provider.recognize(ArrayLayoutPageInput(1, png_bytes(Image.new("RGB", (600, 160), "white"))))
    assert calls == [True]
    assert evidence.cluster_regions[0] == BoundingBox(80, 10, 320, 130)
    assert evidence.boxes[0].label == "INV1-LBD1"
    trace = evidence.debug
    assert trace["cluster_region_detection"]["detections"][0]["confidence"] == 0.87
    run = trace["label_box_runs"][0]
    assert run["relations"] == output["relations"]
    assert run["label_readings"][0]["text"] == evidence.boxes[0].label
    assert run["ocr_batches"][0]["model"] == "fallback-model"
    assert run["ocr_batches"][0]["model_fallback"]["primary_error"] == "invalid JSON"
    assert run["status"] == "completed"


def test_scale_failure_exports_measured_ticks_and_ocr_error():
    from PIL import ImageDraw
    from count_and_design.application.ai_statistics.element_recognition.drawing_ocr import png_bytes
    from count_and_design.application.ai_statistics.element_recognition.lynx_providers import CompositeLynxPageProvider
    from count_and_design.application.ai_statistics.element_recognition.scale_recognition import GraphicScaleProvider

    image = Image.new("RGB", (600, 160), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 30, 540, 54), outline="black", width=2)
    draw.rectangle((40, 30, 165, 54), fill="black")
    draw.rectangle((290, 30, 540, 54), fill="black")
    def fail(*args, **kwargs):
        raise ValueError("unreadable OCR numbers")
    scale = GraphicScaleProvider(
        SimpleNamespace(recognize=lambda _: (BoundingBox(0, 0, 600, 160),)),
        SimpleNamespace(read_scale=fail),
    )
    evidence = CompositeLynxPageProvider(scale=scale).recognize(ArrayLayoutPageInput(1, png_bytes(image)))
    run = evidence.debug["scale_recognition"]["runs"][0]
    assert run["measured_tick_candidates"]
    assert run["status"] == "failed"
    assert "unreadable OCR numbers" in run["error"]
    assert evidence.scale is None


@pytest.mark.parametrize("native", [False, True])
def test_cab_trace_reports_tile_counts_without_copying_each_raw_detection(tmp_path, native):
    from count_and_design.application.ai_statistics.element_recognition.drawing_ocr import png_bytes
    from count_and_design.application.ai_statistics.element_recognition.lynx_providers import TiledCabDetector

    detector = TiledCabDetector(
        "unused.onnx", columns=2, rows=1,
        detector=SimpleNamespace(
            detect=lambda _: [DetectionResult("CAB", 0.2, BoundingBox(5, 10, 20, 12))],
        ),
    )
    debug = {}
    pdf_path = ""
    if native:
        import pypdfium2 as pdfium

        pdf_path = str(tmp_path / "drawing.pdf")
        document = pdfium.PdfDocument.new()
        document.new_page(144, 72).close()
        document.save(pdf_path)
        document.close()
    segments = detector.detect_page(
        ArrayLayoutPageInput(1, png_bytes(Image.new("RGB", (200, 100), "white")), pdf_path),
        debug=debug,
    )
    assert [tile["detection_count"] for tile in debug["tiles"]] == [1, 1]
    assert debug["raw_segment_count"] == 2
    assert debug["merged_segment_count"] == len(segments)
    assert all(tile["page_bounds"][2] <= 200 for tile in debug["tiles"])


@pytest.mark.parametrize(("padding", "expected"), [(0, [0]), (0.025, [0, 1])])
def test_tracker_filter_skips_native_renders_and_falls_back(tmp_path, monkeypatch, padding, expected):
    import pypdfium2 as pdfium
    from count_and_design.application.ai_statistics.element_recognition.drawing_ocr import png_bytes
    from count_and_design.application.ai_statistics.element_recognition.lynx_providers import TiledCabDetector

    monkeypatch.setenv("AGENT3_CAB_HULL_PADDING_RATIO", str(padding))
    path = tmp_path / "filtered.pdf"
    with pdfium.PdfDocument.new() as doc:
        doc.new_page(300, 100).close()
        doc.save(str(path))
    page = ArrayLayoutPageInput(1, png_bytes(Image.new("RGB", (600, 200))), str(path))
    detector = TiledCabDetector("unused.onnx", columns=3, rows=1, overlap=0,
                                detector=SimpleNamespace(detect=lambda _: []))
    try:
        for boxes, columns in [((BoundingBox(90, 20, 190, 40),), expected), ((), [0, 1, 2])]:
            debug = {}
            detector.detect_page(page, debug=debug, tracker_boxes=boxes)
            assert [tile["column"] for tile in debug["tiles"]] == columns
            assert debug["rendering"]["render_calls"] == len(columns)
    finally:
        detector.close()


def test_cab_cache_is_document_scoped_and_invalidates_on_model_change(tmp_path, monkeypatch):
    from count_and_design.application.ai_statistics.element_recognition.lynx_providers import TiledCabDetector

    model = tmp_path / "cab.onnx"
    model.write_bytes(b"v1")
    pdf = tmp_path / "page.pdf"
    pdf.write_bytes(b"pdf")
    page = ArrayLayoutPageInput(1, b"preview", str(pdf), {"_cache_dir": tmp_path})
    calls = []
    detector = TiledCabDetector(model)
    segments = (CabSegment((1, 2), (3, 4)),)

    def recognize(*args):
        calls.append(1)
        return segments

    monkeypatch.setattr(detector, "_detect_pdf", recognize)
    try:
        assert detector.detect_page(page) == segments
        debug = {}
        assert detector.detect_page(page, debug=debug) == segments
        assert debug["cache_hit"] and len(calls) == 1
        model.write_bytes(b"new weights")
        assert detector.detect_page(page) == segments
        assert len(calls) == 2
    finally:
        detector.close()


def test_hull_connects_disjoint_boxes_without_scanning_the_bounding_rectangle():
    from count_and_design.application.ai_statistics.element_recognition.cab_rendering import (
        CabTilePlan, array_boxes,
    )
    first = ("Node", BoundingBox(10, 10, 20, 20))
    last = ("Tracker", BoundingBox(280, 280, 290, 290))
    assert not array_boxes([first])
    assert not array_boxes([last])
    boxes = array_boxes([first, last, ("Box", BoundingBox(1, 1, 299, 299))])
    plan = CabTilePlan(boxes, 0, width=300, height=300, output_width=300, output_height=300,
                       columns=3, rows=3, scale=1, overlap=0, max_tile_pixels=10000)
    initial = plan.take()
    assert {(0, 0), (1, 1), (2, 2)} <= initial
    assert not {(0, 2), (2, 0)} & initial
    plan.follow((1, 1), [(BoundingBox(101, 101, 199, 199), 1.0)])
    assert not plan.pending
    plan.follow((1, 1), [(BoundingBox(190, 100, 200, 110), 1.0)])
    assert plan.take() == {(0, 2)}


def test_cab_follows_edges_until_no_more_seams_and_never_repeats_a_tile(tmp_path):
    import pypdfium2 as pdfium
    from count_and_design.application.ai_statistics.element_recognition.drawing_ocr import png_bytes
    from count_and_design.application.ai_statistics.element_recognition.lynx_providers import TiledCabDetector

    path = tmp_path / "seams.pdf"
    with pdfium.PdfDocument.new() as doc:
        doc.new_page(400, 100).close()
        doc.save(str(path))

    calls = []

    def detect(image):
        calls.append(image.size)
        # The first two tiles continue right. The third only points back.
        x = image.width - 5 if len(calls) < 3 else 1
        return [DetectionResult("CAB", 0.9, BoundingBox(x, 30, x + 3, 34))]

    page = ArrayLayoutPageInput(1, png_bytes(Image.new("RGB", (400, 100))), str(path))
    detector = TiledCabDetector("unused.onnx", columns=4, rows=1, overlap=10, dpi=72,
                                detector=SimpleNamespace(detect=detect))
    debug = {}
    try:
        detector.detect_page(page, debug=debug, tracker_boxes=(BoundingBox(10, 10, 60, 80),))
    finally:
        detector.close()
    assert debug["tile_rounds"] == [1, 1, 1]
    assert debug["rendering"]["render_calls"] == debug["selected_tile_count"] == 3
    assert [tile["column"] for tile in debug["tiles"]] == [0, 1, 2]


def test_cab_receives_rescaled_cached_array_boxes_without_second_tracker_call(monkeypatch):
    from count_and_design.application.ai_statistics.element_recognition.drawing_ocr import png_bytes
    from count_and_design.application.ai_statistics.element_recognition.lynx_providers import (
        CompositeLynxPageProvider, TiledCabDetector,
    )

    called = []
    cab = TiledCabDetector("unused.onnx", detector=SimpleNamespace())

    def capture(page, *, tracker_boxes, **kwargs):
        called.append(tracker_boxes)
        return ()

    monkeypatch.setattr(cab, "detect_page", capture)
    tracker = SimpleNamespace(detections=[
        DetectionResult("Node", 0.99, BoundingBox(40, 20, 240, 300)),
        DetectionResult("Tracker", 0.99, BoundingBox(60, 40, 80, 160)),
    ])
    page = ArrayLayoutPageInput(1, png_bytes(Image.new("RGB", (300, 200))), "unused.pdf",
                                {"tracker": tracker, "tracker_size": (600, 400)})
    recognizer = Agent3ElementRecognizer(
        yolo=SimpleNamespace(), table_recognizer=SimpleNamespace(recognize=lambda _: None),
        node_ocr=SimpleNamespace(parse_file=lambda *args, **kw: SimpleNamespace(markdown="INV1-LBD1", raw={})),
        lynx_provider=CompositeLynxPageProvider(cab=cab), page_workers=1,
    )
    recognizer.recognize(ElementRecognitionRequest(
        (page,), (TrackerDefinition("1-STR", 1),), project_type="LYNX Plus Cluster",
    ))
    assert called == [(BoundingBox(20, 10, 120, 150), BoundingBox(30, 20, 40, 80))]
