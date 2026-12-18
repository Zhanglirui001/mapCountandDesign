"""MATCHLINE stays opt-in and keeps original evidence independent of geometry."""

from copy import deepcopy
from dataclasses import replace

import pytest

from count_and_design.application.ai.types import BoundingBox, DetectionResult
from count_and_design.application.ai_statistics.models import InvDraft, ReviewedTree
from count_and_design.application.ai_statistics.element_recognition.contracts import (
    ArrayLayoutPageInput, ElementDetection, ElementPageResult, ElementRecognitionRequest,
    ElementRecognitionResult, NodeStringTableRow, PanelOrientation, TrackerDefinition,
)
from count_and_design.application.ai_statistics.element_recognition.matchline import LAYOUTS_KEY, project_geometry
from count_and_design.application.ai_statistics.element_recognition.service import (
    _build_node, replace_table_rows_and_recalculate,
)
from count_and_design.application.workspace.review.corrections import correct_result
from count_and_design.application.workspace.review.correction_schema import SetMatchlineLayout
from count_and_design.application.workspace.review.verification import result_checks

pytestmark = pytest.mark.unit


def layout_operation():
    return SetMatchlineLayout.model_validate({"op": "set_matchline_layout", "page_number": 1, "entity_id": "n1",
            "reason": "Original MATCHLINE captions, column order and boundaries establish continuity",
            "matchline_confirmed": True, "reference_label": "MATCHLINE - CONTINUED ON RIGHT",
            "continuation_label": "MATCHLINE - CONTINUED ON LEFT",
            "reference_line": [.05, .8, .35, .8], "continuation_line": [.6, .1, .9, .1],
            "reference_region": [.05, .1, .35, .8], "continuation_region": [.6, .1, .9, .6],
            "tracker_pairs": [[f"a{i}", f"b{i}"] for i in range(3)]}).model_dump()


def make_split_layout():
    request = ElementRecognitionRequest((ArrayLayoutPageInput(1, b""),), (TrackerDefinition("2-STR", 2, 5),),
                                        expected_inv_names=("INV1",), default_panel_orientation=PanelOrientation.TOWARD_BOX)
    node_box = BoundingBox(50, 100, 350, 800)
    sibling_box = BoundingBox(380, 100, 460, 800)
    trackers = tuple(
        ElementDetection(f"{prefix}{i}", "Tracker", .9, BoundingBox(x + 20*i, y, x + 20*i + 10, end), 1, "n1")
        for prefix, x, y, end in (("a", 100, 600, 800), ("b", 650, 100, 300)) for i in range(3))
    box = ElementDetection("box", "Box", .9, BoundingBox(131, 550, 139, 560), 1, "n1")
    sibling_trackers = tuple(ElementDetection(f"s{i}", "Tracker", .9, BoundingBox(400 + 20*i, 300, 410 + 20*i, 700), 1, "n2")
                             for i in range(2))
    sibling_box_detection = ElementDetection("sbox", "Box", .9, BoundingBox(411, 250, 419, 260), 1, "n2")
    def build(key, bounds, children, boxes, count):
        return _build_node(request.pages[0], key, key, "", DetectionResult("Node", .9, bounds),
                           list(children), boxes, count, request.tracker_definitions, ("str_a",),
                           request.default_panel_orientation, 1)
    node, issues = build("n1", node_box, trackers, [box], 6)
    sibling, sibling_issues = build("n2", sibling_box, sibling_trackers, [sibling_box_detection], 4)
    page = ElementPageResult(1, "INV1", 1000, 1000,
                             (ElementDetection("n1", "Node", .9, node_box, 1),
                              ElementDetection("n2", "Node", .9, sibling_box, 1),
                              *trackers, box, *sibling_trackers, sibling_box_detection),
                             (NodeStringTableRow("n1", 6), NodeStringTableRow("n2", 4)), tuple(issues + sibling_issues))
    return ElementRecognitionResult(ReviewedTree(invs=(InvDraft("INV1", page=1, nodes=(node, sibling)),)),
                                    pages=(page,), raw={"unrelated": "retained"}), request


@pytest.fixture
def split_layout():
    return make_split_layout()


def test_explicit_matchline_fixes_rows_counts_and_box_without_moving_evidence(split_layout):
    before, request = split_layout
    candidate = correct_result(before, request, [layout_operation()])
    node, sibling = candidate.reviewed_tree.invs[0].nodes
    assert [r.name for r in node.rows] == ["Row1", "Row2", "Row3"]
    assert node.special_row == 2.5
    assert node.ocr_string_count == 6
    assert sum(q.tracker_count for q in node.tracker_counts) == 3
    assert sibling == before.reviewed_tree.invs[0].nodes[1]
    assert [(d.entity_id, d.parent_id, d.bbox) for d in candidate.pages[0].detections] == [
        (d.entity_id, d.parent_id, d.bbox) for d in before.pages[0].detections]
    assert candidate.pages[0].table_rows == before.pages[0].table_rows
    assert candidate.raw["unrelated"] == "retained"
    assert LAYOUTS_KEY not in before.raw
    assert node.rows[0].source.raw["matchline_source_ids"] == ["a0", "b0"]
    assert all(a.source.bbox == b.source.bbox for a, b in zip(node.annotations, before.reviewed_tree.invs[0].nodes[0].annotations))
    assert not any(i.code in {"tracker_string_balance_failed", "node_row_pitch_outlier", "tracker_length_outlier"}
                   for i in candidate.all_issues)
    report = type("Report", (), {"passed": True})()
    checks = result_checks(candidate, report, request)
    assert checks["detected_trackers"] == 8
    assert checks["logical_detected_trackers"] == checks["derived_trackers"] == 5
    assert not checks["node_count_mismatches"]
    assert checks["matchline_nodes"][0]["source_tracker_fragments"] == 6
    assert candidate.to_dict()["raw"][LAYOUTS_KEY]["n1"]["matchline_confirmed"] is True


def test_matchline_mapping_survives_table_rebuild_and_can_be_cleared(split_layout):
    before, request = split_layout
    stitched = correct_result(before, request, [layout_operation()])
    rebuilt = replace_table_rows_and_recalculate(stitched, request, 1, stitched.pages[0].table_rows, target_node_id="n1")
    assert rebuilt.reviewed_tree.invs[0].nodes[0].rows == stitched.reviewed_tree.invs[0].nodes[0].rows
    assert rebuilt.reviewed_tree.invs[0].nodes[0].special_row == 2.5
    # A later detection edit uses the saved mapping, rather than reverting to page coordinates.
    updated = correct_result(stitched, request, [{"op": "update_detection", "page_number": 1, "entity_id": "box",
                            "bbox": [.133, .55, .141, .56], "reason": "Refined Box boundary"}])
    assert [r.name for r in updated.reviewed_tree.invs[0].nodes[0].rows] == ["Row1", "Row2", "Row3"]
    cleared = correct_result(stitched, request, [{"op": "clear_matchline_layout", "page_number": 1,
                            "entity_id": "n1", "reason": "Explicitly return to original coordinates"}])
    assert not cleared.raw[LAYOUTS_KEY]
    assert cleared.reviewed_tree.invs[0].nodes[0].rows == before.reviewed_tree.invs[0].nodes[0].rows


def test_offsets_use_continuous_geometry_for_box_on_continuation_side(split_layout):
    before, request = split_layout
    page = before.pages[0]
    moving_box = replace(next(d for d in page.detections if d.entity_id == "box"),
                         bbox=BoundingBox(681, 400, 689, 410), source="codex:box-parent-reviewed")
    before = replace(before, pages=(replace(page, detections=tuple(moving_box if d.entity_id == "box" else d
                                                                   for d in page.detections)),))
    candidate = correct_result(before, request, [layout_operation()])
    node = candidate.reviewed_tree.invs[0].nodes[0]
    # Independent, already-continuous drawing of the same three physical Trackers.
    physical = [ElementDetection(f"full{i}", "Tracker", .9, BoundingBox(100+20*i, 600, 110+20*i, 1000), 1, "n1")
                for i in range(3)]
    oracle, _ = _build_node(request.pages[0], "n1", "n1", "", DetectionResult("Node", .9, BoundingBox(50, 100, 350, 1200)),
                            physical, [replace(moving_box, bbox=BoundingBox(131, 1100, 139, 1110))], 6,
                            request.tracker_definitions, ("str_a",), request.default_panel_orientation, 1)
    assert [r.racking_entries for r in node.rows] == [r.racking_entries for r in oracle.rows]
    assert node.special_row == oracle.special_row == 2.5


def test_changed_fragment_references_require_updating_or_clearing_mapping(split_layout):
    before, request = split_layout
    stitched = correct_result(before, request, [layout_operation()])
    delete = {"op": "delete_detection", "page_number": 1, "entity_id": "b0", "reason": "Original evidence corrected"}
    snapshot = deepcopy(stitched.to_dict())
    with pytest.raises(ValueError, match="Tracker IDs"):
        correct_result(stitched, request, [delete])
    assert stitched.to_dict() == snapshot
    cleared = correct_result(stitched, request, [
        {"op": "clear_matchline_layout", "page_number": 1, "entity_id": "n1", "reason": "Remove superseded mapping"}, delete])
    assert not cleared.raw[LAYOUTS_KEY]
    assert "b0" not in {d.entity_id for d in cleared.pages[0].detections}


def test_full_trackers_are_aligned_but_never_automatically_merged(split_layout):
    before, request = split_layout
    page = before.pages[0]
    before = replace(before, pages=(replace(page, table_rows=(NodeStringTableRow("n1", 12), page.table_rows[1])),))
    operation = {**layout_operation(), "tracker_pairs": []}
    candidate = correct_result(before, request, [operation])
    node = candidate.reviewed_tree.invs[0].nodes[0]
    assert len(node.rows) == 3
    assert sum(q.tracker_count for q in node.tracker_counts) == 6
    assert all(len(r.source.raw["matchline_source_ids"]) == 2 for r in node.rows)
    assert len(candidate.pages[0].detections) == len(before.pages[0].detections)


@pytest.mark.parametrize("change", [
    {"matchline_confirmed": False},
    {"reference_label": "ordinary dashed border"},
    {"continuation_label": "unknown continuation"},
    {"continuation_line": [.6, .1, .9, .2]},
    {"continuation_line": [.6, .1, .95, .1]},
    {"reference_line": [.05, .7, .35, .7]},
    {"reference_region": [.05, .1, .95, .8]},
    {"continuation_region": [.6, .1, .9, .2]},
    {"tracker_pairs": [["a0", "b1"]]},
    {"tracker_pairs": [["a0", "b0"], ["a0", "b1"]]},
    {"tracker_pairs": [["a0", "s0"]]},
    {"tracker_pairs": [["b0", "a0"]]},
    {"tracker_pairs": [["a0", "b0", "b1"]]},
])
def test_uncertain_or_invalid_stitch_is_rejected_atomically(split_layout, change):
    before, request = split_layout
    snapshot = deepcopy(before.to_dict())
    with pytest.raises(ValueError):
        correct_result(before, request, [{**layout_operation(), **change}])
    assert before.to_dict() == snapshot


def test_normal_pages_never_get_matchline_geometry(split_layout):
    before, request = split_layout
    candidate = correct_result(before, request, [{"op": "update_node_properties", "page_number": 1,
        "entity_id": "n1", "box_position": 4, "reason": "Only edit Box position"}])
    assert LAYOUTS_KEY not in candidate.raw
    assert candidate.reviewed_tree.invs[0].nodes[0].rows == before.reviewed_tree.invs[0].nodes[0].rows


def test_vertical_matchlines_and_reverse_continuation(split_layout):
    before, _request = split_layout
    trackers = [d for d in before.pages[0].detections if d.kind == "Tracker" and d.parent_id == "n1"]
    operation = layout_operation()
    layout = {**operation, "image_width": 1000, "image_height": 1000}
    def transpose(box):
        return BoundingBox(box.y1, box.x1, box.y2, box.x2)
    vertical = {**layout}
    for key in ("reference_line", "continuation_line", "reference_region", "continuation_region"):
        x1, y1, x2, y2 = layout[key]
        vertical[key] = [y1, x1, y2, x2]
    projected = project_geometry([replace(d, bbox=transpose(d.bbox)) for d in trackers], [], vertical)
    assert len(projected.trackers) == 3
    assert projected.trackers[0].bbox == BoundingBox(600, 100, 1000, 110)
    reverse = {**layout, "reference_line": layout["continuation_line"], "continuation_line": layout["reference_line"],
               "reference_region": layout["continuation_region"], "continuation_region": layout["reference_region"],
               "tracker_pairs": [[b, a] for a, b in layout["tracker_pairs"]]}
    assert len(project_geometry(trackers, [], reverse).trackers) == 3
