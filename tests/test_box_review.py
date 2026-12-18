from dataclasses import replace
from types import SimpleNamespace

import pytest

from count_and_design.application.ai.types import BoundingBox
from count_and_design.application.ai_statistics.models import InvDraft, NodeDraft, ReviewedTree, SourceReference
from count_and_design.application.ai_statistics.element_recognition.contracts import (
    ElementDetection, ElementPageResult, ElementRecognitionRequest, ElementRecognitionResult,
    NodeStringTableRow, PanelOrientation, TrackerDefinition,
)
from count_and_design.application.workspace.review import (
    correct_result,
    current_issues,
    result_checks,
)
from count_and_design.application.ai_statistics.element_recognition.issues import IssueCode, create_issue
from count_and_design.application.ai_statistics.element_recognition.box_review import BOX_REVIEW_CODES

pytestmark = pytest.mark.unit


@pytest.fixture
def drawing():
    boundary = BoundingBox(50, 50, 900, 900)
    node = NodeDraft("Node1", recognition_id="n1", source=SourceReference(page_number=1, bbox=boundary))
    page = ElementPageResult(1, "INV1", 1000, 1000, detections=(
        ElementDetection("n1", "Node", .9, boundary, 1),
        ElementDetection("t1", "Tracker", .9, BoundingBox(100, 100, 400, 125), 1, parent_id="n1"),
        ElementDetection("b1", "Box", .9, BoundingBox(80, 110, 90, 120), 1, parent_id="n1"),
    ), table_rows=(NodeStringTableRow("Node1", 3),))
    result = ElementRecognitionResult(ReviewedTree(invs=(InvDraft("INV1", nodes=(node,)),)), pages=(page,))
    request = ElementRecognitionRequest(pages=(), tracker_definitions=(TrackerDefinition("3-STR", 3),),
                                        default_panel_orientation=PanelOrientation.POSITIVE_NORTH)
    result = correct_result(result, request, [edit("t1", bbox=[.1, .1, .4, .13])])
    return result, request


def edit(entity, **changes):
    return dict(op="update_detection", page_number=1, entity_id=entity,
                reason="Verified symbol geometry and connection in original drawing", **changes)


def checks(result, request):
    return result_checks(result, SimpleNamespace(passed=True), request)


def test_multiple_distinct_boxes_block_completion_and_delete_rebuilds(drawing):
    result, request = drawing
    extra = dict(op="add_detection", page_number=1, kind="Box", bbox=[.2, .2, .21, .21],
                 parent_id="n1", reason="Second symbol visible in original")
    candidate = correct_result(result, request, [extra])
    diagnostics = checks(candidate, request)
    assert "unresolved_box_review" in diagnostics["blockers"]
    assert diagnostics["detected_boxes"] == 2
    issue = next(i for i in candidate.all_issues if i.code == "node_has_multiple_boxes")
    assert issue.level.value == "review_finding"
    added = next(d.entity_id for d in candidate.pages[0].detections if d.entity_id not in {"n1", "t1", "b1"})
    repaired = correct_result(candidate, request, [dict(op="delete_detection", page_number=1,
        entity_id=added, reason="Original establishes a non-equipment mark")])
    assert checks(repaired, request)["status"] == "checks_passed"
    assert len(result.pages[0].detections) == 3


def test_legacy_duplicate_boxes_are_detected_without_rerun_and_clear_after_delete(drawing):
    result, request = drawing
    page = result.pages[0]
    duplicate = replace(page.detections[-1], entity_id="duplicate")
    legacy = replace(result, pages=(replace(page, detections=(*page.detections, duplicate)),))
    overlaps = [i for i in current_issues(legacy) if i.code == "overlapping_box_detections"]
    assert {i.entity_id for i in overlaps} == {"b1", "duplicate"}
    repaired = correct_result(legacy, request, [dict(op="delete_detection", page_number=1,
        entity_id="duplicate", reason="One physical symbol, two detection rectangles")])
    assert not checks(repaired, request)["box_review_queue"]
    assert checks(repaired, request)["detected_boxes"] == 1


def test_external_box_requires_explicit_parent_review_not_just_geometry_edit(drawing):
    result, request = drawing
    page = result.pages[0]
    outside = replace(page.detections[-1], bbox=BoundingBox(910, 110, 920, 120))
    other_bbox = BoundingBox(930, 50, 995, 900)
    inv = result.reviewed_tree.invs[0]
    other_node = NodeDraft("Node2", recognition_id="n2", source=SourceReference(page_number=1, bbox=other_bbox))
    candidate = replace(
        result,
        pages=(replace(page, detections=(*page.detections[:-1], outside,
                                         ElementDetection("n2", "Node", .9, other_bbox, 1))),),
        reviewed_tree=replace(result.reviewed_tree, invs=(replace(inv, nodes=(*inv.nodes, other_node)),)),
    )
    assert "box_parent_review_required" in {i.code for i in current_issues(candidate)}
    moved = correct_result(candidate, request, [edit("b1", bbox=[.916, .11, .926, .12])])
    assert "box_parent_review_required" in {i.code for i in moved.all_issues}
    confirmed = correct_result(moved, request, [edit("b1", parent_id="n1")])
    assert "box_parent_review_required" not in {i.code for i in current_issues(confirmed)}
    assert confirmed.pages[0].detections[2].bbox == moved.pages[0].detections[2].bbox
    assert confirmed.reviewed_tree.invs[0].nodes[0].rows == moved.reviewed_tree.invs[0].nodes[0].rows


def test_external_box_with_unique_parent_clears_legacy_review_warning(drawing):
    result, request = drawing
    page = result.pages[0]
    outside = replace(page.detections[-1], bbox=BoundingBox(910, 110, 920, 120))
    legacy = create_issue(IssueCode.BOX_PARENT_REVIEW_REQUIRED, page_number=1, entity_id="b1", name="Node1")
    candidate = replace(result, pages=(replace(page, detections=(*page.detections[:-1], outside),
                                               issues=(*page.issues, legacy)),))
    assert not checks(candidate, request)["box_review_queue"]
    moved = correct_result(candidate, request, [edit("b1", bbox=[.92, .11, .93, .12])])
    assert not {i.code for i in moved.all_issues} & BOX_REVIEW_CODES
    assert moved.pages[0].detections[-1].parent_id == "n1"


def test_orphan_box_is_reported_even_if_legacy_issue_list_is_empty(drawing):
    result, request = drawing
    page = result.pages[0]
    orphan = replace(page.detections[-1], parent_id="node-on-another-page")
    candidate = replace(result, pages=(replace(page, detections=(*page.detections[:-1], orphan)),))
    assert {i["code"] for i in checks(candidate, request)["box_review_queue"]} == {
        "unassigned_box", "node_has_no_box"}
    repaired = correct_result(candidate, request, [edit("b1", parent_id="n1")])
    assert checks(repaired, request)["status"] == "checks_passed"


def test_missing_box_is_not_resolved_by_manual_position_edit(drawing):
    result, request = drawing
    missing = correct_result(result, request, [dict(op="delete_detection", page_number=1,
        entity_id="b1", reason="Original drawing confirms a false positive")])
    inv = missing.reviewed_tree.invs[0]
    manual = replace(missing, reviewed_tree=replace(missing.reviewed_tree,
                     invs=(replace(inv, nodes=(replace(inv.nodes[0], special_row=1),)),)))
    assert "node_has_no_box" in {i["code"] for i in checks(manual, request)["box_review_queue"]}
    repaired = correct_result(manual, request, [dict(op="add_detection", page_number=1,
        kind="Box", bbox=[.08, .11, .09, .12], parent_id="n1", reason="Located actual symbol in original")])
    assert checks(repaired, request)["status"] == "checks_passed"


def test_lynx_external_cluster_boxes_do_not_use_ibex_parent_checks(drawing):
    result, _ = drawing
    inv = result.reviewed_tree.invs[0]
    node = replace(inv.nodes[0], associated_box_id="b1", associated_box="Cluster1/Box1")
    page = result.pages[0]
    external = replace(page.detections[-1], parent_id="", bbox=BoundingBox(910, 110, 920, 120))
    legacy = create_issue(IssueCode.NODE_HAS_NO_BOX, page_number=1, entity_id="n1", name=node.name)
    actual = create_issue(IssueCode.CAB_PATH_UNREACHABLE, page_number=1, entity_id="n1", name=node.name)
    unmatched = create_issue(IssueCode.BOX_NODE_UNMATCHED, page_number=1, entity_id="extra", name="Box2")
    candidate = replace(result,
        reviewed_tree=replace(result.reviewed_tree, project_type="LYNX", invs=(replace(inv, nodes=(node,)),)),
        pages=(replace(page, detections=(*page.detections[:-1], external)),),
        issues=(legacy, actual, unmatched))
    codes = {issue.code for issue in current_issues(candidate)}
    assert not codes & BOX_REVIEW_CODES
    assert {"cab_path_unreachable", "box_node_unmatched"} <= codes
    assert candidate.pages[0].detections[-1] == external
