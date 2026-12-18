"""Offline end-to-end tests: production geometry, Qt UI, loopback and MCP."""

import asyncio
import base64
from dataclasses import replace
from io import BytesIO
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PIL import Image
from PySide6.QtCore import QSizeF
from PySide6.QtGui import QPageSize, QPainter, QPdfWriter
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget
from count_and_design.gui.views.ai_statistics.tab import AIStatisticsTab

from count_and_design.application.ai.types import BoundingBox
from count_and_design.application.ai_statistics import AIStatisticsWorkflow, FakePageClassificationProvider
from count_and_design.application.ai_statistics.models import (
    InvDraft, NodeDraft, PageClassification, PageClassificationResult,
    ReviewedTree, SourceReference,
)
from count_and_design.application.ai_statistics.element_recognition.contracts import (
    ElementDetection, ElementPageResult, ElementRecognitionResult, NodeStringTableRow, TrackerDefinition,
)
from count_and_design.application.workspace.review import correct_result
from count_and_design.integration.bridge import BridgeServer
from count_and_design.integration.mcp_server import BridgeClient, create_server
try:  # pragma: no cover - the repo has no tests/__init__.py
    from tests.support_workspace import BridgeHarness, make_gui, make_review, make_workspace
except ImportError:  # an installed regular "tests" package shadows the repo directory
    from support_workspace import BridgeHarness, make_gui, make_review, make_workspace


pytestmark = [pytest.mark.integration, pytest.mark.slow]


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def drawing(tmp_path, app):
    path = tmp_path / "drawing.pdf"
    writer = QPdfWriter(str(path))
    writer.setResolution(72)
    writer.setPageSize(QPageSize(QSizeF(1000, 1000), QPageSize.Unit.Point))
    painter = QPainter(writer)
    painter.drawRect(100, 100, 300, 25)
    painter.drawRect(100, 200, 300, 25)
    writer.newPage()
    painter.drawText(100, 100, "Overall Layout")
    painter.end()
    del writer
    return path


def _prepared_workflow(drawing):
    """Build a workflow with a reviewed drawing."""

    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    workflow.load_pdf(drawing, 1)
    workflow.complete_page_classification(PageClassificationResult(
        pages=(PageClassification(1, "Array Layout"),),
    ))
    workflow.configure_element_recognition((TrackerDefinition("3-STR", 3, total_count=2),))
    node_box = BoundingBox(50, 50, 900, 900)
    node = NodeDraft("Node1", recognition_id="n1", source=SourceReference(page_number=1, bbox=node_box),
                     ocr_string_count=6, has_ocr_string_count=True)
    page = ElementPageResult(1, "INV1", 1000, 1000, detections=(
        ElementDetection("n1", "Node", .9, node_box, 1, label="Node1"),
        ElementDetection("t1", "Tracker", .9, BoundingBox(100, 100, 400, 125), 1, parent_id="n1"),
        ElementDetection("b1", "Box", .9, BoundingBox(80, 110, 90, 120), 1, parent_id="n1"),
    ), table_rows=(NodeStringTableRow("Node1", 6),))
    result = ElementRecognitionResult(ReviewedTree(invs=(InvDraft("INV1", nodes=(node,)),)), pages=(page,))
    workflow.complete_element_recognition(result)
    return workflow


@pytest.fixture
def prepared(drawing, tmp_path):
    workflow = _prepared_workflow(drawing)
    # The GUI projection and the review service must share one workspace: a
    # review commit then publishes the event the tab refreshes from.
    vm, tab, _workspace, _gateway, review = make_gui(workflow, tmp_path / "runtime")
    try:
        yield workflow, vm, review
    finally:
        vm.shutdown()
        tab.close()
        tab.deleteLater()


def addition():
    return {"op": "add_detection", "page_number": 1, "kind": "Tracker",
            "bbox": [.1, .2, .4, .225], "parent_id": "n1",
            "reason": "Second separate Tracker visible below the first"}


def _without_polarity_findings(pages):
    """Geometry/structure edits may refresh the derived polarity issue only."""
    code = "node_row_polarity_inconsistent"
    return tuple(replace(p, issues=tuple(i for i in p.issues if i.code != code),
        detections=tuple(replace(d, issues=tuple(i for i in d.issues if i != code))
                         for d in p.detections)) for p in pages)


@pytest.mark.parametrize("route", ["gui", "mcp"])
def test_reviewed_table_resolves_failed_extraction_in_both_edit_routes(prepared, route):
    from count_and_design.application.ai_statistics.element_recognition.issues import IssueCode, create_issue
    from count_and_design.application.ai_statistics.element_recognition.issue_review import with_issues
    from count_and_design.application.ai_statistics.element_recognition.service import replace_table_rows_and_recalculate

    workflow, _, session = prepared
    failure = create_issue(IssueCode.NODE_STRING_TABLE_FAILED, page_number=1,
                           detail="String table recognition failed: no table rows")
    before = session.result()
    before = with_issues(replace(before, pages=(replace(before.pages[0], table_rows=()),)), [failure])
    request = workflow.element_recognition_request_metadata
    if route == "gui":
        updated = replace_table_rows_and_recalculate(before, request, 1, [NodeStringTableRow("Node1", 6)])
    else:
        updated = correct_result(before, request, [{"op": "replace_table_rows", "page_number": 1,
            "rows": [{"node": "Node1", "string_number": 6}], "reason": "Reviewed original schedule"}])
    assert failure not in updated.all_issues
    assert failure not in updated.pages[0].issues
    assert failure.code not in updated.reviewed_tree.invs[0].issues
    # Repairing the table must still report the actual detected-count mismatch.
    assert any(i.code == "tracker_string_balance_failed" for i in updated.all_issues)
    history = updated.raw["resolved_execution_issues"]
    assert history[0]["message"] == failure.message
    assert json.loads(json.dumps(history)) == history


def test_table_repair_receipt_and_saved_audit_clear_active_failure(prepared):
    from count_and_design.application.ai_statistics.element_recognition.issues import IssueCode, create_issue
    from count_and_design.application.ai_statistics.element_recognition.issue_review import with_issues

    workflow, _, session = prepared
    workflow.update_overall_site_orientation("P-N")
    failure = create_issue(IssueCode.NODE_STRING_TABLE_FAILED, page_number=1, detail="empty table")
    workflow.complete_element_recognition(with_issues(session.result(), [failure]))
    evidence = session.evidence(1)["metadata"]["evidence_id"]
    preview = session.preview(session.project_id, session.revision, [{
        "op": "replace_table_rows", "page_number": 1,
        "rows": [{"node": "Node1", "string_number": 6}], "reason": "Verified schedule"}], [evidence])
    receipt = session.apply(session.project_id, session.revision, preview["preview_id"], "repair-table-error")
    assert receipt["preview_matches_published"]
    assert not any(i["code"] == failure.code for i in session.issues(view="flat")["items"])
    audit = json.loads(Path(receipt["audit_path"]).read_text(encoding="utf-8"))
    assert audit["after"]["raw"]["resolved_execution_issues"][0]["code"] == failure.code


def test_matchline_preview_apply_audit_and_revision_guards(prepared):
    from test_matchline_layout import make_split_layout, layout_operation
    workflow, _, session = prepared
    workflow.update_overall_site_orientation("P-N")
    split, request = make_split_layout()
    workflow.configure_element_recognition(request.tracker_definitions,
        default_panel_orientation=request.default_panel_orientation, expected_inv_names=request.expected_inv_names)
    workflow.complete_element_recognition(split)
    evidence = session.evidence(1)["metadata"]
    with pytest.raises(ValueError, match="Evidence missing or stale"):
        session.preview(session.project_id, session.revision, [layout_operation()], ["missing-id"])
    preview = session.preview(session.project_id, session.revision, [layout_operation()], [evidence["evidence_id"]])
    assert preview["changed_nodes"] == ["n1"]
    assert preview["repair_checks"]["logical_detected_trackers"] == 5
    assert len(preview["changed_node_details"][0]["rows"]) == 3
    receipt = session.apply(session.project_id, session.revision, preview["preview_id"], "matchline-layout")
    assert receipt["preview_matches_published"]
    assert receipt["repair_checks"]["matchline_nodes"][0]["physical_trackers"] == 3
    audit = json.loads(Path(receipt["audit_path"]).read_text(encoding="utf-8"))
    assert audit["after"]["raw"]["matchline_layouts"]["n1"]["matchline_confirmed"] is True
    assert "matchline_layouts" not in audit["before"]["raw"]
    assert session.context(stage=2)["matchline_layouts"]["n1"]["tracker_pairs"] == layout_operation()["tracker_pairs"]
    with pytest.raises(ValueError, match="Revision conflict"):
        session.preview(session.project_id, evidence["revision"], [layout_operation()], [evidence["evidence_id"]])


def test_manual_structure_preview_publish_preserves_detection_and_ocr(prepared):
    workflow, vm, session = prepared
    workflow.update_overall_site_orientation("P-N")
    stable = correct_result(session.result(), workflow.element_recognition_request_metadata, [addition()])
    vm.replace_element_result(stable)
    before = session.result()
    node = before.reviewed_tree.invs[0].nodes[0]
    operations = [
        {"op": "replace_node_rows", "page_number": 1, "entity_id": "n1", "reason": "Two entries form one physical row",
         "rows": [{"row_id": node.rows[0].recognition_id, "name": "Row1",
                   "entries": [{"rackings": "3+3 P", "length_str": "1.5L"}]}]},
        {"op": "update_node_properties", "page_number": 1, "entity_id": "n1", "box_position": 2.5,
         "reason": "Box position established by the drawing"},
    ]
    evidence = session.evidence(1)["metadata"]
    assert evidence["nodes"][0]["rows"][0]["row_id"] == node.rows[0].recognition_id
    preview = session.preview(session.project_id, session.revision, operations, [evidence["evidence_id"]])
    assert preview["changed_node_details"][0]["special_row"] == 2.5
    receipt = session.apply(session.project_id, session.revision, preview["preview_id"], "manual-structure")
    assert receipt["preview_matches_published"]
    actual = session.result()
    edited = actual.reviewed_tree.invs[0].nodes[0]
    assert len(edited.rows) == 1
    assert edited.special_row == 2.5
    assert edited.ocr_string_count == node.ocr_string_count == 6
    assert edited.has_ocr_string_count == node.has_ocr_string_count
    assert sum(q.tracker_count for q in edited.tracker_counts) == 2
    assert _without_polarity_findings(actual.pages) == _without_polarity_findings(before.pages)
    assert any(i.code == "node_row_polarity_inconsistent" for i in before.all_issues)
    assert not any(i.code == "node_row_polarity_inconsistent" for i in actual.all_issues)
    assert actual.reviewed_tree.invs[0].name == before.reviewed_tree.invs[0].name
    assert session.summary()["repair_checks"]["derived_trackers"] == 2


def test_local_structure_edits_preserve_siblings_and_manual_offsets(prepared):
    from count_and_design.application.ai_statistics.element_recognition.review import recalculate_node
    from count_and_design.application.ai_statistics.element_recognition.contracts import PanelOrientation
    workflow, _, session = prepared
    request = workflow.element_recognition_request_metadata
    before = correct_result(session.result(), request, [addition()])
    inv = before.reviewed_tree.invs[0]
    node = inv.nodes[0]
    sibling = replace(node, recognition_id="sibling", name="Sibling")
    before = replace(before, reviewed_tree=replace(before.reviewed_tree, invs=(replace(inv, nodes=(*inv.nodes, sibling)),)))
    row_id = node.rows[0].recognition_id
    edited = correct_result(before, request, [
        {"op": "update_racking", "page_number": 1, "entity_id": "n1", "row_id": row_id,
         "entry_index": 0, "length_str": "7.5L", "reason": "Verified manual offset"},
        {"op": "update_node_properties", "page_number": 1, "entity_id": "n1",
         "panel_orientation": "P-S", "offset_snap_step_strings": 0.5, "reason": "Verified Node settings"},
    ])
    actual, other = edited.reviewed_tree.invs[0].nodes
    assert other == sibling
    assert _without_polarity_findings(edited.pages) == _without_polarity_findings(before.pages)
    assert any(i.code == "node_row_polarity_inconsistent" for i in edited.all_issues)
    assert actual.rows[1].recognition_id == node.rows[1].recognition_id
    assert actual.rows[0].racking_entries[0].length_str == "7.5L"
    assert recalculate_node(actual, PanelOrientation.POSITIVE_NORTH, 1,
                            tracker_definitions=request.tracker_definitions).rows[0].racking_entries[0].length_str == "7.5L"
    assert not actual.inherits_panel_orientation and not actual.inherits_offset_snap_step


def test_structure_edits_run_after_geometry_in_same_batch(prepared):
    workflow, _, session = prepared
    candidate = correct_result(session.result(), workflow.element_recognition_request_metadata, [
        {"op": "replace_node_rows", "page_number": 1, "entity_id": "n1", "reason": "Verified physical row",
         "rows": [{"name": "Manual", "entries": [{"rackings": "3+3 N", "length_str": "0mm"}]}]},
        addition(),
        {"op": "update_node_properties", "page_number": 1, "entity_id": "n1", "box_position": 4,
         "reason": "Verified position"},
    ])
    node = candidate.reviewed_tree.invs[0].nodes[0]
    assert [r.name for r in node.rows] == ["Manual"]
    assert node.rows[0].recognition_id.startswith("n1:manual:")
    assert node.special_row == 4
    assert sum(q.tracker_count for q in node.tracker_counts) == 2


def test_box_position_only_keeps_rows_and_gui_rows_are_addressable(prepared):
    from count_and_design.application.ai_statistics.models import RowDraft, RackingEntryDraft
    workflow, vm, session = prepared
    request = workflow.element_recognition_request_metadata
    stable = correct_result(session.result(), request, [addition()])
    inv = stable.reviewed_tree.invs[0]
    original = inv.nodes[0]
    legacy_row = RowDraft("GUI Row", racking_entries=(RackingEntryDraft("3 N", "0mm"),))
    node = replace(original, rows=(*original.rows, legacy_row))
    stable = replace(stable, reviewed_tree=replace(stable.reviewed_tree, invs=(replace(inv, nodes=(node,)),)))
    vm.replace_element_result(stable)
    evidence = session.evidence(1)["metadata"]
    row_id = evidence["nodes"][0]["rows"][-1]["row_id"]
    assert row_id
    boxed = correct_result(stable, request, [{"op": "update_node_properties", "page_number": 1,
        "entity_id": "n1", "box_position": -0.5, "reason": "Verified row coordinate"}])
    assert boxed.reviewed_tree.invs[0].nodes[0].rows == node.rows
    edited = correct_result(boxed, request, [{"op": "update_racking", "page_number": 1,
        "entity_id": "n1", "row_id": row_id, "entry_index": 0, "rackings": "3 P", "reason": "Verified polarity"}])
    assert edited.reviewed_tree.invs[0].nodes[0].rows[-1].racking_entries[0].rackings == "3 P"


def test_replace_rows_reorders_deletes_and_rejects_duplicate_ids(prepared):
    workflow, _, session = prepared
    request = workflow.element_recognition_request_metadata
    stable = correct_result(session.result(), request, [addition()])
    node = stable.reviewed_tree.invs[0].nodes[0]
    def payload(row):
        return {"row_id": row.recognition_id, "name": row.name,
                "entries": [{"rackings": e.rackings, "length_str": e.length_str} for e in row.racking_entries]}
    op = {"op": "replace_node_rows", "page_number": 1, "entity_id": "n1", "reason": "Verified row order",
          "rows": [payload(row) for row in reversed(node.rows)]}
    edited = correct_result(stable, request, [op])
    assert edited.reviewed_tree.invs[0].nodes[0].rows == tuple(reversed(node.rows))
    op["rows"] = [payload(node.rows[1])]
    edited = correct_result(stable, request, [op])
    assert edited.reviewed_tree.invs[0].nodes[0].rows == (node.rows[1],)
    op["rows"] *= 2
    with pytest.raises(ValueError, match="unique Row"):
        correct_result(stable, request, [op])


@pytest.mark.parametrize("edit", [
    {"op": "update_node_properties", "box_position": float("nan")},
    {"op": "update_node_properties", "offset_snap_step_strings": 0},
    {"op": "update_node_properties", "panel_orientation": "unknown"},
    {"op": "update_node_properties"},
    {"op": "replace_node_rows", "rows": [{"row_id": "another-node:row:1", "name": "Row", "entries": []}]},
    {"op": "update_racking", "row_id": "n1:row:1", "entry_index": -1, "length_str": "1L"},
    {"op": "update_racking", "row_id": "n1:row:1", "entry_index": 999, "length_str": "1L"},
    {"op": "update_racking", "row_id": "n1:row:1", "entry_index": 0},
])
def test_invalid_structure_edit_is_atomic(prepared, edit):
    workflow, _, session = prepared
    before = session.result()
    with pytest.raises(ValueError):
        correct_result(before, workflow.element_recognition_request_metadata,
                       [addition(), {"page_number": 1, "entity_id": "n1", "reason": "Verified edit", **edit}])
    assert session.result() is before


def test_box_review_survives_preview_publish_and_export(prepared):
    workflow, _, session = prepared
    workflow.update_overall_site_orientation("P-N")
    evidence = session.evidence(1)["metadata"]["evidence_id"]
    duplicate = {"op": "add_detection", "page_number": 1, "kind": "Box",
                 "bbox": [.08, .11, .09, .12], "parent_id": "n1",
                 "reason": "Reproduce duplicate detection for review"}
    preview = session.preview(session.project_id, session.revision, [addition(), duplicate], [evidence])
    assert "unresolved_box_review" in preview["repair_checks"]["blockers"]
    receipt = session.apply(session.project_id, session.revision, preview["preview_id"], "duplicate-box")
    assert receipt["preview_matches_published"]
    assert receipt["repair_checks"]["box_review_queue"] == preview["repair_checks"]["box_review_queue"]
    summary = session.summary()
    handoff = json.loads(Path(summary["manual_review_path"]).read_text(encoding="utf-8"))
    assert handoff["box_review_queue"] == receipt["repair_checks"]["box_review_queue"]
    assert not summary["repair_complete"]
    evidence = session.evidence(1)["metadata"]
    assert "overlapping_box_detections" in {i["code"] for i in evidence["page"]["issues"]}
    duplicate_id = next(d.entity_id for d in session.result().pages[0].detections
                        if d.kind == "Box" and d.entity_id != "b1")
    deletion = {"op": "delete_detection", "page_number": 1, "entity_id": duplicate_id,
                "reason": "Original drawing establishes one symbol"}
    preview = session.preview(session.project_id, session.revision, [deletion], [evidence["evidence_id"]])
    assert not preview["repair_checks"]["box_review_queue"]
    receipt = session.apply(session.project_id, session.revision, preview["preview_id"], "remove-duplicate-box")
    assert receipt["preview_matches_published"]
    assert not receipt["repair_checks"]["box_review_queue"]
    assert not session.summary()["repair_checks"]["box_review_queue"]


def test_inv_rename_does_not_rebuild_reviewed_rows(prepared):
    workflow, _, session = prepared
    request = workflow.element_recognition_request_metadata
    stable = correct_result(session.result(), request, [addition()])
    inv = stable.reviewed_tree.invs[0]
    reviewed = replace(inv.nodes[0], rows=(replace(inv.nodes[0].rows[0], name="Reviewed row"),
                                          *inv.nodes[0].rows[1:]))
    stable = replace(stable, reviewed_tree=replace(stable.reviewed_tree,
                     invs=(replace(inv, nodes=(reviewed,)),)))
    candidate = correct_result(stable, request, [{"op": "rename_inv", "page_number": 1,
        "name": "PCS-1", "reason": "Read page title"}])
    assert candidate.reviewed_tree.invs[0].nodes[0] == reviewed
    assert candidate.pages[0].detections == stable.pages[0].detections


def test_editing_one_node_preserves_untouched_node_on_same_page(prepared):
    from count_and_design.application.ai_statistics.models import RowDraft
    workflow, _, session = prepared
    before = session.result()
    inv = before.reviewed_tree.invs[0]
    other = replace(inv.nodes[0], recognition_id="n2", name="Node2",
                    rows=(RowDraft("Manually reviewed row", rackings=("3",)),))
    page = replace(before.pages[0], detections=(*before.pages[0].detections,
        ElementDetection("n2", "Node", .9, BoundingBox(500, 500, 900, 900), 1)))
    before = replace(before, pages=(page,), reviewed_tree=replace(before.reviewed_tree,
                     invs=(replace(inv, nodes=(*inv.nodes, other)),)))
    candidate = correct_result(before, workflow.element_recognition_request_metadata, [addition()])
    actual = candidate.reviewed_tree.invs[0].nodes[1]
    assert replace(actual, issues=other.issues) == other  # page-wide name diagnostics may refresh


def test_failed_string_allocation_is_not_reported_as_missing_trackers(prepared):
    workflow, _, session = prepared
    request = workflow.element_recognition_request_metadata
    stable = correct_result(session.result(), request, [addition()])
    candidate = correct_result(stable, request, [{"op": "replace_table_rows", "page_number": 1,
        "rows": [{"node": "Node1", "string_number": 7}],
        "reason": "Read conflicting schedule count"}])
    codes = {i.code for i in candidate.all_issues if i.entity_id == "n1"}
    assert "tracker_string_balance_failed" in codes
    assert "node_has_no_trackers" not in codes
    assert len([d for d in candidate.pages[0].detections if d.kind == "Tracker"]) == 2


def test_repair_receipt_reports_published_checks_and_unresolved_counts(prepared):
    workflow, vm, session = prepared
    workflow.update_overall_site_orientation("P-N")
    result = session.result()
    page = result.pages[0]
    page = replace(page, table_rows=(*page.table_rows, NodeStringTableRow("MissingNode", 6)))
    vm.replace_element_result(replace(result, pages=(page,)))
    evidence = session.evidence(1)["metadata"]["evidence_id"]
    preview = session.preview(session.project_id, session.revision, [addition()], [evidence])
    assert "persistent_records" in preview["issue_changes"]
    receipt = session.apply(session.project_id, session.revision, preview["preview_id"], "verify-repair")
    assert receipt["preview_matches_published"]
    assert receipt["repair_checks"]["detected_trackers"] == 2
    assert receipt["repair_checks"]["derived_trackers"] == 2
    assert receipt["repair_checks"]["status"] == "needs_follow_up"
    assert "unresolved_missing_node_candidates" in receipt["repair_checks"]["blockers"]
    assert receipt["repair_checks"]["missing_node_candidates"][0]["name"] == "MissingNode"
    assert not session.summary()["repair_complete"]
    assert "raw" not in session.issues()["diagnostics"]


def test_table_node_omission_is_listed_and_clears_only_after_node_added(prepared):
    from count_and_design.application.ai_statistics.element_recognition.issue_review import missing_node_issues
    from count_and_design.application.workspace.review import result_checks
    workflow, vm, session = prepared
    before = session.result()
    page = replace(before.pages[0], table_rows=(*before.pages[0].table_rows,
                                               NodeStringTableRow("MissingNode", 6)))
    before = replace(before, pages=(page,))
    vm.replace_element_result(before)
    missing = [
        item for item in session.issues(view="flat")["items"]
        if item["code"] == "table_node_not_detected"
    ]
    assert len(missing) == 1 and missing[0]["params"]["name"] == "MissingNode"
    assert missing[0]["bbox"] is None
    request = replace(workflow.element_recognition_request_metadata, expected_inv_names=("INV1",))
    checks = result_checks(before, workflow.validate_element_result(before), request)
    assert checks["missing_node_candidates"][0]["status"] == "needs_manual_confirmation"
    assert not checks["missing_node_candidates"][0]["counted_in_structure"]
    candidate = correct_result(before, request, [{"op": "add_detection", "page_number": 1,
        "kind": "Node", "name": "MissingNode", "inv_name": "INV1", "bbox": [.5, .5, .9, .9],
        "reason": "Confirmed node extent from original drawing"}])
    assert missing_node_issues(candidate) == []


def test_occluded_node_manual_item_persists_without_becoming_a_device(prepared):
    workflow, vm, session = prepared
    before = session.result()
    request = workflow.element_recognition_request_metadata
    op = {"op": "mark_node_for_review", "page_number": 1, "name": "Occluded candidate",
          "reason": "Boundary and ownership obscured; human confirmation required"}
    candidate = correct_result(before, request, [op])
    assert len(candidate.reviewed_tree.invs[0].nodes) == len(before.reviewed_tree.invs[0].nodes)
    assert candidate.pages[0].detections == before.pages[0].detections
    notes = [i for i in candidate.all_issues if i.code == "manual_node_review_required"]
    assert len(notes) == 1 and notes[0].bbox is None
    vm.replace_element_result(candidate)
    summary = session.summary()
    handoff = json.loads(Path(summary["manual_review_path"]).read_text(encoding="utf-8"))
    assert handoff["manual_review_queue"][0]["name"] == "Occluded candidate"
    assert not handoff["manual_review_queue"][0]["counted_in_structure"]
    assert not summary["repair_complete"]
    later = correct_result(candidate, request, [addition()])
    assert any(i.key == notes[0].key for i in later.all_issues)
    resolved = correct_result(later, request, [{"op": "resolve_node_review", "page_number": 1,
        "entity_id": notes[0].entity_id, "reason": "Human verified it is drawing context, not a target Node"}])
    assert not any(i.code == "manual_node_review_required" for i in resolved.all_issues)


def test_missing_node_can_use_existing_page_inv_when_agent2_list_is_empty(prepared):
    workflow, _, session = prepared
    request = workflow.element_recognition_request_metadata
    assert request.expected_inv_names == ()
    op = {"op": "add_detection", "page_number": 1, "kind": "Node", "name": "Node2",
          "inv_name": "INV1", "bbox": [.5, .5, .9, .9], "reason": "Confirmed original Node under page INV"}
    candidate = correct_result(session.result(), request, [op])
    assert candidate.reviewed_tree.invs[0].nodes[-1].name == "Node2"
    with pytest.raises(ValueError, match="page-owned INV"):
        correct_result(session.result(), request, [{**op, "inv_name": "UnverifiedOtherINV"}])


@pytest.mark.parametrize("name", ["", "INV1"])
def test_corrections_preserve_separate_invs_with_duplicate_names(prepared, name):
    from count_and_design.application.ai_statistics.element_recognition.issue_review import annotate_duplicate_inv_names

    workflow, _, _ = prepared
    before = workflow.snapshot.element_recognition_result
    first = replace(before.reviewed_tree.invs[0], name=name, page=1, recognition_id="p1:inv")
    second_node = replace(first.nodes[0], recognition_id="n2",
                          source=replace(first.nodes[0].source, page_number=2))
    second = replace(first, page=2, recognition_id="p2:inv", nodes=(second_node,))
    before = replace(before, reviewed_tree=replace(before.reviewed_tree, invs=(first, second)),
                     pages=(*before.pages, replace(before.pages[0], page_number=2, inv_name=name,
                            detections=(ElementDetection("n2", "Node", .9, second_node.source.bbox, 2),))))
    before = annotate_duplicate_inv_names(before)
    candidate = correct_result(before, workflow.element_recognition_request_metadata, [addition()])
    assert len(candidate.reviewed_tree.invs) == 2
    assert [i.recognition_id for i in candidate.reviewed_tree.invs] == ["p1:inv", "p2:inv"]
    assert candidate.reviewed_tree.invs[0].nodes[0].tracker_counts[0].tracker_count == 2
    assert replace(candidate.reviewed_tree.invs[1], issues=second.issues) == second
    assert replace(candidate.pages[1], issues=before.pages[1].issues) == before.pages[1]
    # Duplicate-name diagnostics may refresh on both pages without merging
    # their identities or changing the neighboring page's detections.
    assert [issue.code for issue in candidate.pages[1].issues] == (["duplicate_inv_name"] if name else [])


def test_rename_inv_preserves_identity_and_updates_page(prepared):
    workflow, _, _ = prepared
    before = workflow.snapshot.element_recognition_result
    candidate = correct_result(before, workflow.element_recognition_request_metadata, [
        {"op": "rename_inv", "page_number": 1, "name": "01PCS-SKD-0001", "reason": "Read inverter table column"},
    ])
    assert candidate.reviewed_tree.invs[0].name == "01PCS-SKD-0001"
    assert candidate.pages[0].inv_name == "01PCS-SKD-0001"
    assert candidate.reviewed_tree.invs[0].recognition_id == before.reviewed_tree.invs[0].recognition_id


def test_duplicate_inv_rename_preview_matches_published(prepared):
    workflow, vm, session = prepared
    workflow.update_overall_site_orientation("P-N")
    before = session.result()
    first = replace(before.reviewed_tree.invs[0], page=1, recognition_id="p1:inv")
    second_node = replace(first.nodes[0], recognition_id="n2", source=replace(first.nodes[0].source, page_number=2))
    second = replace(first, page=2, recognition_id="p2:inv", nodes=(second_node,))
    before = replace(before, reviewed_tree=replace(before.reviewed_tree, invs=(first, second)),
                     pages=(*before.pages, replace(before.pages[0], page_number=2,
                            detections=(ElementDetection("n2", "Node", .9, second_node.source.bbox, 2),))))
    vm.replace_element_result(before)
    evidence = session.evidence(1)["metadata"]
    preview = session.preview(session.project_id, session.revision, [
        {"op": "rename_inv", "page_number": 1, "name": "INV2", "reason": "Verified label"}
    ], [evidence["evidence_id"]])
    candidate = session._previews[preview["preview_id"]][1]
    receipt = session.apply(session.project_id, session.revision, preview["preview_id"], "rename-duplicate")
    assert session.result().reviewed_tree == candidate.reviewed_tree
    assert session.result().pages == candidate.pages
    assert receipt["preview_matches_published"]


def test_inv_rename_with_pitch_and_length_issues_matches_published(prepared):
    from test_agent3_row_pitch import _result
    workflow, vm, session = prepared
    workflow.update_overall_site_orientation("P-N")
    before = _result([20, 40, 40])
    inv = before.reviewed_tree.invs[0]
    nodes = tuple(replace(n, ocr_string_count=18, has_ocr_string_count=True) for n in inv.nodes)
    page = before.pages[0]
    detections = tuple(replace(d, bbox=replace(d.bbox, y2=d.bbox.y1 + 40))
                       if d.entity_id.endswith("tracker:0:0") else d for d in page.detections)
    before = replace(before, reviewed_tree=replace(before.reviewed_tree, invs=(replace(inv, nodes=nodes),)),
                     pages=(replace(page, image_width=1000, image_height=1000, detections=detections),))
    vm.replace_element_result(before)
    evidence = session.evidence(1)["metadata"]
    preview = session.preview(session.project_id, session.revision, [
        {"op": "rename_inv", "page_number": 1, "name": "INV2", "reason": "Verified label"}
    ], [evidence["evidence_id"]])
    candidate = session._previews[preview["preview_id"]][1]
    assert {"node_row_pitch_outlier", "tracker_length_outlier"} <= {i.code for i in candidate.all_issues}
    receipt = session.apply(session.project_id, session.revision, preview["preview_id"], "rename-with-issues")
    assert {i.key for i in session.result().pages[0].issues} == {i.key for i in candidate.pages[0].issues}
    assert session.result().pages == candidate.pages
    assert session.result().reviewed_tree == candidate.reviewed_tree
    assert receipt["preview_matches_published"]


def test_delete_node_requires_children_to_be_reassigned(prepared):
    workflow, _, _ = prepared
    before = workflow.snapshot.element_recognition_result
    operation = {"op": "delete_node", "page_number": 1, "entity_id": "n1", "reason": "False node"}
    with pytest.raises(ValueError, match="children"):
        correct_result(before, workflow.element_recognition_request_metadata, [operation])
    candidate = correct_result(before, workflow.element_recognition_request_metadata, [
        {"op": "delete_detection", "page_number": 1, "entity_id": "t1", "reason": "False tracker"},
        {"op": "delete_detection", "page_number": 1, "entity_id": "b1", "reason": "False box"},
        operation,
    ])
    assert candidate.reviewed_tree.invs[0].nodes == ()
    assert candidate.pages[0].detections == ()
    assert before.reviewed_tree.invs[0].nodes[0].recognition_id == "n1"


def test_lynx_geometry_correction_preserves_manual_measurements(prepared):
    workflow, _, _ = prepared
    workflow.update_overall_site_orientation("P-N")
    result = workflow.snapshot.element_recognition_result
    inv = result.reviewed_tree.invs[0]
    node = replace(inv.nodes[0], special_row=1.75, total_cab_length="123ft",
                   associated_box="Cluster1/Box1", associated_box_id="cluster-box",
                   manual_fields=("special_row", "total_cab_length"))
    tree = replace(result.reviewed_tree, project_type="LYNX",
                   invs=(replace(inv, page=1, nodes=(node,)),))
    candidate = correct_result(replace(result, reviewed_tree=tree),
                               workflow.element_recognition_request_metadata, [addition()])
    actual = candidate.reviewed_tree.invs[0].nodes[0]
    assert actual.total_cab_length == "123ft"
    assert actual.special_row == 1.75
    assert actual.associated_box_id == "cluster-box"
    assert actual.manual_fields == node.manual_fields


def test_evidence_preview_apply_recalculates_and_publishes(prepared):
    workflow, vm, session = prepared
    workflow.update_overall_site_orientation("P-N")
    notifications = []
    vm.state_changed.connect(notifications.append)
    evidence = session.evidence(1)
    metadata = evidence["metadata"]
    assert len(evidence["images"]) == 2
    assert metadata["nodes"][0]["special_row"] == 0.0
    assert metadata["nodes"][0]["box_position"] == 0.0
    assert Image.open(BytesIO(base64.b64decode(evidence["images"][0]["data"]))).size == (1000, 1000)
    assert metadata["page"]["detections"][1]["bbox"] == [.1, .1, .4, .125]
    before = workflow.snapshot.element_recognition_result
    preview = session.preview(session.project_id, session.revision, [addition()], [metadata["evidence_id"]])
    assert workflow.snapshot.element_recognition_result is before
    assert preview["changed_nodes"] == ["n1"]
    receipt = session.apply(session.project_id, session.revision, preview["preview_id"], "fix-1")
    node = workflow.snapshot.reviewed_tree.invs[0].nodes[0]
    assert node.tracker_counts[0].tracker_count == 2
    assert node.tracker_counts[0].tracker_type == "3-STR"
    assert node.has_ocr_string_count and node.ocr_string_count == 6
    assert len(node.rows) == 2
    # The workspace adapter coalesces review events on a QTimer; pump the event
    # loop until the projection has observed the applied result.
    for _ in range(100):
        QTest.qWait(10)
        if notifications and notifications[-1].element_recognition_result is workflow.snapshot.element_recognition_result:
            break
    assert notifications[-1].element_recognition_result is workflow.snapshot.element_recognition_result
    assert receipt["revision"] > metadata["revision"]
    record = json.loads(Path(receipt["audit_path"]).read_text(encoding="utf-8"))
    assert record["status"] == "applied"
    assert len(record["before"]["pages"][0]["detections"]) == 3
    assert len(record["after"]["pages"][0]["detections"]) == 4
    summary = session.summary()
    # Agent4 grand totals count Trackers; individual Node totals count strings.
    assert summary["validation"]["calculated_grand_total"] == 2
    assert summary["validation"]["inv_comparisons"][0]["nodes"][0]["calculated_total"] == 6
    assert Path(summary["result_path"]).exists()
    assert session.apply(session.project_id, metadata["revision"], preview["preview_id"], "fix-1") == receipt
    assert len(workflow.snapshot.element_recognition_result.pages[0].detections) == 4
    with pytest.raises(ValueError, match="already used"):
        session.apply(session.project_id, metadata["revision"], "different-preview", "fix-1")


def test_human_edit_invalidates_preview_and_evidence(prepared):
    workflow, vm, session = prepared
    workflow.update_overall_site_orientation("P-N")
    evidence = session.evidence(1)["metadata"]
    preview = session.preview(session.project_id, session.revision, [addition()], [evidence["evidence_id"]])
    vm.replace_element_result(replace(workflow.snapshot.element_recognition_result, equipment_family="human-edit"))
    with pytest.raises(ValueError, match="Revision conflict"):
        session.apply(session.project_id, evidence["revision"], preview["preview_id"], "stale")
    with pytest.raises(ValueError, match="stale"):
        session.preview(session.project_id, session.revision, [addition()], [evidence["evidence_id"]])


@pytest.mark.parametrize("change", [
    {"bbox": [-.1, .2, .4, .3]}, {"bbox": [.1, .2, .1, .3]},
    {"bbox": [float("nan"), .2, .4, .3]}, {"parent_id": "missing"},
    {"reason": ""}, {"unexpected": "field"}, {"page_number": 2},
])
def test_invalid_correction_is_atomic(prepared, change):
    workflow, _, _ = prepared
    before = workflow.snapshot.element_recognition_result
    with pytest.raises(ValueError):
        correct_result(before, workflow.element_recognition_request_metadata, [addition(), {**addition(), **change}])
    assert workflow.snapshot.element_recognition_result is before
    assert len(before.pages[0].detections) == 3


def test_delete_move_rename_and_table_edits_share_geometry(prepared):
    workflow, _, _ = prepared
    candidate = correct_result(workflow.snapshot.element_recognition_result,
                               workflow.element_recognition_request_metadata, [
        addition(),
        {"op": "update_detection", "page_number": 1, "entity_id": "t1", "bbox": [.1, .15, .4, .175], "reason": "Refined position"},
        {"op": "rename_node", "page_number": 1, "entity_id": "n1", "name": "Node2", "reason": "Read original label"},
        {"op": "replace_table_rows", "page_number": 1, "rows": [{"node": "Node2", "string_number": 6}], "reason": "Read table label"},
        {"op": "delete_detection", "page_number": 1, "entity_id": "b1", "reason": "Symbol was a false positive"},
    ])
    node = candidate.reviewed_tree.invs[0].nodes[0]
    assert node.name == "Node2" and node.ocr_string_count == 6
    assert node.tracker_counts[0].tracker_count == 2
    assert "node_has_no_box" in {i.code for i in candidate.all_issues}
    assert next(d for d in candidate.pages[0].detections if d.entity_id == "t1").bbox.y1 == 150


def test_loopback_serialization_error_returns_error_and_keeps_serving(drawing, tmp_path, monkeypatch):
    workflow = _prepared_workflow(drawing)
    _, _, workspace, gateway = make_workspace(workflow, tmp_path / "runtime")
    server = BridgeServer(gateway, workspace.workspace_id, tmp_path / "bridge.json")
    client = BridgeClient(tmp_path / "bridge.json")
    handle = server.handle

    def inject_bad_response(payload, **options):
        if payload.get("tool") == "broken":
            return {"result": {"unsupported": object()}}
        return handle(payload, **options)

    monkeypatch.setattr(server, "handle", inject_bad_response)
    try:
        with pytest.raises(ValueError, match="serialization failed"):
            client.call("broken")
        assert client.call("get_project_context")["project_id"]
    finally:
        server.close()


@pytest.mark.parametrize("source", ["MCP", "CLI"])
def test_loopback_confirms_near_threshold_pages_without_approval(drawing, tmp_path, monkeypatch, source):
    from count_and_design.workspace.cli import main as cand

    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    workflow.load_pdf(drawing, 2, project_type="Harness or IBEX", eor="EVS")
    workflow.complete_page_classification(PageClassificationResult(pages=(
        PageClassification(1, "Array Layout", source=SourceReference(
            confidence=.49, raw={"min_score": .5}
        )),
        PageClassification(2, "Overall Layout"),
    )))
    _, review, workspace, gateway = make_workspace(workflow, tmp_path / "runtime")
    discovery = tmp_path / "bridge.json"
    bridge = BridgeServer(gateway, workspace.workspace_id, discovery)
    try:
        status = review.status()
        arguments = dict(project_id=status["project_id"], base_revision=status["revision"],
                         stage=0, notes="Result triage", evidence_ids=[])
        if source == "MCP":
            BridgeClient(discovery).call("confirm_stage_review", **arguments)
        else:
            monkeypatch.setenv("COUNT_DESIGN_BRIDGE_FILE", str(discovery))
            assert cand(["call", "confirm_stage_review", json.dumps(arguments)]) == 0

        record = review.status()["stage_reviews"]["0"]
        assert record["threshold_review_decision"] is None
        assert record["inspected_pages"] == []
    finally:
        bridge.close()
        workspace.shutdown()


def test_mcp_returns_native_images_and_tool_schemas():
    pytest.importorskip("mcp")
    fake = Mock()
    fake.call.return_value = {"metadata": {"evidence_id": "e1"}, "images": [
        {"path": "original.png", "data": base64.b64encode(b"png").decode(), "mimeType": "image/png"},
    ]}
    server = create_server(fake)

    async def verify():
        tools = await server.list_tools()
        assert len(tools) == 19
        assert {"start_repair_plan", "resume_repair_plan", "get_repair_plan"} <= {t.name for t in tools}
        assert "operations" in next(t for t in tools if t.name == "preview_corrections").inputSchema["properties"]
        correction_schema = next(t for t in tools if t.name == "preview_corrections").inputSchema
        assert "UpdateNodeProperties" in correction_schema["$defs"]
        assert correction_schema["$defs"]["UpdateRacking"]["additionalProperties"] is False
        assert correction_schema["$defs"]["UpdateRacking"]["properties"]["entry_index"]["minimum"] == 0
        assert correction_schema["$defs"]["SetMatchlineLayout"]["properties"]["matchline_confirmed"]["const"] is True
        assert "ClearMatchlineLayout" in correction_schema["$defs"]
        assert "SetPageScale" in correction_schema["$defs"]
        assert "RecognizeScaleRegion" in correction_schema["$defs"]
        assert {"ReplaceCabSegments","SetNodeCabPath","ReplaceLynxClusters","SetNodeBox","SetContinuationLayout"} <= correction_schema["$defs"].keys()
        assert "preview_project_context" in {t.name for t in tools}
        await server.call_tool("preview_corrections", {"project_id": "p", "base_revision": 1, "evidence_ids": ["e"],
            "operations": [{"op": "update_node_properties", "page_number": 1, "entity_id": "n", "box_position": 2.5, "reason": "Verified"}]})
        assert fake.call.call_args.kwargs["operations"] == [
            {"op": "update_node_properties", "page_number": 1, "entity_id": "n", "box_position": 2.5, "reason": "Verified"}]
        import_schema = next(t for t in tools if t.name == "import_pdf").inputSchema
        assert import_schema["properties"]["replace_existing"]["default"] is False
        content = await server.call_tool("get_review_evidence", {"page_number": 1})
        # SDK may return (content, structuredContent) when it infers output schemas.
        if isinstance(content, tuple):
            content = content[0]
        assert [c.type for c in content] == ["text", "image"]
        local_pdf = str(Path.cwd() / "drawing.pdf")
        calls_before = fake.call.call_count
        for args in ({}, {"project_type": "LYNX Plus Cluster"}, {"replace_existing": True}):
            response = await server.call_tool("import_pdf", {"path": local_pdf, **args})
            blocks = response[0] if isinstance(response, tuple) else response
            required = json.loads(next(c.text for c in blocks if c.type == "text"))
            assert required["status"] == "requires_user_input"
            assert required["imported"] is False
            assert fake.call.call_count == calls_before
        await server.call_tool("import_pdf", {"path": local_pdf, "project_type": "Harness or IBEX", "eor": "EVS"})
        fake.call.assert_called_with("import_pdf", path=local_pdf, replace_existing=False,
                                     project_type="Harness or IBEX", eor="EVS")
    asyncio.run(verify())


@pytest.mark.parametrize("region", [False, True])
def test_scale_repair_preview_publication_and_audit(prepared, region, monkeypatch):
    from count_and_design.models.drawing_scale import DrawingScale
    workflow, vm, session = prepared
    workflow.update_overall_site_orientation("P-N")
    ev = session.evidence(1)["metadata"]
    op = {"op":"set_page_scale", "page_number":1, "feet_per_inch":80., "reason":"Verified original scale"}
    scales = None
    if region:
        op = {"op":"recognize_scale_region", "page_number":1, "bbox":[.1,.1,.4,.2], "reason":"Visible original scale"}
        scales = {1:(DrawingScale(1,.5,1000,1000,pixels_per_inch=72.,source="auto:scale-bar:mcp-region"), BoundingBox(100,100,400,200), {"runs":[]})}
    with pytest.raises(ValueError, match="Evidence missing or stale"):
        session.preview(session.project_id, session.revision, [op], ["stale"], scale_results=scales)
    revision = session.revision
    args = dict(project_id=session.project_id, base_revision=revision, operations=[op], evidence_ids=[ev["evidence_id"]])
    if region:
        tasks = session.scale_tasks(**args)
        assert tasks[0][2:] == (1000,1000,BoundingBox(100,100,400,200))
        monkeypatch.setattr("count_and_design.application.workspace.review.scale_edits.recognize_regions", lambda tasks: scales)
        bridge = BridgeHarness(vm._gateway, vm._workspace, session)
        response = bridge.dispatch("preview_corrections", args)
        job = vm._workspace.jobs.wait(response["job_id"], 5)
        assert job.status == "succeeded", job.error
        preview = bridge.dispatch("get_job_status", {"job_id": response["job_id"]})["job"]["preview"]
    else:
        preview = session.preview(**args)
    assert session.result().reviewed_tree.page_scales == ()
    assert preview["page_scales"]
    receipt = session.apply(session.project_id, revision, preview["preview_id"], "scale-repair")
    assert receipt["preview_matches_published"]
    assert receipt["repair_checks"]["page_scales"] == preview["page_scales"]
    audit = json.loads(Path(receipt["audit_path"]).read_text(encoding="utf-8"))
    assert audit["operations"] == [op]
    assert session.context()["page_scales"] == preview["page_scales"]
    if region:
        assert session.result().pages[0].scale_bbox == BoundingBox(100,100,400,200)
        assert audit["after"]["raw"]["scale_repair_diagnostics"] == {"1":{"runs":[]}}
    else:
        assert session.result().reviewed_tree.page_scales[0].to_scale_dict()["feet_per_inch"] == pytest.approx(80.)
    with pytest.raises(ValueError, match="Revision conflict"):
        session.preview(session.project_id, revision, [op], [ev["evidence_id"]], scale_results=scales)


def test_mcp_stdio_handshake_and_tool_error(tmp_path):
    pytest.importorskip("mcp")
    import anyio
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def verify():
        env = {**os.environ, "COUNT_DESIGN_BRIDGE_FILE": str(tmp_path / "absent.json")}
        params = StdioServerParameters(command=sys.executable,
                                      args=["-m", "count_and_design.integration.mcp_server"], env=env)
        with anyio.fail_after(30):
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as client:
                    initialized = await client.initialize()
                    assert initialized.serverInfo.name == "count-and-design"
                    tools = await client.list_tools()
                    assert len(tools.tools) == 19
                    result = await client.call_tool("get_job_status", {})
                    assert result.isError
                    assert "start_session" in result.content[0].text
    asyncio.run(verify())


@pytest.mark.parametrize("same_path", [False, True])
def test_import_protects_manually_loaded_unprocessed_pdf(drawing, tmp_path, app, same_path):
    # Simulate a user importing before Codex connects, without running a stage.
    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    workflow.load_pdf(drawing, 2)
    vm, tab, workspace, gateway, review = make_gui(workflow, tmp_path / "manual")
    harness = BridgeHarness(gateway, workspace, review)
    other = drawing if same_path else tmp_path / "other.pdf"
    if not same_path:
        other.write_bytes(drawing.read_bytes())
    try:
        before = harness._status()
        snapshot = workflow.snapshot
        session = harness.session
        with pytest.raises(ValueError, match="new_window=True"):
            harness.dispatch("import_pdf", {"path": str(other)})
        assert workflow.snapshot is snapshot
        assert harness.session is session
        assert harness._status() == before
        assert snapshot.page_classification is None
        replaced = harness.dispatch("import_pdf", {"path": str(other), "replace_existing": True,
                                                   "project_type": "Harness or IBEX", "eor": "EVS"})
        # Every successful import starts a new review project, including the same PDF.
        assert replaced["project_id"] != before["project_id"]
        assert workflow.snapshot.pdf_path == other
        assert replaced["page_count"] == 2
        assert replaced["project_type"] == "Harness or IBEX"
        assert replaced["eor"] == "EVS"
    finally:
        harness.close()
        vm.shutdown()
        tab.close()


@pytest.mark.parametrize("stage", ["all", 0, 1, 2])
def test_pipeline_job_uses_real_viewmodel_workers(prepared, drawing, tmp_path, app, stage, monkeypatch):
    from conftest import sample_agent2_extraction
    from count_and_design.application.recognition_queue import RecognitionTicket
    monkeypatch.setenv("COUNT_DESIGN_QUEUE_DIR", str(tmp_path / "queue"))
    _, _, seed = prepared
    result = seed.result()
    stream = BytesIO()
    Image.new("RGB", (1000, 1000), "white").save(stream, format="PNG")
    image = stream.getvalue()
    classifications = PageClassificationResult(
        pages=(PageClassification(1, "Array Layout"), PageClassification(2, "Overall Layout")),
        page_images={1: image, 2: image}, thumbnails={1: image, 2: image},
    )
    provider = SimpleNamespace(classify=lambda *args, **kwargs: classifications)
    info = SimpleNamespace(recognize_pages=lambda *args, **kwargs: (sample_agent2_extraction(),))
    elements = SimpleNamespace(recognize=lambda *args, **kwargs: result)
    workflow = AIStatisticsWorkflow(provider, info, element_recognizer=elements)
    vm, tab, workspace, gateway, review = make_gui(workflow, tmp_path / "pipeline")
    harness = BridgeHarness(gateway, workspace, review)
    blocker = None
    try:
        status = harness.dispatch("import_pdf", {"path": str(drawing), "project_type": "Harness or IBEX", "eor": "EVS"})
        assert status["page_count"] == 2
        if stage in (1, 2):
            vm.run_ai_model()
            evidence = [review.evidence(n)["metadata"]["evidence_id"] for n in (1, 2)]
            review.confirm_stage_review(review.project_id, review.revision,
                                        0, evidence, "Both original pages checked")
        if stage == 2:
            info_job = harness.dispatch("start_recognition", {"stage": 1, "panel_orientation": "P-N"})["job_id"]
            for _ in range(600):
                QTest.qWait(10)
                if harness.jobs[info_job]["status"] == "completed":
                    break
            assert harness.jobs[info_job]["status"] == "completed"
            # The workspace core advances the review revision when it is next
            # observed; the removed GuiBridge timer used to sync for us.
            review.sync()
            review.confirm_stage_review(review.project_id, review.revision,
                                        1, [], "Overall extraction reviewed")
        blocker = RecognitionTicket(
            workspace.recognition.admission_directory(workflow.snapshot.selected_stage))
        started = harness.dispatch("start_recognition", {"stage": stage, "panel_orientation": "P-N"})
        assert started["job"]["status"] == "queued"
        assert started["queue_position"] == 1
        blocker.close()
        job_id = started["job_id"]
        for _ in range(600):
            QTest.qWait(10)
            if harness.jobs[job_id]["status"] not in {"queued", "running"}:
                break
        assert harness.jobs[job_id]["status"] == "completed", harness.jobs[job_id]
        # JobManager publishes the terminal status slightly before the
        # recognition session releases its FIFO ticket; wait for the session
        # to become idle before checking the next start's review gate.
        for _ in range(600):
            QTest.qWait(10)
            if not workspace.recognition.is_running:
                break
        if stage == "all":
            assert workflow.snapshot.page_classification is not None
            assert workflow.snapshot.element_recognition_result is None
            assert harness.jobs[job_id]["review_required"]
            with pytest.raises(ValueError, match="requires confirm_stage_review"):
                harness.dispatch("start_recognition", {"stage": 1})
        elif stage != 2:
            assert workflow.snapshot.element_recognition_result is None
        else:
            assert workflow.snapshot.element_recognition_result is not None
        if stage == 1:
            assert workflow.element_recognition_request_metadata.default_panel_orientation.value == "P-N"
    finally:
        if blocker is not None:
            blocker.close()
        assert vm.shutdown()
        harness.close()
        tab.close()


def test_modified_pdf_rejects_old_results(prepared, drawing):
    _, _, session = prepared
    session.status()
    with drawing.open("ab") as stream:
        stream.write(b"\n% modified\n")
    assert session.status()["source_pdf_changed"]
    with pytest.raises(ValueError, match="Source PDF changed"):
        session.evidence(1)


@pytest.mark.parametrize("route", ["gui", "mcp"])
@pytest.mark.parametrize("same_path", [False, True])
def test_successful_import_replaces_review_session_before_manual_recognition(
        prepared, drawing, tmp_path, app, monkeypatch, route, same_path):
    from count_and_design.application.project_history import ProjectHistoryStore
    from count_and_design.gui.controllers.project_history import ProjectHistoryController
    from count_and_design.gui.viewmodels import AppViewModel

    workflow, vm, _ = prepared
    result = workflow.snapshot.element_recognition_result
    tab = AIStatisticsTab(view_model=vm)
    tab._pdf_document.load(str(drawing))
    history = ProjectHistoryController(AppViewModel(), tab,
        store=ProjectHistoryStore(tmp_path / "history"))
    window = QWidget()
    window._ai_statistics_tab = tab
    bridge = BridgeHarness(vm._gateway, vm._workspace, vm._workspace.review)
    target = drawing if same_path else tmp_path / "B.pdf"
    if not same_path:
        target.write_bytes(drawing.read_bytes())
    monkeypatch.setattr(tab, "_open_upload_dialog", Mock())
    monkeypatch.setattr(tab, "_show_upload_ready", Mock())
    try:
        old = bridge.session
        old.status()
        old_project_id = old.project_id
        old_store = old.store
        old._stage_reviews["0"] = {"notes": "A confirmed"}
        old._evidence["A-evidence"] = (old.revision, 1)
        old._previews["A-preview"] = object()
        old._receipts["A-request"] = object()
        old._history.append({"project": "A"})
        imported = []
        vm.pdf_imported.connect(lambda: imported.append(bridge.session.project_id))
        if route == "mcp":
            bridge.dispatch("import_pdf", {"path": str(target), "replace_existing": True,
                "project_type": "Harness or IBEX", "eor": "EVS"})
        else:
            tab._pending_project_type, tab._pending_eor = "Harness or IBEX", "EVS"
            assert tab._start_upload(target)
            tab._upload_timer.stop()
            assert bridge.session is old
            assert workflow.snapshot.element_recognition_result is result
            tab._complete_upload()
            assert tab._last_upload_success
        new = bridge.session
        new.sync()
        assert new.store is not old_store and new.project_id != old_project_id
        if route == "gui":
            assert imported == [new.project_id]
        assert not any((new._stage_reviews, new._evidence, new._previews,
                        new._receipts, new._history, bridge.jobs))
        assert not new._source_changed
        assert new._source_fingerprint[0] == str(workflow.snapshot.pdf_path)
        if route == "gui":
            assert workflow.snapshot.pdf_path == history.store.load(history.project_id)[1]
        # No tool reads between upload and completion of B's manual recognition.
        workflow.complete_page_classification(PageClassificationResult(pages=(
            PageClassification(1, "Array Layout"), PageClassification(2, "Other"))))
        workflow.complete_element_recognition(result)
        assert bridge.dispatch("get_project_context", {"stage": 0})["source_pdf_changed"] is False
        assert new.result() is workflow.snapshot.element_recognition_result
        assert new.evidence(1)["metadata"]["project_id"] == new.project_id
        with pytest.raises(ValueError, match="Project mismatch"):
            new._check(old_project_id, new.revision)
        # Genuine edits within B must still block use of its recognition result.
        with workflow.snapshot.pdf_path.open("ab") as stream:
            stream.write(b"\n% changed B\n")
        assert new.status()["source_pdf_changed"]
    finally:
        bridge.close()
        tab.close()
        window.close()


@pytest.mark.parametrize("failure", ["cancel", "unreadable", "history", "tool_unreadable"])
def test_failed_replacement_preserves_review_session_and_result(
        prepared, drawing, tmp_path, app, monkeypatch, failure):
    from count_and_design.models.drawing_scale import DrawingScale

    workflow, vm, _ = prepared
    workspace = vm._workspace
    tab = AIStatisticsTab(view_model=vm)
    tab._pdf_document.load(str(drawing))
    history = None
    if failure == "history":
        from count_and_design.application.project_history import ProjectHistoryStore
        from count_and_design.application.workspace.history import WorkspaceHistory
        from count_and_design.i18n import tr

        history = WorkspaceHistory(workspace.project, workflow, ProjectHistoryStore(tmp_path / "history"), tr)
        workspace.history = history
        reviewed = workflow.snapshot
        tab.load_pdf_for_tools(drawing, project_type="Harness or IBEX", eor="EVS")
        classification = reviewed.page_classification
        workflow.complete_page_classification(replace(
            classification, pages=(*classification.pages, PageClassification(2, "Other")),
        ))
        workflow.complete_element_recognition(reviewed.element_recognition_result)
        workspace.project.add_inv("Original project INV")

    workflow._page_scales = (DrawingScale(1, .5, 1000, 1000,
        pixels_per_inch=72., source="manual"),)
    settings = {name: getattr(workflow, name) for name in workflow._HISTORY_SETTINGS}
    window = QWidget()
    window._ai_statistics_tab = tab
    bridge = BridgeHarness(vm._gateway, vm._workspace, vm._workspace.review)
    target = tmp_path / "B.pdf"
    target.write_bytes(drawing.read_bytes())
    monkeypatch.setattr(tab, "_open_upload_dialog", Mock())
    monkeypatch.setattr(tab, "_show_upload_error", Mock())
    warning = Mock()
    monkeypatch.setattr("count_and_design.gui.views.ai_statistics.tab.QMessageBox.warning", warning)
    try:
        if history is not None:
            history.flush()
            original_id = history.project_id
            original_archive = history.store.load(original_id)
            original_project = workspace.project.project
            create_archive = Mock(side_effect=OSError("history write failed"))
            monkeypatch.setattr(history.store, "create", create_archive)
        old, snapshot = bridge.session, workflow.snapshot
        old.status()
        old._stage_reviews["0"] = {"notes": "A confirmed"}
        old._evidence["A-evidence"] = (old.revision, 1)
        old._previews["A-preview"] = object()
        before = old.status()
        if failure == "tool_unreadable":
            target.write_bytes(b"not a PDF")
            with pytest.raises(ValueError):
                bridge.dispatch("import_pdf", {"path": str(target), "replace_existing": True,
                    "project_type": "Harness or IBEX", "eor": "EVS"})
        else:
            tab._pending_project_type, tab._pending_eor = "Harness or IBEX", "EVS"
            assert tab._start_upload(target)
            tab._upload_timer.stop()
            if failure == "cancel":
                tab._cancel_upload()
            else:
                if failure == "unreadable":
                    target.write_bytes(b"not a PDF")
                tab._complete_upload()
        assert bridge.session is old
        assert workflow.snapshot is snapshot
        assert {name: getattr(workflow, name) for name in workflow._HISTORY_SETTINGS} == settings
        assert old.status() == before
        assert "A-evidence" in old._evidence and "A-preview" in old._previews
        assert old.result() is snapshot.element_recognition_result
        assert tab._pdf_document.pageCount() == 2
        if history is not None:
            create_archive.assert_called_once()
            assert create_archive.call_args.args[0] == target
            assert warning.call_args.args[-1] == "history write failed"
            assert not tab._last_upload_success
            assert history.project_id == original_id
            assert workspace.project.project is original_project
            assert tab._loaded_pdf_path == original_archive[1]
            assert [row["id"] for row in history.store.list()] == [original_id]
            assert history.store.load(original_id) == original_archive
    finally:
        bridge.close()
        tab.close()
        window.close()


def test_unanchored_manual_nodes_survive_unrelated_correction(prepared):
    workflow, _, session = prepared
    result = session.result()
    inv = result.reviewed_tree.invs[0]
    tree = replace(result.reviewed_tree, invs=(replace(inv, nodes=(*inv.nodes, NodeDraft("Manual1"), NodeDraft("Manual2"))),))
    candidate = correct_result(replace(result, reviewed_tree=tree),
                               workflow.element_recognition_request_metadata, [addition()])
    assert [n.name for n in candidate.reviewed_tree.invs[0].nodes] == ["Node1", "Manual1", "Manual2"]


def test_manual_source_window_is_discovered_and_imported_without_relaunch(tmp_path, drawing, monkeypatch):
    import subprocess
    from time import monotonic, sleep
    from count_and_design.application.config import ExecutionConfig, child_process_environment

    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "localappdata"))
    monkeypatch.setenv("COUNT_DESIGN_PROJECT_ROOT", str(tmp_path))
    monkeypatch.delenv("COUNT_DESIGN_BRIDGE_FILE", raising=False)
    # Same entry point as start.bat: no --codex-bridge argument.
    process = subprocess.Popen(
        [sys.executable, "-m", "count_and_design"],
        env=child_process_environment(Path(__file__).resolve().parents[1] / "src"),
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    try:
        client = BridgeClient()
        deadline = monotonic() + ExecutionConfig.from_env().bridge_start_timeout
        sessions = []
        while monotonic() < deadline:
            assert process.poll() is None, "Manually launched app exited"
            sessions = client.list_sessions()["sessions"]
            if sessions:
                break
            sleep(.05)
        assert len(sessions) == 1
        assert sessions[0]["page_count"] == 0
        # Reconnection must never launch a second process.
        def unexpected_launch(*args, **kwargs):
            pytest.fail("Existing manual window should be reused")
        monkeypatch.setattr(subprocess, "Popen", unexpected_launch)
        started = client.start()
        assert started["window_id"] == sessions[0]["window_id"]
        imported = client.call("import_pdf", path=str(drawing),
                               project_type="Harness or IBEX", eor="Revamp")
        assert imported["page_count"] == 2
        assert client.start()["project_id"] == imported["project_id"]
        assert len(client.list_sessions()["sessions"]) == 1
    finally:
        process.terminate()
        process.wait(timeout=15)


def test_multiple_real_windows_keep_projects_separate(tmp_path, drawing, monkeypatch):
    import subprocess
    import count_and_design.integration.mcp_server as module
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "localappdata"))
    monkeypatch.setenv("COUNT_DESIGN_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("COUNT_DESIGN_QUEUE_DIR", str(tmp_path / "queue"))
    monkeypatch.delenv("COUNT_DESIGN_BRIDGE_FILE", raising=False)
    processes = []
    original = subprocess.Popen
    def launch(*args, **kwargs):
        process = original(*args, **kwargs)
        processes.append(process)
        return process
    monkeypatch.setattr(module.subprocess, "Popen", launch)
    client = BridgeClient()
    try:
        a = client.start(new_window=True)
        imported = client.call("import_pdf", path=str(drawing), project_type="Harness or IBEX", eor="EVS")
        # A new Codex client auto-connects to the sole preloaded window, but
        # importing there must preserve the PDF even before recognition.
        newcomer = BridgeClient()
        assert newcomer.start()["project_id"] == imported["project_id"]
        with pytest.raises(ValueError, match="new_window=True"):
            newcomer.call("import_pdf", path=str(drawing), project_type="Harness or IBEX", eor="EVS")
        assert newcomer.call("get_job_status")["project_id"] == imported["project_id"]
        b = client.start(new_window=True)
        assert a["window_id"] != b["window_id"]
        assert b["page_count"] == 0
        assert len(client.list_sessions()["sessions"]) == 2
        assert client.start(selected_window_id=a["window_id"])["project_id"] == imported["project_id"]
        assert client.call("get_project_context")["project_id"] == imported["project_id"]
        client.start(selected_window_id=b["window_id"])
        imported_b = client.call("import_pdf", path=str(drawing), project_type="Harness or IBEX", eor="EVS")
        assert imported_b["project_id"] != imported["project_id"]
        client.start(selected_window_id=a["window_id"])
        assert client.call("get_project_context")["project_id"] == imported["project_id"]
        # An unselected client must never silently pick among multiple projects.
        with pytest.raises(ValueError, match="Multiple windows"):
            BridgeClient().start()
        assert len(processes) == 2
    finally:
        for process in processes:
            process.terminate()
            process.wait(timeout=15)


def test_classification_review_scores_gaps_and_correction(drawing, tmp_path):
    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    workflow.load_pdf(drawing, 2)
    workflow.complete_page_classification(PageClassificationResult(pages=(
        PageClassification(1, "Other", source=SourceReference(confidence=.49,
            raw={"min_score": .5, "category_scores": [{"category": "Overall Layout", "score": .49}]})),
        PageClassification(2, "Array Layout"),
    )))
    session = make_review(workflow, tmp_path / "review")
    context = session.context()
    assert context["agent1_review"]["pages"][0]["near_threshold"]
    assert context["agent1_review"]["layout_pages"] == [2]
    assert session.issues()["total"] == 0
    evidence = session.evidence(1)["metadata"]
    preview = session.preview_stage_corrections(session.project_id, session.revision, 0,
        [{"page_number": 1, "page_type": "Overall Layout"}], [evidence["evidence_id"]],
        "Original page contains the overall site table")
    assert workflow.snapshot.page_classification.pages[0].page_type == "Other"
    session.apply(session.project_id, session.revision, preview["preview_id"], "classify-fix")
    assert workflow.snapshot.page_classification.pages[0].page_type == "Overall Layout"
    with pytest.raises(ValueError, match="stale"):
        session.confirm_stage_review(session.project_id, session.revision, 0,
                                     [evidence["evidence_id"]], "Old image")


def test_compact_context_preserves_triage_and_full_candidates(drawing, tmp_path):
    scores = [{"category": f"candidate-{n}", "score": n / 1000} for n in range(100)]
    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    workflow.load_pdf(drawing, 2, project_type="Harness or IBEX", eor="EVS")
    workflow.complete_page_classification(PageClassificationResult(pages=(
        PageClassification(1, "Other", source=SourceReference(
            raw={"min_score": .1, "category_scores": scores})),
        PageClassification(2, "Array Layout"),
    )))
    session = make_review(workflow, tmp_path / "review")
    compact = session.context(stage=0)
    full = session.context(detail="full", stage=0)
    assert "agent2_review" not in compact and "diagnostics" not in compact
    for key in ("page_classification", "project_id", "revision"):
        assert compact[key] == full[key]
    for key in ("review_pages", "suspicious_pages", "layout_gaps"):
        assert compact["agent1_review"][key] == full["agent1_review"][key]
    page = compact["agent1_review"]["pages"][0]
    assert page["near_threshold"] and page["score"] == .099
    assert [c["category"] for c in page["category_scores"]] == [
        "candidate-99", "candidate-98", "candidate-97"]
    assert len(full["agent1_review"]["pages"][0]["category_scores"]) == 100
    assert len(json.dumps(compact)) < len(json.dumps(full)) / 2
    assert "agent1_review" not in session.context(stage=1)
    assert "raw" not in session.context(stage=2)["diagnostics"]
    assert "raw" in session.context(detail="full", stage=2)["diagnostics"]
    with pytest.raises(ValueError):
        session.context(stage=True)
    with pytest.raises(ValueError):
        session.context(detail="unknown")


def test_classification_followup_reuses_evidence_and_receipt(drawing, tmp_path, monkeypatch):
    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    workflow.load_pdf(drawing, 2)
    workflow.complete_page_classification(PageClassificationResult(pages=(
        PageClassification(1, "Other"), PageClassification(2, "Other"))))
    session = make_review(workflow, tmp_path / "review")
    ids = [session.evidence(n)["metadata"]["evidence_id"] for n in (1, 2)]
    # A follow-up edit must not need to render already inspected originals again.
    monkeypatch.setattr("count_and_design.application.workspace.review.stage.render_high_resolution_page",
                        Mock(side_effect=AssertionError("unexpected render")))
    context = session.context(stage=0)
    assert {e["evidence_id"] for e in context["available_evidence"]} == set(ids)
    changes = [{"page_number": n, "page_type": "Array Layout"} for n in (1, 2)]
    preview = session.preview_stage_corrections(session.project_id, session.revision, 0,
        changes, ids, "Previously inspected originals show arrays")
    receipt = session.apply(session.project_id, context["revision"], preview["preview_id"], "reuse")
    assert receipt["revision"] > context["revision"]
    assert receipt["applied_changes"] == changes
    assert receipt["classification_counts"] == {"Overall Layout": 0, "Array Layout": 2, "Typical DC Wiring": 0, "Other": 0}
    assert session.context(stage=0)["available_evidence"] == []
    assert session.apply(session.project_id, context["revision"], preview["preview_id"], "reuse") == receipt
    with pytest.raises(ValueError, match="stale"):
        session.preview_stage_corrections(session.project_id, receipt["revision"], 0,
            changes, ids, "Old evidence must still be rejected")


def test_orientation_question_has_complete_choices_only_after_agent2(drawing, tmp_path):
    from conftest import sample_agent2_extraction
    from count_and_design.application.ai_statistics.workflow import AIStatisticsWorkflowError
    from count_and_design.gui.views.ai_statistics.pages.orientation_options import PANEL_ORIENTATION_OPTIONS

    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    workflow.load_pdf(drawing, 2, project_type="Harness or IBEX", eor="EVS")
    session = make_review(workflow, tmp_path / "review")
    assert session.status()["required_user_input"] is None
    workflow.complete_page_classification(PageClassificationResult(pages=(
        PageClassification(1, "Array Layout"), PageClassification(2, "Overall Layout"))))
    assert session.status()["required_user_input"] is None
    workflow.complete_overall_site_recognition((replace(sample_agent2_extraction(), page_number=2),))

    question = session.status()["required_user_input"]
    assert question["options"] == ["P-N", "P-S", "P-E", "P-W", "P-B", "N-B"]
    assert question["option_labels"] == {
        code: f"{code}：{chinese}" for code, _, chinese in PANEL_ORIENTATION_OPTIONS
    }
    assert workflow.panel_orientation.value == "unknown"
    with pytest.raises(AIStatisticsWorkflowError):
        workflow.require_panel_orientation()
    workflow.update_overall_site_orientation("N-B")
    assert session.status()["required_user_input"] is None
    assert session.status()["panel_orientation"] == "N-B"


def test_stage_review_full_sequence_and_agent3_recovery(drawing, tmp_path):
    from conftest import sample_agent2_extraction
    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    workflow.load_pdf(drawing, 2)
    workflow.complete_page_classification(PageClassificationResult(pages=(
        PageClassification(1, "Array Layout"), PageClassification(2, "Overall Layout"))))
    session = make_review(workflow, tmp_path / "review")
    evidence = [session.evidence(n)["metadata"]["evidence_id"] for n in (1, 2)]
    session.confirm_stage_review(session.project_id, session.revision, 0, evidence, "Both pages checked")
    workflow.complete_overall_site_recognition((replace(sample_agent2_extraction(), page_number=2,
        inv_list=("INV1",), inv_count=1),))
    context = session.context()
    assert "0" in context["stage_reviews"]
    changes = context["agent2_review"]["extractions"]
    changes[0]["tracker_ocr_fields"][0]["num_str_details"][0]["count"] = "20"
    e2 = session.evidence(2)["metadata"]["evidence_id"]
    preview = session.preview_stage_corrections(session.project_id, session.revision, 1,
        changes, [e2], "Read Tracker quantity from original")
    assert preview["tracker_definitions"][0]["total_count"] == 20
    session.apply(session.project_id, session.revision, preview["preview_id"], "info-fix")
    assert workflow.agent2_tracker_definitions[0].total_count == 20
    assert workflow.snapshot.element_recognition_result is None
    e2 = session.evidence(2)["metadata"]["evidence_id"]
    session.confirm_stage_review(
        session.project_id, session.revision, 1, [e2], "Tracker and INV checked",
        panel_orientation="P-N",
    )
    workflow.fail_element_recognition("YOLO provider failed")
    assert session.context()["diagnostics"]["missing_result_pages"] == [1]
    assert session.context()["diagnostics"]["last_failure"]["error"] == "YOLO provider failed"
    e1 = session.evidence(1)["metadata"]
    op = {"op": "initialize_page", "page_number": 1, "inv_name": "INV1",
          "image_width": e1["image_width"], "image_height": e1["image_height"],
          "reason": "Recover original failed layout page"}
    node = {"op": "add_detection", "kind": "Node", "page_number": 1, "name": "INV1-1",
            "inv_name": "INV1", "bbox": [.05, .05, .9, .9], "reason": "Node boundary in original"}
    preview = session.preview(session.project_id, session.revision, [op, node], [e1["evidence_id"]])
    assert len(preview["changed_nodes"]) == 1
    session.apply(session.project_id, session.revision, preview["preview_id"], "recover-page")
    assert session.result().reviewed_tree.invs[0].nodes[0].name == "INV1-1"
    assert session.context()["diagnostics"]["missing_result_pages"] == []
    assert {"0", "1"} <= session.context()["stage_reviews"].keys()
    fresh = session.evidence(1)["metadata"]["evidence_id"]
    session.confirm_stage_review(session.project_id, session.revision, 2, [fresh],
                                  "Recovered Node; missing children remain documented in issues")
    assert "2" in session.context()["stage_reviews"]


def test_consolidated_overall_review_requires_all_original_pages(drawing, tmp_path):
    from conftest import sample_agent2_extraction
    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    workflow.load_pdf(drawing, 2)
    workflow.complete_page_classification(PageClassificationResult(pages=(
        PageClassification(1, "Overall Layout"), PageClassification(2, "Overall Layout"))))
    workflow.complete_overall_site_recognition((replace(sample_agent2_extraction(),
        raw={"consolidated_page_numbers": [1, 2]}),))
    session = make_review(workflow, tmp_path / "review")
    changes = session.context()["agent2_review"]["extractions"]
    e1 = session.evidence(1)["metadata"]["evidence_id"]
    with pytest.raises(ValueError, match="Every edited page"):
        session.preview_stage_corrections(session.project_id, session.revision, 1,
                                          changes, [e1], "Merged duplicate drawing checked")
    second = session.evidence(2)["metadata"]
    assert second["agent2"][0]["raw"]["consolidated_page_numbers"] == [1, 2]
    preview = session.preview_stage_corrections(session.project_id, session.revision, 1,
        changes, [e1, second["evidence_id"]], "Both duplicate originals checked")
    assert preview["tracker_definitions"]
    partial = session.preview_stage_corrections(session.project_id, session.revision, 1,
        changes, [e1, second["evidence_id"]], "Preserve both source pages", partial=True)
    assert partial["remaining_page_groups"] == [[1, 2]]
    changes[0]["raw"]["consolidated_page_numbers"] = [1]
    with pytest.raises(ValueError, match="preserve each edited Overall page group"):
        session.preview_stage_corrections(session.project_id, session.revision, 1, changes,
            [e1, second["evidence_id"]], "Missing duplicate provenance", partial=True)


def test_agent_cli_v1_review_pipeline_and_artifacts(drawing, tmp_path, monkeypatch, capsys):
    from dataclasses import asdict
    from threading import Event
    from conftest import sample_agent2_extraction
    from count_and_design.application.workspace import agent_operations
    from count_and_design.workspace.cli import main as cand

    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    recognition, review, workspace, gateway = make_workspace(workflow, tmp_path / "runtime")
    discovery = tmp_path / "bridge.json"
    bridge = BridgeServer(gateway, workspace.workspace_id, discovery)
    monkeypatch.setenv("COUNT_DESIGN_BRIDGE_FILE", str(discovery))

    class OfflineProcessTask:
        def run(self, target, payload, *, is_cancelled):
            assert target is agent_operations._run_probe
            assert not is_cancelled()
            assert payload["overall_group"] == [2]
            extraction = asdict(replace(sample_agent2_extraction(), page_number=2,
                                         inv_list=("INV1",), inv_count=1))
            extraction["tracker_ocr_fields"][0]["num_str_details"][0]["count"] = "20"
            return {"candidate": {"extraction": extraction}, "page_number": 2}

        def cancel(self):
            pass

    def run(argv, code=0):
        assert cand(argv) == code
        output = capsys.readouterr().out
        assert len(output.splitlines()) == 1
        response = json.loads(output)
        assert response["api_version"] == 1 and response["ok"] == (code == 0)
        return response["result" if code == 0 else "error"]

    def call(name, args=None, *flags, code=0):
        return run(["--workspace", workspace.workspace_id, "call", name, "--json",
                    json.dumps(args or {}), *flags], code)

    def revision():
        return {"project_id": review.project_id, "expected_review_revision": call("get_status")["review_revision"]}

    def evidence(page):
        result = call("get_review_evidence", {"page_number": page, "max_size": 256})
        assert "data" not in result["images"][0]
        return result["metadata"]

    def confirm(stage, **kwargs):
        return call("confirm_stage_review", {**revision(), "stage": stage, "notes": "Verified offline", **kwargs})

    events = []
    subscriber = workspace.events.subscribe(events.append)
    try:
        assert run(["session", "attach", "--window", bridge.window_id])["workspace_id"] == workspace.workspace_id
        assert events[-1].operation == "attach_cli"
        assert call("import_pdf", {"path": str(drawing)}, code=3)["code"] == "input_required"
        imported = call("import_pdf", {"path": str(drawing), "project_type": "Harness or IBEX", "eor": "EVS"})
        assert imported["page_count"] == 2
        assert imported["review_revision"] == imported["revision"] == call("get_status")["review_revision"]
        pdf_copy = tmp_path / "copy.pdf"
        copied = call("get_artifact", {"kind": "source_pdf"}, "--out", str(pdf_copy))
        assert Path(copied["artifact"]["path"]).read_bytes() == drawing.read_bytes()
        assert call("get_artifact", {"kind": "source_pdf"}, "--out", str(pdf_copy), code=3)["code"] == "output_exists"
        pdf_copy.write_bytes(b"old data")
        call("get_artifact", {"kind": "source_pdf"}, "--out", str(pdf_copy), "--overwrite")
        assert pdf_copy.read_bytes() == drawing.read_bytes()

        release = Event()
        try:
            one = workspace.jobs.submit("probe_yolo", lambda _: release.wait(), auto_start=False)
            two = workspace.jobs.submit("probe_block_table", lambda _: release.wait(), auto_start=False)
            assert call("cancel_recognition", {"job_id": one.operation_id})["job"]["status"] == "cancelled"
            assert call("get_job_status", {"job_id": two.operation_id})["job"]["status"] == "queued"
            call("cancel_recognition", {"job_id": two.operation_id})
        finally:
            release.set()

        workflow.complete_page_classification(PageClassificationResult(pages=(
            PageClassification(1, "Array Layout"), PageClassification(2, "Overall Layout"))))
        assert call("get_project_context", {"stage": 0, "page_number": 1})["agent1_review"]["pages"][0]["page_number"] == 1
        blocked = call("start_recognition", {"stage": 1}, code=3)
        assert blocked["details"]["recovery"] == {"kind": "review_stage", "op": "get_project_context", "args": {"stage": 0}}
        confirm(0)
        workflow.complete_overall_site_recognition((replace(sample_agent2_extraction(), page_number=2,
                                                            inv_list=("INV1",), inv_count=1),))
        assert call("confirm_stage_review", {**revision(), "stage": 1, "notes": "Check direction"},
                    code=3)["details"]["field"] == "panel_orientation"

        monkeypatch.setattr(agent_operations, "ProcessTask", OfflineProcessTask)
        probe = call("probe_overall_page", {"page_number": 2, "request_id": "overall-probe"})
        assert call("probe_overall_page", {"page_number": 2, "request_id": "overall-probe"})["job_id"] == probe["job_id"]
        assert call("wait_for_job", {"job_id": probe["job_id"], "timeout_s": 5})["job"]["status"] == "succeeded"
        report = tmp_path / "overall.json"
        call("get_job_status", {"job_id": probe["job_id"]}, "--out", str(report))
        extraction = json.loads(report.read_text(encoding="utf-8"))["candidate"]["extraction"]
        assert workflow.agent2_tracker_definitions[0].total_count == 19
        preview = call("preview_stage_corrections", {**revision(), "stage": 1, "partial": True,
                       "changes": [extraction], "reason": "Read updated total",
                       "evidence_ids": [evidence(2)["evidence_id"]]})
        assert preview["tracker_definitions"][0]["total_count"] == 20
        old_revision = revision()
        args = {**old_revision, "preview_id": preview["preview_id"], "request_id": "write-once"}
        assert call("apply_corrections", args) == call("apply_corrections", args)
        assert call("apply_corrections", {**args, "request_id": "new"}, code=3)["code"] == "revision_conflict"
        assert set(confirm(1, panel_orientation="P-N")["stage_reviews"]) == {"0", "1"}

        workflow.fail_element_recognition("Offline missing layout page")
        source = evidence(1)
        operations = [
            {"op": "initialize_page", "page_number": 1, "inv_name": "INV1", "image_width": source["image_width"],
             "image_height": source["image_height"], "reason": "Recover the page"},
            {"op": "add_detection", "kind": "Node", "page_number": 1, "name": "INV1-1", "inv_name": "INV1",
             "bbox": [0.05, 0.05, 0.9, 0.9], "reason": "Node boundary in drawing"},
        ]
        rejected = call("preview_corrections", {**revision(), "operations": operations, "evidence_ids": []}, code=3)
        assert rejected["code"] == "invalid_argument"
        assert rejected["details"]["missing_pages"] == [1]
        assert [item["operation_index"] for item in rejected["details"]["affected_operations"]] == [0, 1]
        assert rejected["details"]["recovery"]["op"] == "get_review_evidence"
        assert not rejected["details"]["preview_created"] and not rejected["details"]["changes_applied"]
        preview = call("preview_corrections", {**revision(), "operations": operations,
                                               "evidence_ids": [source["evidence_id"]]})
        assert preview["changed_nodes"]
        assert preview["preview_created"] and not preview["changes_applied"]
        assert preview["review_revision"] == source["review_revision"]
        call("apply_corrections", {**revision(), "preview_id": preview["preview_id"]})
        aligned = call("get_artifact", {"kind": "page_png", "page_number": 1, "resolution": "recognition"})["artifact"]
        assert aligned["width"] == source["image_width"]

        def failed_validation(*_args):
            raise RuntimeError("Offline validation failure")

        original_validate = recognition._run_validation
        monkeypatch.setattr(recognition, "_run_validation", failed_validation)
        validation = confirm(2)
        assert set(validation["stage_reviews"]) == {"0", "1", "2"}
        failed = call("wait_for_job", {"job_id": validation["job_id"], "timeout_s": 15})["job"]
        assert failed["status"] == "failed"
        assert failed["validation"]["passed"] is None
        assert failed["count_import"]["blockers"] == [{"code": "validation_not_ready", "stage_status": "failed"}]
        monkeypatch.setattr(recognition, "_run_validation", original_validate)
        validation = call("retry_validation")
        job = call("wait_for_job", {"job_id": validation["job_id"], "timeout_s": 15})["job"]
        assert job["status"] == "succeeded", job
        assert job["validation"]["passed"] is False and job["validation"]["current"]
        assert job["count_import"] == {"ready": True, "blockers": [], "warnings": ["validation_differences"]}
        status = call("get_status")
        assert set(status["stage_reviews"]) == {"0", "1", "2"}
        assert status["validation"] == job["validation"] and status["count_import"] == job["count_import"]
        differences = call("get_validation_diff", {"page_number": 1})
        assert differences["rows"][0]["node_name"] == "INV1-1"
        assert differences["inv_comparisons"][0]["inv_name"] == "INV1"
        final_json = tmp_path / "final.json"
        call("get_artifact", {"kind": "stage_json", "stage": 3}, "--out", str(final_json))
        assert json.loads(final_json.read_text(encoding="utf-8"))["data"]["count_import"]["invs"]
        assert call("import_reviewed_to_count", revision())["invs"] == 1
        assert call("import_reviewed_to_count", revision(), code=3)["code"] == "replacement_required"
        status = call("get_status")
        assert not status["count_import"]["ready"]
        assert status["count_import"]["blockers"] == [{
            "code": "replacement_required", "replace_existing": True, "expected_project_revision": status["project_revision"],
        }]
        assert call("get_job_status", {"job_id": validation["job_id"]})["job"]["count_import"] == status["count_import"]
        assert workspace.project.project.invs[0].nodes[0].name == "INV1-1"
    finally:
        subscriber.close()
        bridge.close()
        workspace.shutdown()


def test_layout_gaps_and_below_threshold_pages_are_review_candidates(drawing, tmp_path):
    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    workflow.load_pdf(drawing, 6)
    workflow.complete_page_classification(PageClassificationResult(pages=tuple(
        PageClassification(n, "Array Layout" if n in (2, 4) else "Other",
            source=SourceReference(confidence=.2, raw={"min_score": .21}))
        for n in range(1, 7))))
    review = make_review(workflow, tmp_path / "review").classification_review()
    assert review["layout_gaps"] == [3]
    assert review["layout_pages"] == [2, 4]
    assert review["review_pages"] == [1, 2, 3, 4, 5, 6]


def test_failed_detection_context_serializes_for_http(prepared):
    from count_and_design.application.ai_statistics.element_recognition.issues import IssueCode, create_issue

    workflow, vm, session = prepared
    result = workflow.snapshot.element_recognition_result
    issue = create_issue(IssueCode.TRACKER_DETECTION_FAILED, detail="YOLO failed on page 1", page_number=1)
    vm.replace_element_result(replace(result, issues=(issue,)))
    payload = json.loads(json.dumps(session.context()))
    assert payload["diagnostics"]["execution_issues"][0]["level"] == "root_cause"


def test_result_triage_does_not_require_images_or_include_normal_pages(drawing, tmp_path):
    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    workflow.load_pdf(drawing, 2)
    workflow.complete_page_classification(PageClassificationResult(pages=(
        PageClassification(1, "Array Layout", source=SourceReference(confidence=.9, raw={"min_score": .5})),
        PageClassification(2, "Overall Layout", source=SourceReference(confidence=.9, raw={"min_score": .5})),
    )))
    session = make_review(workflow, tmp_path / "review")
    assert session.context()["agent1_review"]["review_pages"] == []
    status = session.confirm_stage_review(session.project_id, session.revision, 0, [],
        "Read existing classification: Layout 1, Overall 2; no score or continuity suspects")
    assert status["stage_reviews"]["0"]["review_mode"] == "result_triage"
    assert status["stage_reviews"]["0"]["inspected_pages"] == []
    assert not session._evidence
