"""General other-block ownership policy: candidates, guarded deletion and publication."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_codex_integration import app, drawing, prepared
from count_and_design.application.ai.types import BoundingBox
from count_and_design.application.ai_statistics.models import (
    DetectionAnnotation, RowDraft, SourceReference, TrackerQuantity,
)
from count_and_design.application.ai_statistics.element_recognition.contracts import (
    ElementDetection, NodeStringTableRow,
)
from count_and_design.gui.views.ai_statistics.tab import AIStatisticsTab
from count_and_design.application.workspace.review.corrections import correct_result
from count_and_design.application.workspace.review.other_block_regions import EXCLUSIONS_KEY, other_block_candidates
from count_and_design.application.workspace.review.verification import result_checks


pytestmark = [pytest.mark.integration, pytest.mark.slow]

pytestmark = pytest.mark.integration


@pytest.fixture
def background(prepared):
    workflow, vm, session = prepared
    workflow.update_overall_site_orientation("P-N")
    result = session.result()
    inv = result.reviewed_tree.invs[0]
    placeholder = replace(inv.nodes[0], source=SourceReference(page_number=1, bbox=BoundingBox(50, 50, 450, 450)),
                          ocr_string_count=0, has_ocr_string_count=False, tracker_counts=(), rows=())
    valid = replace(inv.nodes[0], name="INV1-CBX-02", recognition_id="n2",
                    source=SourceReference(page_number=1, bbox=BoundingBox(550, 550, 950, 950)),
                    ocr_string_count=3, rows=(RowDraft("Row1", rackings=("3 P",)),),
                    tracker_counts=(TrackerQuantity("3-STR", 1),))
    page = replace(result.pages[0], table_rows=(NodeStringTableRow(valid.name, 3),), detections=(
        replace(result.pages[0].detections[0], bbox=placeholder.source.bbox),
        result.pages[0].detections[1],
        replace(result.pages[0].detections[2], parent_id="n2", bbox=BoundingBox(560, 560, 570, 570)),
        ElementDetection("n2", "Node", .9, valid.source.bbox, 1, label=valid.name),
        ElementDetection("t2", "Tracker", .9, BoundingBox(600, 600, 900, 625), 1, parent_id="n2"),
    ))
    vm.replace_element_result(replace(result, pages=(page,), reviewed_tree=replace(result.reviewed_tree,
                                invs=(replace(inv, nodes=(placeholder, valid)),))))
    return workflow, vm, session


def operation():
    return {"op": "delete_other_block_region", "page_number": 1, "entity_id": "n1",
            "other_block_confirmed": True,
            "reason": "Original drawing has no label or Box; block boundary establishes another block's background area"}


def replace_first(result, **changes):
    inv = result.reviewed_tree.invs[0]
    return replace(result, reviewed_tree=replace(result.reviewed_tree,
        invs=(replace(inv, nodes=(replace(inv.nodes[0], **changes), *inv.nodes[1:])),)))


def test_other_block_candidate_never_deletes_without_review(background):
    workflow, _, session = background
    before = session.result()
    candidates = other_block_candidates(before)
    assert len(candidates) == 1
    assert candidates[0]["entity_id"] == "n1"
    assert candidates[0]["tracker_detection_ids"] == ["t1"]
    assert candidates[0]["deletion_eligible"]
    assert candidates[0]["requires_visual_ownership_confirmation"]
    assert candidates[0]["bbox"] == [.05, .05, .45, .45]
    assert len(before.reviewed_tree.invs[0].nodes) == 2
    context = session.context(stage=2)
    assert context["other_block_region_candidates"] == candidates
    assert any("delete_other_block_region" in rule for rule in context["rules"])
    assert any("delete_other_block_region" in op for op in context["supported_operations"])
    checks = result_checks(before, SimpleNamespace(passed=True), workflow.element_recognition_request_metadata)
    assert checks["other_block_region_candidates"] == candidates
    assert checks["excluded_other_block_regions"] == []


@pytest.mark.parametrize("confirmed", [False, None, 1, "true"])
def test_other_block_requires_explicit_evidence_assertion(background, confirmed):
    workflow, _, session = background
    with pytest.raises(ValueError, match="ownership"):
        correct_result(session.result(), workflow.element_recognition_request_metadata,
                       [{**operation(), "other_block_confirmed": confirmed}])


@pytest.mark.parametrize("protected", ["name", "ocr_count", "ocr_present", "table", "ocr_label", "detection_label", "box_parent", "box_inside"])
def test_other_block_protects_real_labels_tables_and_boxes(background, protected):
    workflow, _, session = background
    before = session.result()
    if protected == "name": before = replace_first(before, name="INV1-CBX-01")
    if protected == "ocr_count": before = replace_first(before, ocr_string_count=3)
    if protected == "ocr_present": before = replace_first(before, has_ocr_string_count=True)
    if protected == "table":
        before = replace(before, pages=(replace(before.pages[0], table_rows=(NodeStringTableRow("Node1", 0),)),))
    if protected == "ocr_label":
        before = replace_first(before, annotations=(DetectionAnnotation("Node1",
            SourceReference(raw={"ocr_text": "INV1 CBX-01"})),))
    if protected == "detection_label":
        before = replace(before, pages=(replace(before.pages[0], detections=tuple(
            replace(d, label="INV1-CBX-01") if d.entity_id == "n1" else d
            for d in before.pages[0].detections)),))
    if protected in {"box_parent", "box_inside"}:
        before = replace(before, pages=(replace(before.pages[0], detections=(*before.pages[0].detections,
            ElementDetection("extra-box", "Box", .9, BoundingBox(80, 80, 90, 90), 1,
                             parent_id="n1" if protected == "box_parent" else "n2"))),))
    assert not other_block_candidates(before)
    with pytest.raises(ValueError, match="unnamed Node"):
        correct_result(before, workflow.element_recognition_request_metadata, [operation()])


@pytest.mark.parametrize("ambiguous", ["foreign_inside", "owned_outside"])
def test_other_block_rejects_ambiguous_tracker_ownership(background, ambiguous):
    workflow, _, session = background
    before = session.result()
    extra = ElementDetection("ambiguous", "Tracker", .9,
        BoundingBox(100, 150, 400, 175) if ambiguous == "foreign_inside" else BoundingBox(600, 650, 900, 675),
        1, parent_id="n2" if ambiguous == "foreign_inside" else "n1")
    before = replace(before, pages=(replace(before.pages[0], detections=(*before.pages[0].detections, extra)),))
    candidate = other_block_candidates(before)[0]
    assert not candidate["deletion_eligible"]
    assert candidate["blocking_detection_ids"] == ["ambiguous"]
    with pytest.raises(ValueError, match="unambiguous"):
        correct_result(before, workflow.element_recognition_request_metadata, [operation()])


def test_other_block_atomic_delete_preserves_neighbor_geometry_and_ocr(background):
    workflow, _, session = background
    before = session.result()
    candidate = correct_result(before, workflow.element_recognition_request_metadata, [operation()])
    assert [n.recognition_id for n in candidate.reviewed_tree.invs[0].nodes] == ["n2"]
    assert candidate.reviewed_tree.invs[0].nodes[0] == before.reviewed_tree.invs[0].nodes[1]
    retained = {d.entity_id: d for d in candidate.pages[0].detections}
    assert set(retained) == {"n2", "t2", "b1"}
    assert all(replace(d, issues=()) == replace(retained[d.entity_id], issues=())
               for d in before.pages[0].detections if d.entity_id in retained)
    assert candidate.pages[0].table_rows == before.pages[0].table_rows
    assert not other_block_candidates(candidate)
    assert "n1" not in {i.entity_id for i in candidate.all_issues}
    record = candidate.raw[EXCLUSIONS_KEY][0]
    assert record["tracker_detection_ids"] == ["t1"]
    assert record["reason"] == operation()["reason"]
    assert candidate.to_dict()["raw"][EXCLUSIONS_KEY] == [record]
    assert EXCLUSIONS_KEY not in before.raw


def test_other_block_preview_publish_guards_and_audit(background, app):
    _, vm, session = background
    widget = AIStatisticsTab(view_model=vm)
    context = session.context(stage=2)
    with pytest.raises(ValueError, match="evidence_ids"):
        session.preview(session.project_id, session.revision, [operation()], [])
    evidence = session.evidence(1)["metadata"]
    assert evidence["other_block_region_candidates"] == context["other_block_region_candidates"]
    revision = session.revision
    preview = session.preview(session.project_id, revision, [operation()], [evidence["evidence_id"]])
    assert preview["deleted_node_ids"] == ["n1"]
    assert preview["deleted_tracker_ids"] == ["t1"]
    assert not preview["changed_nodes"]
    assert not preview["repair_checks"]["other_block_region_candidates"]
    assert len(session.result().reviewed_tree.invs[0].nodes) == 2  # Preview is read-only.
    receipt = session.apply(session.project_id, revision, preview["preview_id"], "exclude-background")
    assert receipt["preview_matches_published"]
    assert receipt["repair_checks"] == preview["repair_checks"]
    assert session.apply(session.project_id, revision, preview["preview_id"], "exclude-background") == receipt
    record = json.loads(Path(receipt["audit_path"]).read_text(encoding="utf-8"))
    assert record["operations"] == [operation()]
    assert len(record["before"]["reviewed_tree"]["invs"][0]["nodes"]) == 2
    assert len(record["after"]["reviewed_tree"]["invs"][0]["nodes"]) == 1
    assert record["after"]["raw"][EXCLUSIONS_KEY][0]["entity_id"] == "n1"
    with pytest.raises(ValueError, match="Revision conflict"):
        session.preview(session.project_id, revision, [operation()], [evidence["evidence_id"]])
    widget.close()
