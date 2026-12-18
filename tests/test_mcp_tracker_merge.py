"""Atomic physical-table repairs and the shared 300-operation contract."""

from dataclasses import replace

import pytest
from pydantic import TypeAdapter, ValidationError

from count_and_design.application.ai.types import BoundingBox
from count_and_design.application.ai_statistics.models import InvDraft, NodeDraft, ReviewedTree, SourceReference
from count_and_design.application.ai_statistics.element_recognition.contracts import (
    ElementDetection, ElementPageResult, ElementRecognitionResult, ElementRecognitionRequest,
    NodeStringTableRow, PanelOrientation, TrackerDefinition,
)
from count_and_design.application.workspace.review.corrections import correct_result
from count_and_design.application.workspace.review.correction_schema import CorrectionOperation
from count_and_design.application.workspace.review.tracker_edits import merge_trackers

pytestmark = pytest.mark.unit


def sample():
    node = NodeDraft("DCB-01", recognition_id="n1", panel_orientation="P-E",
                     source=SourceReference(page_number=1, bbox=BoundingBox(0, 0, 300, 100)))
    detections = (
        ElementDetection("n1", "Node", 1., node.source.bbox, 1),
        ElementDetection("a", "Tracker", .9, BoundingBox(10, 10, 60, 30), 1, parent_id="n1"),
        ElementDetection("b", "Tracker", .9, BoundingBox(60, 10, 110, 30), 1, parent_id="n1"),
        ElementDetection("box", "Box", 1., BoundingBox(120, 10, 130, 20), 1, parent_id="n1"),
    )
    page = ElementPageResult(1, "INV1", 320, 100, detections=detections,
                             table_rows=(NodeStringTableRow("DCB-01", 2),))
    result = ElementRecognitionResult(ReviewedTree(invs=(InvDraft("INV1", page=1, nodes=(node,)),
                                                       InvDraft("INV2", page=2))),
                                      pages=(page, replace(page, page_number=2, detections=(), table_rows=())))
    request = ElementRecognitionRequest((), (TrackerDefinition("2-string", 2),),
                                        default_panel_orientation=PanelOrientation.POSITIVE_EAST)
    return result, request


def operation(**values):
    return dict(op="merge_trackers", page_number=1, entity_id="a", other_entity_id="b",
                fragments_confirmed=True, reason="Original confirms two halves of one table", **values)


def test_merge_matches_legacy_pair_and_preserves_unrelated_data():
    result, request = sample()
    merged = correct_result(result, request, [operation()])
    legacy = correct_result(result, request, [
        dict(op="update_detection", page_number=1, entity_id="a", bbox=[10/320, .1, 110/320, .3],
             reason="Verified complete table"),
        dict(op="delete_detection", page_number=1, entity_id="b", reason="Duplicate half removed"),
    ])
    assert merged == legacy
    assert merged.pages[0].detections[1].entity_id == "a"
    assert merged.pages[0].detections[1].bbox == BoundingBox(10, 10, 110, 30)
    assert len(merged.pages[0].detections) == 3
    assert sum(c.tracker_count for c in merged.reviewed_tree.invs[0].nodes[0].tracker_counts) == 1
    assert merged.pages[1] == result.pages[1]
    assert merged.reviewed_tree.invs[1] == result.reviewed_tree.invs[1]
    assert len(result.pages[0].detections) == 4


@pytest.mark.parametrize("change", [
    {"other_entity_id": "a"}, {"other_entity_id": "missing"}, {"other_entity_id": "box"},
    {"fragments_confirmed": False}, {"fragments_confirmed": "true"}, {"fragments_confirmed": 1},
])
def test_rejects_invalid_merge_without_mutation(change):
    result, request = sample()
    with pytest.raises(ValueError):
        correct_result(result, request, [{**operation(), **change}])
    assert len(result.pages[0].detections) == 4


@pytest.mark.parametrize("change", [{"parent_id": "other"}, {"bbox": BoundingBox(60, 40, 110, 60)}])
def test_merge_rejects_other_node_or_row(change):
    result, _ = sample()
    detections = [replace(d, **change) if d.entity_id == "b" else d for d in result.pages[0].detections]
    nodes = {"n1": result.reviewed_tree.invs[0].nodes[0]}
    with pytest.raises(ValueError):
        merge_trackers(detections, operation(), nodes, {})


def test_referenced_continuation_fragment_cannot_be_deleted():
    result, _ = sample()
    with pytest.raises(ValueError, match="continuation layout"):
        merge_trackers(result.pages[0].detections, operation(),
                       {"n1": result.reviewed_tree.invs[0].nodes[0]},
                       {"n1": {"parts": [{"tracker_ids": ["b"]}]}})


def test_merge_schema_is_explicit_and_strict():
    adapter = TypeAdapter(CorrectionOperation)
    assert adapter.validate_python(operation()).op == "merge_trackers"
    value = operation()
    del value["fragments_confirmed"]
    with pytest.raises(ValidationError):
        adapter.validate_python(value)


def test_300_operations_are_accepted_and_301_rejected():
    result, request = sample()
    op = dict(op="rename_node", page_number=1, entity_id="n1", name="DCB-01", reason="Verified label")
    assert correct_result(result, request, [op] * 300).pages[1] == result.pages[1]
    with pytest.raises(ValueError, match="1..300"):
        correct_result(result, request, [op] * 301)
