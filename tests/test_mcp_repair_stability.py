"""Repairs survive dependent rebuilds and local edits preserve unrelated evidence."""
from dataclasses import replace

import pytest
from pydantic import TypeAdapter, ValidationError

from count_and_design.application.ai_statistics.element_recognition.issues import IssueCode, create_issue
from count_and_design.application.ai_statistics.element_recognition.issue_review import with_issues
from count_and_design.application.workspace.review.corrections import correct_result
from count_and_design.application.workspace.review.correction_schema import CorrectionOperation
from test_mcp_semantic_edits import with_scale, op, cluster, continuation_sample, source_geometry

pytestmark = pytest.mark.unit


def node(result):
    return result.reviewed_tree.invs[0].nodes[0]


def manual_rows():
    return op("replace_node_rows", entity_id="n1", rows=[
        {"name": "Verified row", "entries": [{"rackings": "1+1", "length_str": ""}]}])


def reviewed_boxes():
    result, request = with_scale()
    return correct_result(result, request, [op("replace_lynx_clusters", clusters=[cluster()]),
        op("set_node_box", entity_id="n1", associated_box_id="reviewed-box")]), request


@pytest.mark.parametrize("malformed", [False, True])
def test_merged_label_diagnostics_need_every_explicit_target_and_preserve_history(malformed):
    from count_and_design.application.workspace.review.lynx_edits import edit_semantics
    result, _ = reviewed_boxes()
    inv = result.reviewed_tree.invs[0]
    existing = inv.clusters[0].boxes[0]
    keys = [f"p1:cluster-box:p1:region0:box{i}" for i in (1, 2)]
    boxes = (replace(existing, recognition_id=keys[0], label=""),
             replace(existing, recognition_id=keys[1], label="INV1-LBD2"))
    nodes = (replace(inv.nodes[0], associated_box_id=keys[0]),
             replace(inv.nodes[0], recognition_id="n2", name="INV1-LBD2", associated_box_id=keys[1]))
    result = replace(result, reviewed_tree=replace(result.reviewed_tree, invs=(
        replace(inv, nodes=nodes, clusters=(replace(inv.clusters[0], boxes=boxes),)), *result.reviewed_tree.invs[1:])))
    occurrences = [f"Cluster 0 Box {i} has no unique readable label; review its spatial match." for i in (1, 2)]
    if malformed:
        occurrences.append("Unknown label target; cannot prove resolution")
    failure = create_issue(IssueCode.LYNX_PROVIDER_UNAVAILABLE, page_number=1, entity_id="label-diagnostic",
        component="label_ocr", error_type="missing_label", occurrences=occurrences,
        detail=occurrences[0] + " (+1 more occurrences)")
    service = create_issue(IssueCode.LYNX_PROVIDER_UNAVAILABLE, page_number=1, entity_id="service-failure",
                           component="label_ocr", error_type="service", detail="OCR request failed")
    result = with_issues(result, [failure, service])
    first = edit_semantics(result, [op("update_lynx_box", entity_id=keys[0], label="INV1-LBD1")])
    assert failure in first.all_issues  # The valid second label was not explicitly reviewed yet.
    second = edit_semantics(first, [op("update_lynx_box", entity_id=keys[1], label="INV1-LBD2")])
    assert service in second.all_issues
    if malformed:
        assert failure in second.all_issues and not second.raw.get("resolved_execution_issues")
    else:
        assert failure not in second.all_issues
        archived = second.raw["resolved_execution_issues"]
        assert len(archived) == 1 and archived[0]["params"]["occurrences"] == occurrences
        assert archived[0]["entity_id"] == failure.entity_id
        again = edit_semantics(second, [op("update_lynx_box", entity_id=keys[1], label="INV1-LBD2")])
        assert again.raw["resolved_execution_issues"] == archived
    assert "resolved_execution_issues" not in result.raw and result.all_issues == (failure, service)


def test_manual_rows_survive_cab_and_scale_rebuilds_with_consistent_counts():
    result, request = with_scale()
    updated = correct_result(result, request, [manual_rows(), op("delete_cab_segment", segment_index=0)])
    assert "rows" in node(updated).manual_fields
    assert node(updated).cab_status == "unreachable"
    assert sum(c.tracker_count for c in node(updated).tracker_counts) == 2
    assert node(updated).ocr_string_count == node(result).ocr_string_count
    connected = correct_result(updated, request, [op("add_cab_segment", start=[0., .25], end=[2/3, .25]),
                                                 op("set_page_scale", feet_per_pixel=1.)])
    assert node(connected).rows == node(updated).rows
    assert node(connected).tracker_counts == node(updated).tracker_counts
    assert node(connected).cab_status == "auto"
    assert connected.reviewed_tree.invs[1] == result.reviewed_tree.invs[1]
    assert any(i.code == "tracker_string_balance_failed" for i in connected.all_issues)


def test_manual_rows_and_counters_survive_continuation_rebuild():
    result, request, continuation = continuation_sample()
    result = replace(result, reviewed_tree=replace(result.reviewed_tree, project_type="LYNX"))
    fixed = correct_result(result, request, [manual_rows(), continuation])
    assert sum(c.tracker_count for c in node(fixed).tracker_counts) == 2
    again = correct_result(fixed, request, [continuation])
    assert node(again).rows == node(fixed).rows
    assert node(again).tracker_counts == node(fixed).tracker_counts
    assert source_geometry(again) == source_geometry(result)


def test_update_racking_marks_manual_rows_and_survives_next_rebuild():
    result, request = with_scale()
    row = node(result).rows[0]
    from count_and_design.application.workspace.review.node_edits import row_identity
    fixed = correct_result(result, request, [op("update_racking", entity_id="n1",
        row_id=row_identity(node(result), row, 0), entry_index=0, rackings="1+1+1")])
    again = correct_result(fixed, request, [op("set_page_scale", feet_per_pixel=1.)])
    assert "rows" in node(fixed).manual_fields
    assert node(again).rows == node(fixed).rows
    assert node(again).tracker_counts == node(fixed).tracker_counts


def test_cab_add_is_idempotent_without_renumbering_legacy_duplicates():
    result, request = with_scale()
    page = result.pages[0]
    duplicated = replace(page, cab_segments=page.cab_segments * 2)
    result = replace(result, pages=(duplicated, *result.pages[1:]))
    addition = op("add_cab_segment", start=[.2, .25], end=[.2, .5])
    fixed = correct_result(result, request, [addition])
    assert fixed.pages[0].cab_segments[:2] == duplicated.cab_segments
    again = correct_result(fixed, request, [op("add_cab_segment", start=[.2, .5], end=[.2, .25])])
    assert again.pages[0].cab_segments == fixed.pages[0].cab_segments
    deleted = correct_result(fixed, request, [op("delete_cab_segment", segment_index=2)])
    assert deleted.pages[0].cab_segments == duplicated.cab_segments
    with pytest.raises(ValueError, match="Duplicate CAB"):
        correct_result(result, request, [op("replace_cab_segments", segments=[
            {"start": [0., .25], "end": [2/3, .25]},
            {"start": [2/3, .25], "end": [0., .25]}])])


def test_local_box_edit_preserves_unrelated_objects_and_sources():
    result, request = reviewed_boxes()
    addition = {**cluster()["boxes"][0], "entity_id": "second-box", "name": "Box 2", "label": ""}
    fixed = correct_result(result, request, [op("add_lynx_box", cluster_id="reviewed-cluster", box=addition)])
    before = fixed.reviewed_tree.invs[0].clusters[0]
    updated = correct_result(fixed, request, [op("update_lynx_box", entity_id="second-box",
                                               label="INV1-LBD2", label_bbox=None)])
    after = updated.reviewed_tree.invs[0].clusters[0]
    assert after.boxes[0] == before.boxes[0]
    assert after.source == before.source
    assert after.boxes[1].label == "INV1-LBD2" and after.boxes[1].label_bbox is None
    assert node(updated).associated_box_id == "reviewed-box"
    # Semantic Label detections reflect the edited label; physical equipment is fixed.
    assert [[(d.entity_id, d.bbox, d.parent_id) for d in p.detections if d.kind in {"Node", "Tracker"}]
            for p in updated.pages] == [
        [(d.entity_id, d.bbox, d.parent_id) for d in p.detections if d.kind in {"Node", "Tracker"}]
        for p in fixed.pages]
    assert updated.pages[0].cab_segments == fixed.pages[0].cab_segments
    assert updated.reviewed_tree.invs[1] == result.reviewed_tree.invs[1]


def test_add_and_assign_box_is_atomic_and_delete_requires_reference_repair():
    result, request = reviewed_boxes()
    new_box = {**cluster()["boxes"][0], "entity_id": "replacement", "name": "Replacement"}
    fixed = correct_result(result, request, [op("add_lynx_box", cluster_id="reviewed-cluster",
                                               box=new_box, node_entity_id="n1"),
                                            op("delete_lynx_box", entity_id="reviewed-box")])
    assert node(fixed).associated_box_id == "replacement"
    assert node(fixed).associated_box == "Replacement"
    assert node(fixed).total_cab_length == "65ft"
    with pytest.raises(ValueError, match="still referenced"):
        correct_result(fixed, request, [op("delete_lynx_box", entity_id="replacement")])
    cleared = correct_result(fixed, request, [op("delete_lynx_box", entity_id="replacement"),
        op("set_node_box", entity_id="n1", associated_box_id="")])
    assert not cleared.reviewed_tree.invs[0].clusters[0].boxes
    assert not node(cleared).associated_box_id


@pytest.mark.parametrize("values", [{}, {"bbox": [0., 0., .1, .1]}, {"name": " "}])
def test_local_box_update_rejects_empty_or_invalid_fields(values):
    result, request = reviewed_boxes()
    with pytest.raises(ValueError):
        correct_result(result, request, [{**op("update_lynx_box", entity_id="reviewed-box"), **values}])


@pytest.mark.parametrize("operation", [
    op("add_lynx_box", cluster_id="reviewed-cluster", box=cluster()["boxes"][0]),
    op("update_lynx_box", entity_id="reviewed-box", label="INV1-LBD1"),
    op("delete_lynx_box", entity_id="reviewed-box"),
])
def test_local_box_tools_have_strict_mcp_schemas(operation):
    adapter = TypeAdapter(CorrectionOperation)
    assert adapter.validate_python(operation).op == operation["op"]
    with pytest.raises(ValidationError):
        adapter.validate_python({**operation, "unknown_field": True})


def test_resolved_label_warning_is_removed_without_hiding_provider_failure():
    result, request = reviewed_boxes()
    key = "p1:cluster-box:p1:region0:box1"
    c = cluster(key)
    c["boxes"][0]["label"] = ""
    result = correct_result(result, request, [op("replace_lynx_clusters", clusters=[c]),
        op("set_node_box", entity_id="n1", associated_box_id=key)])
    resolved = create_issue(IssueCode.LYNX_PROVIDER_UNAVAILABLE, page_number=1,
        detail="Cluster 0 Box 1 has no unique readable label; review its spatial match.")
    failure = create_issue(IssueCode.LYNX_PROVIDER_UNAVAILABLE, page_number=1, detail="OCR request failed")
    result = with_issues(result, [*result.all_issues, resolved, failure])
    fixed = correct_result(result, request, [op("update_lynx_box", entity_id=key, label="INV1-LBD1")])
    assert failure in fixed.all_issues
    assert resolved not in fixed.all_issues


def test_length_check_uses_reviewed_rows_without_changing_ocr():
    from count_and_design.application.ai_statistics.element_recognition.service import annotate_tracker_length_outliers
    from count_and_design.application.ai_statistics.models import RowDraft, RackingEntryDraft
    from test_agent3_tracker_lengths import _node, _tracker, _page, _result, DEFINITIONS
    single = _node("CBX01", 1, 1, 1)
    wrong_ocr = _node("CBX02", 1, 2, 2)
    full_pair = _node("CBX03", 1, 2, 3)
    page = _page(1, (_tracker(1, 1, single.recognition_id, 100.),
                     _tracker(1, 2, wrong_ocr.recognition_id, 100.),
                     _tracker(1, 3, full_pair.recognition_id, 200.)))
    result = _result((single, wrong_ocr, full_pair), (page,))
    assert any(i.entity_id == wrong_ocr.recognition_id for i in
               annotate_tracker_length_outliers(result, DEFINITIONS).all_issues)
    corrected = replace(wrong_ocr, source=replace(wrong_ocr.source, page_number=1), manual_fields=("rows",),
        rows=(RowDraft("Reviewed", racking_entries=(RackingEntryDraft(rackings="1"),)),))
    fixed = annotate_tracker_length_outliers(_result((single, corrected, full_pair), (page,)), DEFINITIONS)
    assert not fixed.all_issues
    assert fixed.reviewed_tree.invs[0].nodes[1].ocr_string_count == 2


def test_continuation_length_outlier_maps_back_to_both_original_fragments():
    from count_and_design.application.ai_statistics.element_recognition.service import annotate_tracker_length_outliers
    from count_and_design.application.ai_statistics.models import RowDraft, RackingEntryDraft
    from test_agent3_tracker_lengths import _node, _tracker
    result, request, continuation = continuation_sample(fragments=True)
    result = replace(result, reviewed_tree=replace(result.reviewed_tree, project_type="LYNX"))
    fixed = correct_result(result, request, [continuation,
        op("replace_node_rows", entity_id="n1", rows=[
            {"name": "Merged physical tracker", "entries": [{"rackings": "1", "length_str": ""}]}])])
    inv = fixed.reviewed_tree.invs[0]
    others = (_node("N2", 1, 1, 2), _node("N3", 1, 1, 3))
    trackers = tuple(_tracker(1, i, n.recognition_id, 40.) for i, n in enumerate(others, 2))
    fixed = replace(fixed, reviewed_tree=replace(fixed.reviewed_tree,
        invs=(replace(inv, nodes=(*inv.nodes, *others)), *fixed.reviewed_tree.invs[1:])),
        pages=(replace(fixed.pages[0], detections=(*fixed.pages[0].detections, *trackers)), *fixed.pages[1:]))
    annotated = annotate_tracker_length_outliers(fixed, request.tracker_definitions)
    warning, = [i for i in annotated.all_issues if i.code == "tracker_length_outlier"]
    assert warning.entity_id == "n1"
    assert warning.page_number == 1
    assert warning.params["count"] == 1
    assert set(warning.params["outliers"][0]["tracker_ids"]) == {"t1", "foreign"}
    assert {d.entity_id for p in annotated.pages for d in p.detections
            if d.kind == "Tracker" and warning.code in d.issues} == {"t1", "foreign"}


@pytest.mark.parametrize("label,duplicate", [("", False), ("unknown", False), ("INV1-LBD1", True)])
def test_unresolved_label_warning_is_retained(label, duplicate):
    result, request = reviewed_boxes()
    key = "p1:cluster-box:p1:region0:box1"
    c = cluster(key)
    if duplicate:
        c["boxes"].append({**c["boxes"][0], "entity_id": "duplicate"})
    result = correct_result(result, request, [op("replace_lynx_clusters", clusters=[c]),
        op("set_node_box", entity_id="n1", associated_box_id=key)])
    warning = create_issue(IssueCode.LYNX_PROVIDER_UNAVAILABLE, page_number=1,
        detail="Cluster 0 Box 1 has no unique readable label; review its spatial match.")
    result = with_issues(result, [*result.all_issues, warning])
    fixed = correct_result(result, request, [op("update_lynx_box", entity_id=key, label=label)])
    assert warning in fixed.all_issues


def test_moving_box_clears_stale_match_point_and_rechecks_reachability():
    result, request = reviewed_boxes()
    inv = result.reviewed_tree.invs[0]
    c = inv.clusters[0]
    b = replace(c.boxes[0], cab_match=(200., 50.))
    c = replace(c, source=replace(c.source, bbox=replace(c.source.bbox, y2=200)))
    result = replace(result, reviewed_tree=replace(result.reviewed_tree,
        invs=(replace(inv, clusters=(replace(c, boxes=(b,)),)), *result.reviewed_tree.invs[1:])))
    fixed = correct_result(result, request, [op("update_lynx_box", entity_id=b.recognition_id,
        bbox=[196/300, 180/200, 204/300, 188/200])])
    actual = fixed.reviewed_tree.invs[0].clusters[0].boxes[0]
    assert actual.cab_match is None
    assert actual.label_bbox == b.label_bbox
    assert node(fixed).cab_status == "unreachable"
    assert not node(fixed).cab_path and not node(fixed).total_cab_length


def test_length_check_preserves_unanchored_manual_nodes():
    from count_and_design.application.ai_statistics.element_recognition.service import annotate_tracker_length_outliers
    from count_and_design.application.ai_statistics.models import NodeDraft, RowDraft, RackingEntryDraft
    result, request = with_scale()
    inv = result.reviewed_tree.invs[0]
    manual = NodeDraft("Manual", manual_fields=("rows",), rows=(
        RowDraft("Row", racking_entries=(RackingEntryDraft(rackings="1"),)),))
    result = replace(result, reviewed_tree=replace(result.reviewed_tree,
        invs=(replace(inv, nodes=(*inv.nodes, manual)), *result.reviewed_tree.invs[1:])))
    fixed = annotate_tracker_length_outliers(result, request.tracker_definitions)
    assert fixed.reviewed_tree.invs[0].nodes[-1] == manual
