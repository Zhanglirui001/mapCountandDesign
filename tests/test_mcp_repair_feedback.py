from pathlib import Path
"""Production-consistent diagnoses, concise effects and dependency-safe batches."""

from dataclasses import replace

import pytest

from count_and_design.application.ai_statistics.element_recognition.cab_contracts import CabSegment
from count_and_design.application.ai_statistics.element_recognition.issues import IssueCode, create_issue
from count_and_design.application.workspace.review.corrections import correct_result
from count_and_design.application.workspace.review.repair_diagnostics import repair_diagnostics
from count_and_design.application.workspace.review.repair_effects import repair_effects
from count_and_design.application.workspace.review.repair_plans import scoped_checks
from count_and_design.application.workspace.review.feedback import compact_feedback
from count_and_design.application.workspace.review.repair_scope import batch_operations, digest, pack_scopes
from count_and_design.application.workspace.review.verification import issue_changes
from count_and_design.integration.bridge.protocol import _compact_review
from test_mcp_semantic_edits import with_scale, op
from test_mcp_repair_stability import manual_rows, reviewed_boxes
from test_repair_plans import prepared, merge, Job

pytestmark = pytest.mark.unit


def test_compact_summary_preserves_all_mismatches_and_is_idempotent():
    same = {"page_number": 1, "node_name": "ok", "calculated_total": 2, "ocr_total": 2}
    mismatch = {"page_number": 2, "node_name": "conflict", "calculated_total": 21, "ocr_total": 22}
    full = {"repair_complete": False, "remaining_issues": 1, "result_path": "full-result.json",
            "corrections": [{"operations": ["large audit"]}], "validation": {
                "passed": False, "calculated_grand_total": 23, "ocr_grand_total": 24,
                "differences": [same, mismatch],
                "inv_comparisons": [{"page": 1, "inv_name": "balanced-inv", "calculated_total": 23,
                                     "ocr_total": 23, "nodes": [mismatch]}],
                "tracker_comparisons": [{"tracker_type": "three", "structure_total": 7, "ocr_total": 7}],
                "count_import": {"full_structure": [same] * 100}}}
    compact = compact_feedback(full)
    assert compact["repair_complete"] is False and compact["remaining_issues"] == 1
    assert compact["validation"]["differences"] == [mismatch]
    assert compact["validation"]["compared_nodes"] == 2
    assert compact["validation"]["inv_comparisons"][0]["inv_name"] == "balanced-inv"
    assert "nodes" not in compact["validation"]["inv_comparisons"][0]
    assert "count_import" not in compact["validation"] and compact["correction_count"] == 1
    assert compact_feedback(compact) == compact
    assert full["validation"]["differences"] == [same, mismatch]


def test_compact_summary_keeps_missing_ocr_even_when_totals_are_zero():
    value = {"validation": {"passed": False, "differences": [], "inv_comparisons": [{
        "inv_name": "INV1", "page": 1, "calculated_total": 0, "ocr_total": 0,
        "nodes": [{"inv_name": "INV1", "node_name": "unreadable", "recognition_id": "n1",
                   "calculated_total": 0, "ocr_total": 0, "ocr_total_present": False}]}]}}
    compact = compact_feedback(value)
    assert compact["validation"]["passed"] is False
    assert compact["validation"]["missing_ocr_nodes"][0]["recognition_id"] == "n1"
    assert compact["validation"]["inv_comparisons"][0]["inv_name"] == "INV1"
    assert compact_feedback(compact) == compact


def node(result):
    return result.reviewed_tree.invs[0].nodes[0]


def force_route_check(result, segments):
    inv = result.reviewed_tree.invs[0]
    current = replace(inv.nodes[0], cab_status="unreachable", cab_path=())
    return replace(result, pages=(replace(result.pages[0], cab_segments=segments), *result.pages[1:]),
        reviewed_tree=replace(result.reviewed_tree, invs=(replace(inv, nodes=(current,)), *result.reviewed_tree.invs[1:])))


@pytest.mark.parametrize("segments,reason", [
    ((CabSegment((0, 50), (100, 50)),), "box_not_on_network"),
    ((CabSegment((150, 50), (220, 50)),), "node_not_on_network"),
    ((CabSegment((0, 50), (100, 50)), CabSegment((160, 50), (220, 50))), "disconnected_components"),
    ((CabSegment((130, 150), (160, 150)),), "box_not_on_network"),
    ((), "no_cab_segments"),
    ((CabSegment((0, 50), (180, 50)),), "reachable"),
    ((CabSegment((10, 30), (200, 30)), CabSegment((200, 30), (200, 70)),
      CabSegment((10, 70), (200, 70))), "ambiguous_route"),
])
def test_diagnosis_agrees_with_production_network_and_preserves_result(segments, reason):
    result, request = with_scale()
    result = force_route_check(result, segments)
    original = digest(result)
    diagnostic = repair_diagnostics(result, node_ids={"n1"})[0]
    assert diagnostic["reason"] == reason
    if segments and segments[0].start == (130, 150):
        assert diagnostic["causes"] == ["box_not_on_network", "node_not_on_network"]
    if reason == "disconnected_components":
        assert diagnostic["box_component"] not in diagnostic["node_components"]
    if reason == "reachable":
        assert diagnostic["box_anchor"]["accepted"]
        assert diagnostic["box_anchor"]["segment_index_space"] == "measurement_view_not_source_edit_indices"
        assert diagnostic["box_anchor"]["distance_pixels"] > diagnostic["snap_pixels"]
    assert digest(result) == original
    fixed = correct_result(result, request, [op("replace_cab_segments", segments=[
        {"start": [s.start[0]/300, s.start[1]/200], "end": [s.end[0]/300, s.end[1]/200]} for s in segments])])
    assert (node(fixed).cab_status == "auto") == (reason == "reachable")


def test_box_candidates_distinguish_exclusions_from_label_hints():
    result, _ = with_scale()
    inv = result.reviewed_tree.invs[0]
    c = inv.clusters[0]
    original_box = c.boxes[0]
    occupied = replace(original_box, recognition_id="occupied", label="different")
    missing = replace(original_box, recognition_id="missing", label="", source=replace(original_box.source, bbox=None))
    other = replace(inv.nodes[0], recognition_id="n2", name="Other Node", associated_box_id="occupied")
    result = replace(result, reviewed_tree=replace(result.reviewed_tree,
        invs=(replace(inv, clusters=(replace(c, boxes=(*c.boxes, occupied, missing)),),
                      nodes=(*inv.nodes, other)), *result.reviewed_tree.invs[1:])))
    diagnostic = repair_diagnostics(result, node_ids={"n1"}, include_candidates=True)[0]
    candidates = {b["entity_id"]: b for b in diagnostic["box_candidates"]}
    assert candidates[original_box.recognition_id]["label_match"] == "unique_match"
    assert not candidates["occupied"]["can_assign"]
    assert candidates["occupied"]["exclusion_reasons"] == ["assigned_to_other_node"]
    assert candidates["occupied"]["label_match"] == "different"
    assert candidates["missing"]["exclusion_reasons"] == ["box_geometry_missing"]
    assert all(c["route_evaluation"] == "not_evaluated" for c in candidates.values())


def test_diagnosis_uses_continuation_cab_without_moving_sources():
    from count_and_design.application.ai_statistics.element_recognition.contracts import ElementDetection
    result, request = with_scale()
    result = force_route_check(result, ())
    detection = ElementDetection("n1", "Node", 1., node(result).source.bbox, 1, label=node(result).name)
    result = replace(result, pages=(replace(result.pages[0], detections=(*result.pages[0].detections, detection)),
                                    *result.pages[1:]))
    result = replace(result, pages=(result.pages[0], replace(result.pages[1],
        cab_segments=(CabSegment((0, 50), (200, 50)),))))
    operation = op("set_continuation_layout", entity_id="n1", alignment_confirmed=True, parts=[{
        "page_number": 2, "source_label": "MATCHLINE A", "reference_label": "MATCHLINE A",
        "source_line": [0., 0., 1., 0.], "reference_line": [0., 0., 1., 0.],
        "source_region": [0., 0., 1., 1.], "tracker_ids": [], "cab_segment_indices": [0]}])
    updated = correct_result(result, request, [operation])
    assert node(updated).cab_status == "auto"
    probe = force_route_check(updated, ())
    original = digest(probe)
    assert repair_diagnostics(probe, node_ids={"n1"})[0]["reason"] == "reachable"
    assert digest(probe) == original and not probe.pages[0].cab_segments


def test_stale_continuation_is_reported_without_mutation():
    result, _ = with_scale()
    result = force_route_check(result, ())
    result = replace(result, raw={**result.raw, "matchline_layouts": {"n1": {
        "type": "continuation", "parts": [{"page_number": 99}], "image_width": 300, "image_height": 200}}})
    original = digest(result)
    assert repair_diagnostics(result, node_ids={"n1"})[0]["reason"] == "geometry_unavailable"
    assert digest(result) == original


def test_scale_effects_show_lengths_without_repeating_unchanged_rows_or_paths():
    result, request = with_scale()
    operations = [op("set_page_scale", feet_per_pixel=1.)]
    updated = correct_result(result, request, operations)
    effects = repair_effects(result, updated, request, operations)
    actual = effects["nodes"][0]
    assert actual["entity_id"] == "n1"
    assert actual["changes"]["total_cab_length"] == {"before": "65ft", "after": "130ft"}
    assert "cab_path" not in actual["changes"] and not actual["row_changes"]
    assert len(effects["nodes"]) == 1 and not effects["boxes"] and not effects["cab_segments"]
    assert result.reviewed_tree.invs[1] == updated.reviewed_tree.invs[1]


def test_effects_keep_ocr_independent_and_report_introduced_issues():
    result, request = with_scale()
    operations = [manual_rows()]
    updated = correct_result(result, request, operations)
    effects = repair_effects(result, updated, request, operations)
    changes = effects["nodes"][0]["changes"]
    assert changes["row_string_count"]["after"] == 2
    assert changes["cached_tracker_counts"]["after"] == [{"tracker_type": "one", "tracker_count": 2}]
    assert "ocr_string_count" not in changes
    assert effects["nodes"][0]["row_changes"]
    assert effects["introduced_issue_count"] == len(issue_changes(result, updated)["introduced_records"])


def test_causality_feedback_reports_residual_promotion_without_false_clearance(prepared):
    result = prepared.review.result()
    cluster = create_issue(IssueCode.LYNX_PROVIDER_UNAVAILABLE, page_number=1, entity_id="cluster",
                           component="cluster", error_type="service", detail="offline")
    label = create_issue(IssueCode.LYNX_PROVIDER_UNAVAILABLE, page_number=1, entity_id="label",
                         component="label_box", error_type="missing_input", detail="input missing")
    before = replace(result, issues=(cluster, label))
    after = replace(result, issues=(label,))
    changes = issue_changes(before, after)
    assert [i["entity_id"] for i in changes["cleared_records"]] == ["cluster"]
    assert changes["introduced_records"] == []
    assert changes["introduced_root_cause_count"] == 0
    assert changes["escalated_root_cause_count"] == 1
    transition, = changes["causality_changes"]
    assert transition["before"]["level"] == "derived_impact"
    assert transition["before"]["cause_key"] == list(cluster.key)
    assert transition["after"]["level"] == "root_cause"
    assert transition["after"]["cause_key"] is None
    assert changes["persistent_records"] == [transition["after"]]
    assert changes["issue_counts_by_level_before"] == {"root_cause": 1, "derived_impact": 1, "review_finding": 0}
    assert changes["issue_counts_by_level_after"] == {"root_cause": 1, "derived_impact": 0, "review_finding": 0}
    effects = repair_effects(before, after, prepared.workflow.element_recognition_request_metadata, [])
    assert effects["causality_changes"] == [transition]
    assert effects["escalated_root_cause_count"] == 1
    compact = _compact_review({"repair_effects": effects})["repair_effects"]
    assert compact["causality_changes"] == effects["causality_changes"]
    assert compact["issue_counts_by_level_after"] == changes["issue_counts_by_level_after"]
    checks = scoped_checks(prepared.review, before, after, [merge(1)])
    assert not checks["accepted"] and checks["escalated_root_causes"] == [label.code]


def test_cause_relink_and_review_promotion_are_visible_without_new_issues(prepared):
    result = prepared.review.result()
    table = create_issue(IssueCode.NODE_STRING_TABLE_FAILED, page_number=1, entity_id="table", detail="offline")
    name = create_issue(IssueCode.NODE_NAME_UNMATCHED, page_number=1, entity_id="n1", name="Node 1")
    balance = create_issue(IssueCode.TRACKER_STRING_BALANCE_FAILED, page_number=1,
                         entity_id="n1", name="Node 1", ocr_count=0)
    before = replace(result, issues=(table, name, balance))
    after = replace(result, issues=(name, balance))
    changes = issue_changes(before, after)
    transitions = {i["after"]["code"]: i for i in changes["causality_changes"]}
    assert transitions[name.code]["after"]["level"] == "review_finding"
    assert transitions[name.code]["after"]["cause_key"] is None
    assert transitions[balance.code]["before"]["cause_key"] == list(table.key)
    assert transitions[balance.code]["after"]["cause_key"] == list(name.key)
    assert transitions[balance.code]["before"]["level"] == transitions[balance.code]["after"]["level"]
    assert changes["escalated_root_cause_count"] == 0 and not changes["introduced_records"]
    assert issue_changes(after, after)["causality_changes"] == []


def test_cab_reordering_is_visible_even_when_segment_set_is_unchanged():
    result, request = with_scale()
    result = force_route_check(result, (CabSegment((0, 50), (100, 50)), CabSegment((100, 50), (200, 50))))
    updated = replace(result, pages=(replace(result.pages[0], cab_segments=tuple(reversed(result.pages[0].cab_segments))),
                                     *result.pages[1:]))
    effects = repair_effects(result, updated, request, [op("replace_cab_segments", segments=[])])
    assert effects["cab_segments"][0]["order_changed"]
    assert not effects["cab_segments"][0]["added"] and not effects["cab_segments"][0]["removed"]


def test_lynx_shared_pitch_geometry_and_sibling_repairs_are_atomic():
    result, _ = with_scale()
    inv = result.reviewed_tree.invs[0]
    sibling = replace(inv.nodes[0], recognition_id="n2")
    result = replace(result, reviewed_tree=replace(result.reviewed_tree,
        invs=(replace(inv, nodes=(*inv.nodes, sibling)), *result.reviewed_tree.invs[1:])))
    operations = [op("update_detection", entity_id="t0", bbox=[.1, .1, .2, .2]),
                  op("update_node_properties", entity_id="n2", box_position=1.)]
    with pytest.raises(ValueError, match="cannot be split atomically"):
        batch_operations(result, operations, batch_size=1)
    assert batch_operations(result, operations, batch_size=2) == [operations]
    ibex = replace(result, reviewed_tree=replace(result.reviewed_tree, project_type="IBEX"))
    assert batch_operations(ibex, operations, batch_size=1) == [[operations[0]], [operations[1]]]


def test_300_limit_is_shared_and_dependent_groups_are_never_truncated():
    result, _ = with_scale()
    operations = [op("update_detection", entity_id="t0", bbox=[.1, .1, .2, .2])] * 300
    assert len(batch_operations(result, operations)[0]) == 300
    with pytest.raises(ValueError, match="cannot be split atomically"):
        batch_operations(result, [*operations, operations[0]])
    with pytest.raises(ValueError, match="nonempty dependency scope"):
        pack_scopes(operations, [])


def test_preview_compact_response_and_receipt_include_effects_without_applying_preview(prepared):
    p = prepared
    before = digest(p.review.result())
    operations = [merge(1)]
    preview = p.review.preview(p.review.project_id, p.review.revision, operations, ["e1"])
    assert digest(p.review.result()) == before
    compact = _compact_review(preview)
    assert compact["repair_effects"]["resolved_issue_count"] == preview["repair_effects"]["resolved_issue_count"]
    assert compact["full_details_available"] and Path(compact["details_path"]).exists()
    assert "changed_node_details" not in compact and compact["repair_effects"]["nodes"]
    receipt = p.review.apply(p.review.project_id, p.review.revision, preview["preview_id"], "effects-receipt")
    assert receipt["preview_matches_published"]
    assert receipt["repair_effects"] == preview["repair_effects"]


def test_background_plan_exposes_latest_effects_without_changing_acceptance(prepared):
    p = prepared
    plan = p.plans.create(p.review.project_id, p.review.revision, [merge(1), merge(2)], ["e1", "e2"], 1)
    summary = p.plans.run(p.workspace, plan["plan_id"], Job())
    assert summary["status"] == "completed"
    assert summary["latest_effects"]["nodes"]
    assert all(r["preview_matches_published"] for r in p.plans.load(plan["plan_id"])["receipts"])


def test_missing_geometry_does_not_report_a_healthy_cached_path():
    result, _ = with_scale()
    inv = result.reviewed_tree.invs[0]
    c = inv.clusters[0]
    b = replace(c.boxes[0], source=replace(c.boxes[0].source, bbox=None))
    result = replace(result, reviewed_tree=replace(result.reviewed_tree,
        invs=(replace(inv, clusters=(replace(c, boxes=(b,)),)), *result.reviewed_tree.invs[1:])))
    assert node(result).cab_path
    assert repair_diagnostics(result, node_ids={"n1"})[0]["reason"] == "geometry_missing"


def test_legacy_plan_with_narrow_lynx_scope_stops_before_publication(prepared, monkeypatch):
    p = prepared
    before = p.review.result()
    lynx = replace(before, reviewed_tree=replace(before.reviewed_tree, project_type="LYNX"))
    monkeypatch.setattr(p.review, "result", lambda: lynx)
    plan = {"project_id": p.review.project_id, "batches": [[merge(1)]],
            "next_batch": 0, "batch_scopes": [["node:1:n1"]]}
    original = digest(p.workflow.snapshot.element_recognition_result)
    with pytest.raises(ValueError, match="dependency scope changed"):
        p.plans.apply_batch(plan)
    assert digest(p.workflow.snapshot.element_recognition_result) == original


def test_recovered_publication_keeps_effects_and_does_not_reapply(prepared, monkeypatch):
    p = prepared
    plan = p.plans.create(p.review.project_id, p.review.revision, [merge(1), merge(2)], ["e1", "e2"], 1)
    save = p.review._save_history

    def interrupted():
        raise RuntimeError("Simulated interruption after publication")

    monkeypatch.setattr(p.review, "_save_history", interrupted)
    with pytest.raises(RuntimeError, match="Simulated interruption"):
        p.plans.run(p.workspace, plan["plan_id"], Job())
    pending = p.plans.load(plan["plan_id"])["pending"]
    assert pending["repair_effects"]["nodes"]
    monkeypatch.setattr(p.review, "_save_history", save)
    summary = p.plans.run(p.workspace, plan["plan_id"], Job())
    saved = p.plans.load(plan["plan_id"])
    assert summary["completed_operations"] == 2
    assert saved["receipts"][0]["recovered"]
    assert saved["receipts"][0]["repair_effects"] == pending["repair_effects"]


def test_unplaced_rows_are_not_reported_as_cached_classification_counts():
    result, request = with_scale()
    operations = [op("delete_cab_segment", segment_index=0)]
    updated = correct_result(result, request, operations)
    effects = repair_effects(result, updated, request, operations)
    changes = effects["nodes"][0]["changes"]
    assert changes["row_string_count"]["after"] == 0
    assert "cached_tracker_counts" not in changes and "structure_string_count" not in changes
    assert effects["diagnostics_after"][0]["reason"] == "no_cab_segments"


def test_healthy_paths_do_not_trigger_an_additional_network_build(monkeypatch):
    from count_and_design.application.workspace.review import repair_diagnostics as module
    result, _ = with_scale()

    def unexpected(*args):
        raise AssertionError("A healthy measured path must not rebuild its network")

    monkeypatch.setattr(module, "remeasurement_geometry", unexpected)
    diagnostic = module.repair_diagnostics(result, node_ids={"n1"})[0]
    assert diagnostic["reason"] == "reachable" and diagnostic["basis"] == "current_measured_path"


def test_proposed_box_collision_is_not_misreported_as_a_missing_box():
    from count_and_design.application.workspace.errors import CorrectionValidationError
    result, request = reviewed_boxes()
    inv = result.reviewed_tree.invs[0]
    sibling = replace(inv.nodes[0], recognition_id="n2", name="Other Node", associated_box_id="")
    result = replace(result, reviewed_tree=replace(result.reviewed_tree,
        invs=(replace(inv, nodes=(*inv.nodes, sibling)), *result.reviewed_tree.invs[1:])))
    c = inv.clusters[0]
    operations = [op("add_lynx_box", cluster_id=c.recognition_id,
        box={"entity_id": "new-box", "name": "New Box", "bbox": [196/300, 46/200, 204/300, 54/200]},
        node_entity_id="n1"), op("set_node_box", entity_id="n2", associated_box_id="new-box")]
    before = digest(result)
    with pytest.raises(CorrectionValidationError) as error:
        correct_result(result, request, operations)
    assert error.value.details["reason"] == "box_already_assigned"
    assert digest(result) == before
