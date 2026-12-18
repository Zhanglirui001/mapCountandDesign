"""Repair planning groups actual ownership without rendering or weakening guards."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from count_and_design.application.ai_statistics.element_recognition.contracts import (
    RecognitionIssue, RecognitionIssueLevel, RecognitionIssueStage,
)
from count_and_design.application.ai_statistics.element_recognition.issues import IssueCode, create_issue
from count_and_design.application.workspace.review.corrections import correct_result
from count_and_design.application.workspace.review.repair_worklist import repair_worklist, compact_worklist
from count_and_design.application.workspace.review.repair_scope import evidence_claim
from test_repair_plans import prepared, merge

pytestmark = pytest.mark.unit


def install_issues(p):
    result = p.review.result()
    issues = (
        create_issue(IssueCode.CAB_PATH_UNREACHABLE, name="Node 1", page_number=1, entity_id="n1"),
        create_issue(IssueCode.CAB_ROW_UNREACHABLE, name="Node 1", row="Row 1",
                     page_number=1, entity_id="n1:row:1"),
        create_issue(IssueCode.TRACKER_STRING_BALANCE_FAILED, name="Node 1", ocr_count=4,
                     page_number=1, entity_id="a1"),
        create_issue(IssueCode.PAGE_SCALE_MISSING, page=1, page_number=1),
        create_issue(IssueCode.CAB_PATH_UNREACHABLE, name="Node 2", page_number=2, entity_id="n2"),
    )
    p.recognition.replace_element_result(replace(result, issues=issues))
    p.review.sync()


def test_worklist_co_plans_node_row_and_child_issues_without_fetching_images(prepared, monkeypatch):
    p = prepared
    install_issues(p)
    render = Mock(side_effect=AssertionError("A worklist must not render evidence"))
    monkeypatch.setattr("count_and_design.application.workspace.review.service.render_high_resolution_page", render)
    before = p.review.result()
    work = p.review.context(stage=2)["repair_worklist"]
    group = next(g for g in work["groups"] if g["node_id"] == "n1")
    assert group["issue_count"] == 3
    assert group["entity_ids"] == ["a1", "n1", "n1:row:1"]
    assert work["issue_count"] == 5 and len(work["groups"]) == 3
    assert work["pages"][0]["issue_count"] == 4
    assert work["pages"][0]["related_page_numbers"] == [1]
    assert p.review.result() is before
    render.assert_not_called()


def test_worklist_advertises_scoped_evidence_after_unrelated_publish(prepared):
    p = prepared
    install_issues(p)
    # The overlay was invalidated, but both original-image claims are retained.
    assert p.review.store.evidence_entry("e2") is None
    for number in (1, 2):
        p.review.store.bind_evidence(f"e{number}", evidence_claim(p.review, p.review.result(), number))
    renamed = correct_result(p.review.result(), p.workflow.element_recognition_request_metadata, [{
        "op": "rename_node", "page_number": 1, "entity_id": "n1", "name": "INV1-CBX99",
        "reason": "Verified Node label"}])
    p.recognition.replace_element_result(renamed)
    work = p.review.context(stage=2)["repair_worklist"]
    groups = {g["node_id"]: g for g in work["groups"] if g["node_id"]}
    assert groups["n1"]["reusable_evidence_ids"] == []
    assert groups["n2"]["reusable_evidence_ids"] == ["e2"]
    p.review.check_preview_evidence(p.review.project_id, p.review.revision, [merge(2)], ["e2"])
    with pytest.raises(ValueError):
        p.review.check_preview_evidence(p.review.project_id, p.review.revision, [merge(1)], ["e1"])


def test_changed_source_does_not_advertise_reusable_evidence(prepared):
    p = prepared
    install_issues(p)
    p.source.write_bytes(b"different PDF content")
    context = p.review.context(stage=2)
    assert context["source_pdf_changed"]
    assert all(not g["reusable_evidence_ids"] for g in context["repair_worklist"]["groups"])


def test_continuation_dependencies_share_the_page_plan(prepared):
    p = prepared
    install_issues(p)
    result = p.review.result()
    result = replace(result, raw={**result.raw, "matchline_layouts": {
        "n1": {"type": "continuation", "page_number": 1, "parts": [{"page_number": 2, "tracker_ids": []}]}}})
    work = repair_worklist(result, claims={}, binding=None)
    assert [page["related_page_numbers"] for page in work["pages"]] == [[1, 2], [1, 2]]


def test_evidence_claim_snapshot_cannot_modify_guards(prepared):
    p = prepared
    snapshot = p.review.store.evidence_claims()
    snapshot["e1"]["scopes"].clear()
    assert p.review.store.evidence_claim("e1")["scopes"]


def test_worklist_preserves_unlocalized_warnings(prepared):
    result = replace(prepared.review.result(), issues=(RecognitionIssue(code="source_warning", message="Needs source review",
        stage=RecognitionIssueStage.MANUAL, level=RecognitionIssueLevel.REVIEW_FINDING),))
    work = repair_worklist(result, claims={}, binding=None)
    assert work["issue_count"] == 1 and work["groups"][0]["page_number"] is None
    assert work["pages"] == []


def test_independent_pages_are_separate_rounds_and_cover_each_issue_once(prepared):
    install_issues(prepared)
    work = prepared.review.context(stage=2)["repair_worklist"]
    assert [r["page_numbers"] for r in work["rounds"]] == [[1], [2]]
    assert [r["issue_count"] for r in work["rounds"]] == [4, 1]
    planned = [key for r in work["rounds"] for key in r["group_ids"]]
    assert len(planned) == len(set(planned)) == len(work["groups"])
    assert set(planned) == {g["scope_key"] for g in work["groups"]}


def test_rounds_include_clean_transitive_continuation_pages(prepared):
    result = replace(prepared.review.result(), issues=(
        create_issue(IssueCode.CAB_PATH_UNREACHABLE, name="Node 1", page_number=1, entity_id="n1"),
        create_issue(IssueCode.CAB_PATH_UNREACHABLE, name="Node 2", page_number=2, entity_id="n2"),
    ), raw={"matchline_layouts": {
        "n1": {"type": "continuation", "page_number": 1, "parts": [{"page_number": 3, "tracker_ids": []}]},
        "n2": {"type": "continuation", "page_number": 2, "parts": [{"page_number": 3, "tracker_ids": []}]},
    }})
    work = repair_worklist(result, claims={}, binding=None)
    assert len(work["rounds"]) == 1
    assert work["rounds"][0]["page_numbers"] == [1, 2, 3]
    assert work["rounds"][0]["issue_count"] == 2
    assert set(work["rounds"][0]["group_ids"]) == {g["scope_key"] for g in work["groups"]}


def test_rounds_retain_unlocalized_findings_and_empty_result(prepared):
    result = replace(prepared.review.result(), issues=(RecognitionIssue(code="source_warning", message="Locate source",
        stage=RecognitionIssueStage.MANUAL, level=RecognitionIssueLevel.REVIEW_FINDING),))
    work = repair_worklist(result, claims={}, binding=None)
    assert work["rounds"] == [{"page_numbers": [], "group_ids": ["page:None"], "issue_count": 1}]
    assert repair_worklist(None, claims={}, binding=None)["rounds"] == []


def test_submission_policy_combines_ready_groups_without_claiming_evidence_review(prepared):
    install_issues(prepared)
    work = prepared.review.context(stage=2)["repair_worklist"]
    policy = work["submission_policy"]
    assert policy["default"] == "combine_ready_groups"
    assert "no_pending_generated_ids_or_result_dependent_decisions" in policy["readiness_checks"]
    assert policy["rounds_are"] == "dependency boundaries, not mandatory client submissions"
    assert "issue count alone" in work["strategy"]


def test_causal_worklist_connects_page_root_to_owned_node_scopes(prepared):
    result = prepared.review.result()
    root = create_issue(IssueCode.NODE_STRING_TABLE_FAILED, page_number=1, entity_id="table", detail="offline")
    name = create_issue(IssueCode.NODE_NAME_UNMATCHED, page_number=1, entity_id="n1", name="Node 1")
    balance = create_issue(IssueCode.TRACKER_STRING_BALANCE_FAILED, page_number=1,
                         entity_id="n1", name="Node 1", ocr_count=0)
    row = create_issue(IssueCode.CAB_ROW_UNREACHABLE, page_number=1, entity_id="n1:row:1",
                       name="Node 1", row="Row 1", node_entity_id="n1")
    # The cause comes last in the observations; planning must still put it first.
    result = replace(result, issues=(row, name, balance, root))
    original = result
    work = repair_worklist(result, claims={}, binding=None)
    causal = next(g for g in work["causal_groups"] if g["root"]["code"] == root.code)
    assert causal["root"]["scope_key"] == "page:1"
    assert causal["scope_keys"] == ["node:1:n1", "page:1"]
    assert causal["page_numbers"] == [1] and causal["node_ids"] == ["n1"]
    assert causal["derived_count"] == 3
    assert {i["entity_id"] for i in causal["derived"]} == {"n1", "n1:row:1"}
    row_ref = next(i for i in causal["derived"] if i["code"] == row.code)
    assert row_ref["cause_key"] == list(balance.key)
    scopes = {g["scope_key"]: g for g in work["groups"]}
    assert work["groups"][0]["scope_key"] == "page:1"
    assert scopes["node:1:n1"]["depends_on_scope_keys"] == ["page:1"]
    assert scopes["page:1"]["depends_on_scope_keys"] == []
    assert scopes["node:1:n1"]["causal_group_keys"] == [list(root.key)]
    assert work["issue_counts_by_level"] == {"root_cause": 1, "derived_impact": 3, "review_finding": 0}
    assert sum(g["issue_count"] for g in work["groups"]) == work["issue_count"] == 4
    assert work["rounds"][0]["group_ids"] == ["page:1", "node:1:n1"]
    work["causal_groups"][0]["root"]["params"]["detail"] = "changed response"
    assert result is original and root.params["detail"] == "offline"

    residual = repair_worklist(replace(result, issues=(row, name, balance)), claims={}, binding=None)
    assert residual["issue_counts_by_level"] == {"root_cause": 0, "derived_impact": 2, "review_finding": 1}
    assert residual["causal_groups"][0]["root"]["code"] == name.code
    assert residual["groups"][0]["depends_on_scope_keys"] == []


def test_root_priority_retains_independent_and_unlocalized_work(prepared):
    result = replace(prepared.review.result(), issues=(
        create_issue(IssueCode.PAGE_SCALE_MISSING, page=1, page_number=1),
        create_issue(IssueCode.NODE_STRING_TABLE_FAILED, page_number=2, detail="offline"),
        RecognitionIssue(code="source_warning", message="Locate source", stage=RecognitionIssueStage.MANUAL,
                         level=RecognitionIssueLevel.REVIEW_FINDING),
    ))
    work = repair_worklist(result, claims={}, binding=None)
    assert [g["scope_key"] for g in work["groups"]] == ["page:2", "page:1", "page:None"]
    assert work["issue_counts_by_level"] == {"root_cause": 1, "derived_impact": 0, "review_finding": 2}
    assert len(work["causal_groups"]) == 3
    assert all(not g["depends_on_scope_keys"] for g in work["groups"])
    assert sum(r["issue_count"] for r in work["rounds"]) == 3


def test_compact_inventory_preserves_every_scope_without_repeating_singleton_causes(prepared):
    result = replace(prepared.review.result(), issues=(
        create_issue(IssueCode.NODE_STRING_TABLE_FAILED, page_number=1, entity_id="table", detail="offline"),
        create_issue(IssueCode.NODE_NAME_UNMATCHED, page_number=1, entity_id="n1", name="Node 1"),
        create_issue(IssueCode.PAGE_SCALE_MISSING, page=2, page_number=2),
    ))
    full = repair_worklist(result, claims={}, binding=None)
    compact = compact_worklist(full)
    assert compact["issue_count"] == full["issue_count"] == 3
    assert compact["issue_counts_by_level"] == full["issue_counts_by_level"]
    assert compact["total_causal_group_count"] == 2 and len(compact["causal_groups"]) == 1
    assert compact["causal_groups"][0]["derived_count"] == 1
    assert "derived" not in compact["causal_groups"][0]
    assert {g["scope_key"] for g in compact["groups"]} == {g["scope_key"] for g in full["groups"]}
    node = next(g for g in compact["groups"] if g["node_id"] == "n1")
    assert node["depends_on_scope_keys"] == ["page:1"]
    assert "derived" in full["causal_groups"][0] and "params" in full["causal_groups"][0]["root"]
    assert compact["rounds"] == full["rounds"]


def test_matchline_groups_page_findings_and_keeps_flat_evidence_available(prepared):
    p = prepared
    result = p.review.result()
    p.recognition.replace_element_result(replace(result, issues=(
        create_issue(IssueCode.MATCHLINE_DETECTED, page=1, page_number=1),
        create_issue(IssueCode.TRACKER_STRING_BALANCE_FAILED,
                     name="Node 1", ocr_count=2, page_number=1, entity_id="n1"),
        create_issue(IssueCode.UNASSIGNED_TRACKER, page_number=1, entity_id="fragment"),
        create_issue(IssueCode.BOX_DETECTION_FAILED, page_number=1, entity_id="box-model", detail="offline"),
        create_issue(IssueCode.CAB_PATH_UNREACHABLE, name="Node 2", page_number=2, entity_id="n2"),
    )))

    work = p.review.context(stage=2)["repair_worklist"]
    grouped_page, other_page = work["groups"]
    assert grouped_page["scope_key"] == "page:1"
    assert grouped_page["matchline_review"]["requires_user_confirmation"]
    assert grouped_page["matchline_review"]["derived_count"] == 2
    assert "tokens" in grouped_page["matchline_review"]["message"]
    assert grouped_page["entity_ids"] == ["box-model"]
    assert other_page["scope_key"] == "node:2:n2"

    grouped = p.review.issues(page_number=1)["items"]
    by_code = {item["root"]["code"]: item for item in grouped}
    assert set(by_code) == {"matchline_detected", "box_detection_failed"}
    assert by_code["matchline_detected"]["derived_count"] == 2
    assert by_code["matchline_detected"]["derived"] == []
    flat = p.review.issues(page_number=1, view="flat", level="derived_impact")["items"]
    assert {item["entity_id"] for item in flat} == {"fragment", "n1"}
    assert all(item["cause_key"] == ["matchline_detected", 1, ""] for item in flat)


def test_matchline_groups_cab_chains_and_duplicate_names_without_a_second_summary(prepared):
    p = prepared
    matchline = create_issue(IssueCode.MATCHLINE_DETECTED, page=1, page_number=1)
    local = create_issue(IssueCode.CAB_ROWS_FROM_LOCAL_GEOMETRY, page_number=1, entity_id="n1", name="A")
    route = create_issue(IssueCode.CAB_PATH_UNREACHABLE, page_number=1, entity_id="n1", name="A")
    other = create_issue(IssueCode.CAB_PATH_UNREACHABLE, page_number=1, entity_id="n3", name="B")
    duplicate = create_issue(IssueCode.DUPLICATE_NODE_NAME, page_number=1, entity_id="n1", name="A")
    p.recognition.replace_element_result(replace(
        p.review.result(), issues=(local, route, other, duplicate, matchline),
    ))
    group, = p.review.context(stage=2)["repair_worklist"]["groups"]
    assert group["scope_key"] == "page:1"
    assert group["matchline_review"]["derived_count"] == 4
    assert p.review.issues(page_number=1, level="review_finding")["total"] == 0
    flat = p.review.issues(page_number=1, view="flat", level="derived_impact")["items"]
    assert len(flat) == 4
    for item in flat:
        assert item["cause_key"] == list(route.key if item["code"] == local.code else matchline.key)
