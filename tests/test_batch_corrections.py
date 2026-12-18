"""Batch planning and write recovery without processes or a GUI."""

import asyncio
from copy import deepcopy
from types import SimpleNamespace

import pytest

from count_and_design.integration.batch_corrections import (
    MCPConnection, apply_report, build_plan, check_preview, preview_plan, read_json, submit_complete_plan,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def snapshot():
    return {"window_id": "w1", "context": {
        "project_id": "p1", "revision": 3, "running": False,
        "supported_operations": ["rename_node", "update_node_properties", "update_detection (bbox/parent_id)",
                                 "delete_detection (Tracker/Box)"],
        "available_evidence": [{"evidence_id": "e1", "page_number": 1}],
    }, "evidence": [{"project_id": "p1", "revision": 3, "evidence_id": "e1",
                      "page": {"page_number": 1, "detections": [
                          {"entity_id": "t1", "kind": "Tracker", "parent_id": "n1"}]},
                      "nodes": [{"entity_id": "n1", "name": "CBX-O1"}]}]}


@pytest.fixture
def rules():
    return [{"source": "nodes", "where": {"name": "CBX-O1"},
             "action": {"op": "rename_node", "name": "CBX-01", "reason": "Original label verified"}}]


def valid_preview():
    return {"preview_id": "v1", "project_id": "p1", "revision": 3,
            "issue_changes": {"introduced_records": []}, "validation": {"passed": True},
            "repair_checks": {"status": "needs_follow_up"}}


def test_exact_matching_and_noop_rules(snapshot, rules):
    plan = build_plan(snapshot, rules, ["e1"])
    assert plan["batches"] == [[{"op": "rename_node", "page_number": 1, "entity_id": "n1",
                                  "name": "CBX-01", "reason": "Original label verified"}]]
    snapshot["evidence"][0]["nodes"][0]["name"] = "CBX-01"
    assert build_plan(snapshot, rules, ["e1"])["operation_count"] == 0


def test_batch_limit_uses_shared_300_contract(snapshot, rules):
    snapshot["evidence"][0]["nodes"] = [
        {"entity_id": f"n{i}", "name": "CBX-O1"} for i in range(300)]
    assert len(build_plan(snapshot, rules, ["e1"])["batches"][0]) == 300
    with pytest.raises(ValueError, match="1..300"):
        build_plan(snapshot, rules, ["e1"], batch_size=301)


def test_merge_plan_reserves_both_fragment_ids(snapshot):
    snapshot["context"]["supported_operations"].append("merge_trackers")
    rule = {"source": "detections", "where": {"entity_id": "t1"}, "action": {
        "op": "merge_trackers", "other_entity_id": "t2", "fragments_confirmed": True,
        "reason": "Original confirms one physical table"}}
    snapshot["evidence"][0]["page"]["detections"].append(
        {"entity_id": "t2", "kind": "Tracker", "parent_id": "n1"})
    assert build_plan(snapshot, [rule], ["e1"])["operation_count"] == 1
    conflicting = {"source": "detections", "where": {"entity_id": "t2"},
                   "action": {"op": "delete_detection", "reason": "Duplicate"}}
    with pytest.raises(ValueError, match="Overlapping"):
        build_plan(snapshot, [rule, conflicting], ["e1"])


@pytest.mark.parametrize("reviewed", [[], ["unknown"]])
def test_explicit_evidence_required(snapshot, rules, reviewed):
    with pytest.raises(ValueError, match="inspected evidence"):
        build_plan(snapshot, rules, reviewed)


def test_stale_snapshot_and_conflicts(snapshot, rules):
    with pytest.raises(ValueError, match="Overlapping"):
        build_plan(snapshot, rules * 2, ["e1"])
    snapshot["evidence"][0]["revision"] = 2
    with pytest.raises(ValueError, match="Stale revision"):
        build_plan(snapshot, rules, ["e1"])


def test_node_groups_can_share_or_split_pages(snapshot, rules):
    for number in range(2, 4):
        e = deepcopy(snapshot["evidence"][0])
        e["evidence_id"] = f"e{number}"
        e["page"]["page_number"] = number
        e["nodes"][0]["entity_id"] = f"n{number}"
        snapshot["evidence"].append(e)
    plan = build_plan(snapshot, rules, ["e1", "e2", "e3"], batch_size=2)
    assert [len(b) for b in plan["batches"]] == [2, 1]
    snapshot["evidence"][0]["nodes"].append({"entity_id": "extra", "name": "CBX-O1"})
    assert [len(b) for b in build_plan(snapshot, rules, ["e1", "e2", "e3"], batch_size=1)["batches"]] == [1, 1, 1, 1]


def test_box_position_alias_is_idempotent(snapshot):
    snapshot["evidence"][0]["nodes"][0]["special_row"] = 2.5
    rule = {"source": "nodes", "where": {"entity_id": "n1"},
            "action": {"op": "update_node_properties", "box_position": 2.5, "reason": "Verified row"}}
    assert build_plan(snapshot, [rule], ["e1"])["operation_count"] == 0
    del rule["action"]["box_position"]
    with pytest.raises(ValueError, match="at least one"):
        build_plan(snapshot, [rule], ["e1"])


def test_protected_detections_and_identity_override(snapshot):
    rule = {"source": "detections", "where": {"entity_id": "t1"},
            "action": {"op": "delete_detection", "reason": "Verified duplicate"}}
    assert build_plan(snapshot, [rule], ["e1"])["operation_count"] == 1
    snapshot["evidence"][0]["page"]["detections"][0]["kind"] = "Node"
    with pytest.raises(ValueError, match="Trackers or Boxes"):
        build_plan(snapshot, [rule], ["e1"])
    rule["action"]["entity_id"] = "other"
    with pytest.raises(ValueError, match="override"):
        build_plan(snapshot, [rule], ["e1"])


@pytest.mark.parametrize("change", [
    {"issue_changes": {"introduced_records": [{"code": "new"}]}},
    {"validation": {"passed": False}}, {"preview_id": None}, {"repair_checks": None},
])
def test_preview_gate(change):
    preview = {**valid_preview(), **change}
    if change == {"repair_checks": None}:
        preview.pop("repair_checks")
    with pytest.raises(ValueError):
        check_preview(preview)


def test_stale_evidence_stops_before_preview(snapshot, rules, tmp_path):
    plan = build_plan(snapshot, rules, ["e1"])
    calls = []

    async def call(tool, **args):
        calls.append(tool)
        return {**snapshot["context"], "available_evidence": []}

    with pytest.raises(ValueError, match="stale inspected evidence"):
        asyncio.run(preview_plan(call, plan, 0, tmp_path / "report.json"))
    assert calls == ["get_project_context"]


def test_preview_never_applies_and_preserves_blocked_report(snapshot, rules, tmp_path):
    calls = []
    report_path = tmp_path / "report.json"

    async def call(tool, **args):
        calls.append(tool)
        if tool == "get_project_context":
            return snapshot["context"]
        return {**valid_preview(), "validation": {"passed": False}}

    with pytest.raises(ValueError, match="validation"):
        asyncio.run(preview_plan(call, build_plan(snapshot, rules, ["e1"]), 0, report_path))
    assert read_json(report_path)["status"] == "preview_blocked"
    assert calls == ["get_project_context", "preview_corrections"]
    with pytest.raises(ValueError, match="already exists"):
        asyncio.run(preview_plan(call, build_plan(snapshot, rules, ["e1"]), 0, report_path))


def test_lost_apply_response_reuses_exact_request_after_revision_change(snapshot, tmp_path):
    report_path = tmp_path / "report.json"
    report = {"status": "preview_ready", "project_id": "p1", "base_revision": 3,
              "preview": valid_preview()}
    submissions = []

    async def call(tool, **args):
        if tool == "get_project_context":
            return {**snapshot["context"], "revision": 4 if submissions else 3}
        assert read_json(report_path)["status"] == "submission_pending"
        submissions.append(args)
        if len(submissions) == 1:
            raise TimeoutError("response lost after publication")
        return {"project_id": "p1", "revision": 4, "request_id": args["request_id"],
                "preview_matches_published": True, "repair_checks": {
                    "status": "needs_follow_up", "validation_passed": True},
                "issue_changes": {"introduced_records": []}}

    with pytest.raises(TimeoutError):
        asyncio.run(apply_report(call, report, report_path))
    pending = read_json(report_path)
    assert pending["status"] == "submission_unknown"
    result = asyncio.run(apply_report(call, pending, report_path))
    assert submissions[0] == submissions[1]
    assert result["status"] == "published"
    assert result["repair_status"] == "needs_follow_up"
    assert result["next_revision"] == 4
    with pytest.raises(ValueError, match="not eligible"):
        asyncio.run(apply_report(call, result, report_path))


def test_bad_receipt_is_saved_without_retry(snapshot, tmp_path):
    path = tmp_path / "report.json"
    report = {"status": "preview_ready", "project_id": "p1", "base_revision": 3, "preview": valid_preview()}

    async def call(tool, **args):
        return snapshot["context"] if tool == "get_project_context" else {"preview_matches_published": False}

    with pytest.raises(ValueError, match="Publication receipt"):
        asyncio.run(apply_report(call, report, path))
    assert read_json(path)["status"] == "published_needs_investigation"


def test_whole_plan_submission_journals_and_reuses_request_id(snapshot, rules, tmp_path):
    plan = build_plan(snapshot, rules, ["e1"])
    path = tmp_path / "submitted.json"
    calls = []

    async def call(tool, **args):
        assert tool == "start_repair_plan"
        assert read_json(path)["request_id"] == args["request_id"]
        calls.append(args)
        if len(calls) == 1:
            raise TimeoutError("Lost start response")
        return {"plan_id": "saved-plan", "job_id": "one-job"}

    with pytest.raises(TimeoutError):
        asyncio.run(submit_complete_plan(call, plan, path))
    assert read_json(path)["status"] == "submission_unknown"
    result = asyncio.run(submit_complete_plan(call, plan, path))
    assert calls[0] == calls[1]
    assert asyncio.run(submit_complete_plan(call, plan, path)) == result
    assert len(calls) == 2


@pytest.mark.parametrize("structured", [None, {"revision": 7}])
def test_mcp_result_decoding_and_errors(structured):
    result = SimpleNamespace(isError=False, structuredContent=structured,
                             content=[SimpleNamespace(type="text", text='{"revision": 7}')])

    async def call_tool(name, args):
        assert name == "get_project_context"
        return result

    client = MCPConnection(SimpleNamespace(call_tool=call_tool))
    assert asyncio.run(client("get_project_context")) == {"revision": 7}
    result.isError = True
    with pytest.raises(RuntimeError, match="revision"):
        asyncio.run(client("get_project_context"))
