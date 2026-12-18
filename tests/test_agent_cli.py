"""Fast contract and coordinate tests for the Agent CLI."""

import json
from types import SimpleNamespace

from PIL import Image
import pytest
import requests

from count_and_design.application.ai.types import BoundingBox, DetectionResult
from count_and_design.application.ai.yolo.client import YoloClient
from count_and_design.application.workspace.agent_operations import _run_probe
from count_and_design.integration.bridge.protocol import CLI_CAPABILITY, cli_response
from count_and_design.workspace.cli import _send, main
from count_and_design.workspace.cli_schema import operation_schema, registry, operation_metadata

pytestmark = pytest.mark.unit


def test_cli_discovers_schemas_and_writes_one_json_line(capsys):
    assert main(["ops", "--group", "recognition"]) == 0
    raw = capsys.readouterr()
    assert len(raw.out.splitlines()) == 1
    assert not raw.err
    result = json.loads(raw.out)
    assert result["api_version"] == 1
    assert "probe_yolo" in {item["op"] for item in result["result"]["operations"]}
    assert next(item for item in result["result"]["operations"] if item["op"] == "probe_yolo")["starts_job"] == "always"
    for name in registry():
        assert operation_schema(name)["additionalProperties"] is False
    assert main(["schema", "preview_corrections"]) == 0
    operation = json.loads(capsys.readouterr().out)["result"]
    schema = operation["arguments_schema"]
    assert "expected_review_revision" in schema["required"]
    assert schema["properties"]["expected_revision"]["deprecated"] is True
    assert "get_status.result.review_revision" in schema["properties"]["expected_review_revision"]["description"]
    assert "Exact workspace revision" in schema["properties"]["expected_workspace_revision"]["description"]
    assert schema["properties"]["operations"]["maxItems"] == 300
    assert "ReplaceTableRows" in schema["$defs"]
    assert operation["argument_aliases"] == {"base_revision": "expected_review_revision"}
    assert operation["starts_job"] == "conditional"
    assert operation["preconditions"][0]["kind"] == "current_evidence_for_all_affected_pages"
    repair = operation_schema("start_repair_plan")
    assert operation_metadata("start_repair_plan")["starts_job"] == "always"
    assert repair["properties"]["batch_size"]["maximum"] == 300
    assert "maxItems" not in repair["properties"]["operations"]


@pytest.mark.parametrize("operation", ["list_review_issues", "get_validation_diff"])
def test_pagination_bounds_are_advertised_and_rejected_by_cli(operation, capsys):
    fields = operation_schema(operation)["properties"]
    assert fields["offset"]["minimum"] == 0
    assert fields["limit"]["minimum"] == 1 and fields["limit"]["maximum"] == 100
    assert main(["call", operation, "--json", '{"offset":0,"limit":200}']) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == "invalid_arguments"
    assert [(issue["field"], issue["path"]) for issue in error["details"]["issues"]] == [("limit", ["limit"])]
    assert error["details"]["recovery"]["operation"] == operation


def test_cli_rejects_invalid_json_before_discovery(capsys):
    assert main(["call", "get_artifact", "--json", "[]"]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["error"]["code"] == "invalid_arguments"
    assert main(["call", "probe_yolo", "--json", '{"model_type":"arbitrary"}']) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["error"]["details"]["issues"][0]["path"] == ["model_type"]

    args = {"project_id": "project", "expected_review_revision": 3, "evidence_ids": ["e1"], "operations": [{
        "op": "set_node_box", "page_number": 33, "entity_id": "p33:node:10",
        "associated_box_id": 123, "reason": "Checked the drawing",
    }]}
    assert main(["call", "preview_corrections", "--json", json.dumps(args)]) == 2
    issues = json.loads(capsys.readouterr().out)["error"]["details"]["issues"]
    issue = next(item for item in issues if item["field"] == "associated_box_id")
    assert (issue["operation_index"], issue["page_number"], issue["entity_id"]) == (0, 33, "p33:node:10")


def test_transport_timeout_preserves_request_and_target(tmp_path):
    def post(path, envelope, *, timeout):
        assert path == tmp_path / "bridge.json"
        assert envelope["request_id"] == "retry-me"
        assert envelope["workspace_id"] == "workspace"
        raise requests.Timeout

    entry = {"window_id": "window", "workspace_id": "workspace", "capabilities": [CLI_CAPABILITY]}
    response, code = _send(SimpleNamespace(post=post), (tmp_path / "bridge.json", entry),
                           "clear_pdf", request_id="retry-me")
    assert code == 4
    assert response["request_id"] == "retry-me"
    assert response["error"]["details"] == {
        "outcome_unknown": True, "next_action": "get_status",
        "recovery": {"kind": "check_write_outcome", "op": "get_status", "retry_with_same_request_id": True},
    }


def test_attach_returns_invocation_scope_and_next_command_with_two_windows(tmp_path, monkeypatch, capsys):
    from count_and_design.workspace import cli

    entries = [(tmp_path / f"{name}.json",
                {"window_id": name, "workspace_id": f"workspace-{name}", "capabilities": [CLI_CAPABILITY]})
               for name in ("one", "two")]

    def post(_path, envelope, *, timeout):
        assert envelope["workspace_id"] == "workspace-two"
        return {"api_version": 1, "ok": True, "result": {"window_id": "two", "workspace_id": "workspace-two"}}

    monkeypatch.setattr(cli, "BridgeClient", lambda **_: SimpleNamespace(post=post))
    monkeypatch.setattr(cli, "_discover", lambda _: iter(entries))
    assert main(["session", "attach", "--window", "two"]) == 0
    result = json.loads(capsys.readouterr().out)["result"]
    assert result["selection_scope"] == "current_invocation"
    assert result["next_command"] == "uv run cand --workspace workspace-two call get_status"
    assert main(["call", "get_status"]) == 4
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == "workspace_ambiguous"
    assert error["details"]["recovery"] == {
        "kind": "select_workspace", "discover_command": "session list", "flags": ["--workspace", "--window"],
    }
    assert main(["call", "clear_pdf"]) == 2
    assert json.loads(capsys.readouterr().out)["error"]["details"]["recovery"]["kind"] == "select_workspace"
    assert main(["--workspace", "workspace-two", "call", "get_status"]) == 0


def test_default_review_summary_and_context_omit_large_details():
    from count_and_design.application.workspace.contracts import Result

    checks = {
        "status": "needs_follow_up", "blockers": ["remaining_unresolved_issues"],
        "issue_counts_by_code": {"cab_path_unreachable": 39},
        "cab_nodes": [{"cab_path": [[j, j + 1] for j in range(500)]} for _ in range(60)],
        "page_scales": [{"feet_per_pixel": 0.5} for _ in range(78)],
        "manual_review_queue": [], "remaining_root_cause_count": 39,
    }
    diagnostics = {"execution_issues": [{"message": "error " * 300} for _ in range(39)],
                   "missing_result_pages": [], "stage_statuses": ["confirmed", "confirmed", "result_ready", "waiting"]}
    payloads = {
        "get_review_summary": {"revision": 7, "result_path": "/reviewed-result.json", "repair_checks": checks},
        "get_project_context": {"revision": 7, "page_scales": checks["page_scales"], "diagnostics": diagnostics},
    }
    for op, payload in payloads.items():
        result = Result.success(payload, revision=99)
        compact = cli_response(result, op, workspace_id="ws", window_id="win", full=False)
        full = cli_response(result, op, workspace_id="ws", window_id="win", full=True)
        assert len(json.dumps(compact, ensure_ascii=False, separators=(",", ":")).encode()) <= 8 * 1024
        assert compact["workspace_revision"] == 99
        assert compact["result"]["review_revision"] == compact["result"]["revision"] == 7
        assert all(full["result"][key] == value for key, value in payload.items())
        if op == "get_review_summary":
            repair = compact["result"]["repair_checks"]
            assert "cab_nodes" not in repair and repair["detail_counts"]["cab_nodes"] == 60
            assert repair["blockers"] == checks["blockers"]
            assert repair["issue_counts_by_code"] == checks["issue_counts_by_code"]
            assert compact["result"]["result_path"] == payload["result_path"]
        else:
            assert "execution_issues" not in compact["result"]["diagnostics"]
            assert compact["result"]["diagnostics"]["execution_issue_count"] == 39
            assert compact["result"]["page_scale_count"] == 78


def test_issue_page_is_compact_and_reports_provisional_results(tmp_path):
    from dataclasses import replace
    from count_and_design.application.ai_statistics import AIStatisticsWorkflow, FakePageClassificationProvider
    from count_and_design.application.ai_statistics.element_recognition.contracts import (
        ElementRecognitionResult,
    )
    from count_and_design.application.ai_statistics.element_recognition.issues import (
        IssueCode, create_issue,
    )
    from count_and_design.application.ai_statistics.models import (
        AIStatisticsStageStatus, PageClassification, PageClassificationResult, ReviewedTree,
    )
    from count_and_design.application.workspace.contracts import CommandContext, Principal
    from support_workspace import make_workspace

    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    issues = tuple(
        create_issue(IssueCode.TRACKER_DETECTION_FAILED, detail="X" * 350,
                     page_number=page, entity_id=f"tracker-{page}")
        for page in range(1, 34)
    )
    stages = workflow.snapshot.stage_statuses
    _, _, workspace, gateway = make_workspace(workflow, tmp_path / "review")
    request = {"api_version": 1, "op": "list_review_issues", "args": {"limit": 1}}
    ctx = CommandContext(principal=Principal(kind="agent", id="CLI"))

    def listing(full=False):
        result = gateway.execute_envelope(request, ctx)
        response = cli_response(result, "list_review_issues", workspace_id=workspace.workspace_id, window_id="one", full=full)
        assert response["ok"]
        return response["result"]

    workflow._snapshot = replace(
        workflow.snapshot, stage_statuses=(AIStatisticsStageStatus.RESULT_READY, *stages[1:]),
        page_classification=PageClassificationResult(pages=(PageClassification(1, "Array Layout"),)),
    )
    pending = listing()
    assert (pending["scope"], pending["stage"], pending["result_state"], pending["stage_status"]) == (
        "agent3_elements", 2, "unavailable", "waiting",
    )
    assert pending["diagnostics"]["pending_layout_page_count"] == 1
    workflow._snapshot = replace(workflow.snapshot, page_classification=None,
                                 element_recognition_result=ElementRecognitionResult(ReviewedTree(), issues=issues),
                                 stage_statuses=(*stages[:2], AIStatisticsStageStatus.RUNNING, stages[3]))
    page = listing()
    assert page["result_state"] == "provisional"
    assert page["total"] == 33 and len(page["items"]) == 1
    assert page["next_offset"] == 1
    assert page["diagnostics"] == {"execution_issue_count": 33, "missing_result_page_count": 0}
    assert len(json.dumps(page)) < 2_000
    assert len(listing(full=True)["diagnostics"]["execution_issues"]) == 33
    workflow._snapshot = replace(workflow.snapshot, stage_statuses=(*stages[:2], AIStatisticsStageStatus.RESULT_READY, stages[3]))
    request["args"]["offset"] = 32
    page = listing()
    assert page["result_state"] == "complete" and page["next_offset"] is None
    assert page["review_revision"] == page["revision"]


def test_workspace_revision_guard_and_legacy_review_guard_are_distinct(tmp_path):
    from count_and_design.application.ai_statistics import AIStatisticsWorkflow, FakePageClassificationProvider
    from support_workspace import make_workspace

    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    _, review, workspace, gateway = make_workspace(workflow, tmp_path / "review")
    review.sync()
    workspace.publish("recognition")
    assert workspace.revision != review.revision

    status = gateway.execute_envelope({"api_version": 1, "op": "get_status", "args": {}})
    receipt = cli_response(status, "get_status", workspace_id=workspace.workspace_id, window_id="one", full=False)
    assert receipt["workspace_revision"] == receipt["result"]["workspace_revision"] == receipt["result"]["revision"]
    assert receipt["result"]["review_revision"] != receipt["workspace_revision"]

    bad = gateway.execute_envelope({"api_version": 1, "op": "clear_pdf",
                                    "expected_workspace_revision": review.revision, "args": {}})
    error = cli_response(bad, "clear_pdf", workspace_id=workspace.workspace_id, window_id="one", full=False)
    assert error["error"]["code"] == "revision_conflict"
    assert error["error"]["details"]["workspace_revision"] == receipt["workspace_revision"]
    assert error["error"]["details"]["recovery"] == {"kind": "refresh_state", "op": "get_status"}
    ok = gateway.execute_envelope({"api_version": 1, "op": "clear_pdf",
                                   "expected_workspace_revision": workspace.revision,
                                   "args": {"expected_revision": review.revision}})
    assert ok.ok


@pytest.mark.parametrize(("op", "code"), [
    ("get_job_status", "invalid_argument"), ("wait_for_job", "not_found"), ("cancel_recognition", "not_found"),
])
def test_unknown_job_reports_id_and_how_to_recover(tmp_path, op, code):
    from count_and_design.application.ai_statistics import AIStatisticsWorkflow, FakePageClassificationProvider
    from support_workspace import make_workspace

    workflow = AIStatisticsWorkflow(FakePageClassificationProvider())
    _, _, workspace, gateway = make_workspace(workflow, tmp_path / "review")
    failed = gateway.execute_envelope({"api_version": 1, "op": op, "args": {"job_id": "unavailable"}})
    response = cli_response(failed, op, workspace_id=workspace.workspace_id, window_id="one", full=False)
    assert response["error"]["code"] == code
    assert response["error"]["details"]["job_id"] == "unavailable"
    assert response["error"]["details"]["recovery"] == {"kind": "locate_job", "op": "get_snapshot"}


def test_yolo_probe_maps_detection_from_crop_to_full_image(tmp_path, monkeypatch):
    path = tmp_path / "drawing.png"
    Image.new("RGB", (200, 100)).save(path)

    def detect(image, *, model_type):
        assert image.size == (100, 50)
        return SimpleNamespace(model_type=model_type, detections=[
            DetectionResult("Tracker", 0.9, BoundingBox(10, 5, 50, 25)),
        ])

    monkeypatch.setattr(YoloClient, "from_defaults", lambda: SimpleNamespace(detect=detect))
    result = _run_probe({"kind": "probe_yolo", "path": path, "page_number": None,
                         "bbox": [0.25, 0.25, 0.75, 0.75], "model_type": "tracker"}, None)
    assert result["candidate"]["detections"][0]["bbox"] == pytest.approx([0.3, 0.3, 0.5, 0.5])


def test_table_probe_passes_explicit_regions_to_extraction(tmp_path, monkeypatch):
    from count_and_design.application.ai_statistics.element_recognition.block_diagram_table import BlockDiagramTableRecognizer

    path = tmp_path / "drawing.png"
    Image.new("RGB", (200, 100)).save(path)

    def extract(_path, _data, location, *, strategy):
        assert strategy == "test"
        assert location.source == "explicit"
        assert [region.bbox for region in location.regions] == [
            BoundingBox(20, 20, 100, 50), BoundingBox(120, 40, 180, 60),
        ]
        return SimpleNamespace(to_dict=lambda: {"rows": [{"node": "INV1-1"}]})

    recognizer = SimpleNamespace(config=SimpleNamespace(strategy="test"), extract_table_from_location=extract)
    monkeypatch.setattr(BlockDiagramTableRecognizer, "from_env", lambda **_: recognizer)
    regions = [(0.1, 0.2, 0.5, 0.5), (0.6, 0.4, 0.9, 0.6)]
    result = _run_probe({"kind": "probe_block_table", "path": path, "page_number": None,
                         "directory": tmp_path, "regions": regions}, None)
    assert result["candidate"]["rows"] == [{"node": "INV1-1"}]
    assert result["candidate"]["regions"] == [list(box) for box in regions]


def test_node_probe_preserves_page_table_candidates(tmp_path, monkeypatch):
    from count_and_design.application.ai_statistics.element_recognition.contracts import NodeStringTableRow
    from count_and_design.application.ai_statistics.element_recognition.node_label.recognizer import NodeNameRecognizer
    from count_and_design.application.workspace import agent_operations

    path = tmp_path / "drawing.png"
    Image.new("RGB", (200, 100)).save(path)
    monkeypatch.setattr(agent_operations, "_render", lambda *_: path.read_bytes())

    def read_crop(self, image, box, page_number, index, rows):
        assert image.size == (200, 100)
        assert box == BoundingBox(20, 20, 100, 50)
        assert page_number == 4 and index == 0
        return rows[0].node, 0.8

    monkeypatch.setattr(NodeNameRecognizer, "read_crop", read_crop)
    result = _run_probe({"kind": "probe_node_name", "path": path, "page_number": 4, "dimensions": None,
                         "bbox": (0.1, 0.2, 0.5, 0.5), "table_rows": (NodeStringTableRow("INV1-1", 9),)}, None)
    assert result["candidate"]["name"] == "INV1-1"
    assert result["candidate"]["table_candidates"] == ["INV1-1"]
