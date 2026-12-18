"""Native MCP and the CLI fallback execute the same guarded background plans."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from count_and_design.application.workspace.contracts import CommandContext, Principal
from count_and_design.integration.bridge.protocol import CLI_CAPABILITY, cli_response
from count_and_design.integration.mcp_server import create_server, BridgeCallError
from count_and_design.workspace import cli
from test_repair_plans import prepared, merge

pytestmark = pytest.mark.unit


def result_payload(result):
    assert not result.isError, result.content
    return result.structuredContent or json.loads(result.content[0].text)


def test_native_mcp_client_lists_and_executes_background_repair(prepared):
    from mcp.shared.memory import create_connected_server_and_client_session

    p = prepared
    calls = []

    def call(name, **arguments):
        calls.append(name)
        if "base_revision" in arguments:
            arguments["expected_review_revision"] = arguments.pop("base_revision")
        result = p.gateway.execute_envelope({"api_version": 1, "op": name, "args": arguments})
        assert result.ok, result.error
        return {**result.value, "window_id": "selected-window"}

    async def verify():
        async with create_connected_server_and_client_session(create_server(SimpleNamespace(call=call))) as session:
            catalog = {t.name: t for t in (await session.list_tools()).tools}
            tools = set(catalog)
            architecture = (Path(__file__).resolve().parents[1] / "docs/CODEX_MCP_AGENT_ARCHITECTURE.md").read_text(encoding="utf-8")
            inventory = architecture.split("### 工具调用的业务顺序", 1)[0]
            documented = {line.split("|")[2].strip().strip("`") for line in inventory.splitlines()
                          if line.startswith("| ") and line.split("|")[2].strip().startswith("`")}
            assert documented == tools
            assert not catalog["cancel_recognition"].inputSchema.get("properties")
            assert "native" in catalog["get_review_evidence"].inputSchema["properties"]
            assert {"start_repair_plan", "get_repair_plan", "resume_repair_plan"} <= tools
            assert {"level", "stage", "view"} <= catalog["list_review_issues"].inputSchema["properties"].keys()
            context = result_payload(await session.call_tool("get_project_context", {"stage": 2}))
            assert "causal_groups" in context["repair_worklist"]
            assert "issue_counts_by_level" in context["repair_worklist"]
            issues = result_payload(await session.call_tool("list_review_issues", {
                "level": "root_cause", "stage": "table", "view": "groups", "page_number": 1}))
            assert issues["total"] == 0 and issues["items"] == []
            route = context["repair_plan_client"]["cli"]
            assert route["available"] and route["argv_prefix"][-2:] == ["--window", "selected-window"]
            started = result_payload(await session.call_tool("start_repair_plan", {
                "project_id": p.review.project_id, "base_revision": p.review.revision,
                "operations": [merge(1), merge(2)], "evidence_ids": ["e1", "e2"], "batch_size": 1,
                "request_id": "native-plan-client-test",
            }))
            status = await asyncio.to_thread(p.workspace.jobs.wait, started["job_id"], 10)
            assert status.status == "succeeded"
            final = result_payload(await session.call_tool("get_repair_plan", {
                "project_id": p.review.project_id, "plan_id": started["plan_id"],
            }))
            assert final["completed_operations"] == 2 and final["next_batch"] == 2
            assert "causality_changes" in final["latest_effects"]
            summary = result_payload(await session.call_tool("get_review_summary", {}))
            assert summary["validation"]["detail"] == "mismatches"
            assert "count_import" not in summary["validation"]
            full = result_payload(await session.call_tool("get_review_summary", {"detail": "full"}))
            assert "count_import" in full["validation"]
            assert full["repair_complete"] == summary["repair_complete"]
            assert calls.count("start_repair_plan") == 1
            assert "preview_corrections" not in calls and "apply_corrections" not in calls

    asyncio.run(verify())


def test_native_detail_mcp_forwards_opt_in_and_returns_image_frame():
    from mcp.shared.memory import create_connected_server_and_client_session

    calls = []

    def call(name, **arguments):
        calls.append((name, arguments))
        return {"metadata": {"image_frame": {"source": "pdf_native_crop"}}, "images": []}

    async def verify():
        async with create_connected_server_and_client_session(create_server(SimpleNamespace(call=call))) as session:
            value = result_payload(await session.call_tool("get_review_evidence", {
                "page_number": 13, "bbox": [.1, .2, .3, .4], "max_size": 2400, "native": True}))
            assert value["image_frame"]["source"] == "pdf_native_crop"
            assert calls == [("get_review_evidence", {
                "page_number": 13, "bbox": [.1, .2, .3, .4], "max_size": 2400, "native": True})]

    asyncio.run(verify())


@pytest.mark.parametrize("detail", ["compact", "full"])
def test_preview_rejection_is_machine_readable_without_a_second_request(detail):
    from mcp.shared.memory import create_connected_server_and_client_session

    calls = []
    details = {"page_number": 1, "entity_id": "n1", "field": "points", "preview_created": False,
               "changes_applied": False, "reason": "endpoints_not_joined"}

    def call(name, **arguments):
        calls.append(name)
        raise BridgeCallError({"error": "CAB endpoints must join the Node and Box",
                               "code": "correction_validation_failed", "details": details})

    async def verify():
        async with create_connected_server_and_client_session(create_server(SimpleNamespace(call=call))) as session:
            reply = result_payload(await session.call_tool("preview_corrections", {
                "detail": detail,
                "project_id": "project", "base_revision": 1, "evidence_ids": ["e1"],
                "operations": [{"op": "set_node_cab_path", "page_number": 1, "entity_id": "n1",
                                "points": [[0., 0.], [1., 1.]], "reason": "Inspected original path"}]}))
            assert reply["ok"] is False
            assert reply["error"]["code"] == "correction_validation_failed"
            assert reply["error"]["details"] == details
            assert calls == ["preview_corrections"]

    asyncio.run(verify())


@pytest.mark.parametrize("detail", [None, "compact", "full"])
def test_native_preview_detail_exposes_candidate_without_publishing(prepared, detail):
    from mcp.shared.memory import create_connected_server_and_client_session

    p = prepared
    before, revision = p.review.result(), p.review.revision
    calls = []

    def call(name, **arguments):
        calls.append((name, arguments))
        assert name == "preview_corrections" and "detail" not in arguments
        return p.review.preview(**arguments)

    async def verify():
        async with create_connected_server_and_client_session(create_server(SimpleNamespace(call=call))) as session:
            arguments = {"project_id": p.review.project_id, "base_revision": revision,
                         "operations": [merge(1)], "evidence_ids": ["e1"]}
            if detail is not None:
                arguments["detail"] = detail
            reply = result_payload(await session.call_tool("preview_corrections", arguments))
            saved = json.loads(Path(reply["details_path"]).read_text(encoding="utf-8"))
            assert reply["preview_id"] == saved["preview_id"]
            assert saved["changed_node_details"] and saved["semantic_pages"]
            if detail == "full":
                assert reply == saved
            else:
                assert "changed_node_details" not in reply and "semantic_pages" not in reply
                assert reply["changed_nodes"] == saved["changed_nodes"]
            assert p.review.result() is before and p.review.revision == revision
            assert len(calls) == 1

    asyncio.run(verify())


@pytest.mark.parametrize("detail", [None, "full"])
def test_native_job_detail_reads_existing_scale_preview(prepared, detail):
    from mcp.shared.memory import create_connected_server_and_client_session

    p = prepared
    preview = p.review.preview(p.review.project_id, p.review.revision, [merge(1)], ["e1"])
    status = {"job": {"job_id": "scale-job", "status": "succeeded", "preview": preview}}
    calls = []

    def call(name, **arguments):
        calls.append((name, arguments))
        return status

    async def verify():
        async with create_connected_server_and_client_session(create_server(SimpleNamespace(call=call))) as session:
            arguments = {"job_id": "scale-job"}
            if detail is not None:
                arguments["detail"] = detail
            reply = result_payload(await session.call_tool("get_job_status", arguments))
            candidate = reply["job"]["preview"]
            assert candidate["preview_id"] == preview["preview_id"]
            if detail == "full":
                assert reply == json.loads(json.dumps(status))
            else:
                assert "changed_node_details" not in candidate
            assert preview["changed_node_details"]  # compact reads must not mutate the stored result
            assert calls == [("get_job_status", {"job_id": "scale-job"})]

    asyncio.run(verify())


@pytest.mark.parametrize("tool", ["preview_corrections", "get_job_status"])
def test_native_detail_rejects_unknown_mode_before_bridge_call(tool):
    from mcp.shared.memory import create_connected_server_and_client_session

    calls = []

    async def verify():
        async with create_connected_server_and_client_session(create_server(
            SimpleNamespace(call=lambda *args, **kwargs: calls.append(args))
        )) as session:
            arguments = {"detail": "invalid"}
            if tool == "preview_corrections":
                arguments.update(project_id="project", base_revision=1, operations=[merge(1)], evidence_ids=["e1"])
            reply = await session.call_tool(tool, arguments)
            assert reply.isError and not calls

    asyncio.run(verify())


def test_cli_fallback_targets_same_window_and_starts_one_plan(prepared, monkeypatch, capsys, tmp_path):
    p = prepared
    path = tmp_path / "bridge.json"
    entry = {"workspace_id": p.workspace.workspace_id, "window_id": "selected-window",
             "capabilities": [CLI_CAPABILITY]}
    calls = []

    def post(discovery, envelope, **_):
        assert discovery == path and envelope["workspace_id"] == p.workspace.workspace_id
        calls.append(envelope["op"])
        result = p.gateway.execute_envelope(envelope, CommandContext(principal=Principal(kind="agent", id="CLI")))
        return cli_response(result, envelope["op"], workspace_id=p.workspace.workspace_id,
                            window_id=entry["window_id"], full=False)

    monkeypatch.setattr(cli, "BridgeClient", lambda **_: SimpleNamespace(post=post))
    monkeypatch.setattr(cli, "_discover", lambda _: [(path, entry)])
    submission = tmp_path / "reviewed-plan.json"
    submission.write_text(json.dumps({"project_id": p.review.project_id, "base_revision": p.review.revision,
        "operations": [merge(1), merge(2)], "evidence_ids": ["e1", "e2"], "batch_size": 1,
        "request_id": "cli-plan-client-test"}), encoding="utf-8")
    assert cli.main(["--window", entry["window_id"], "call", "start_repair_plan", "--input", str(submission)]) == 0
    response = json.loads(capsys.readouterr().out)
    assert response["ok"]
    started = response["result"]
    status = p.workspace.jobs.wait(started["job_id"], 10)
    assert status.status == "succeeded"
    assert p.plans.load(started["plan_id"])["completed_operations"] == 2
    assert calls == ["start_repair_plan"]


def test_frozen_context_route_keeps_exe_path_and_window_as_separate_arguments(monkeypatch, tmp_path):
    from mcp.shared.memory import create_connected_server_and_client_session

    executable = tmp_path / "Program Files" / "Count and Design.exe"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(executable))
    client = SimpleNamespace(call=lambda *_args, **_kwargs: {
        "window_id": "selected-window", "repair_plan_tools": ["start_repair_plan", "get_repair_plan", "resume_repair_plan"],
    })

    async def verify():
        async with create_connected_server_and_client_session(create_server(client)) as session:
            reply = result_payload(await session.call_tool("get_project_context", {"stage": 2}))
            route = reply["repair_plan_client"]["cli"]
            assert route["argv_prefix"] == [str(executable), "--cli", "--window", "selected-window"]
            assert route["cwd"] == str(executable.parent)

    asyncio.run(verify())
