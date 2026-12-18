"""Real local bridge transport for native MCP and the same-window CLI fallback."""

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest

from count_and_design.application.config import child_process_environment
from count_and_design.integration.bridge import BridgeServer
from count_and_design.integration.mcp_server import BridgeClient, create_server
from count_and_design.integration.runtime import window_id
from test_repair_plans import merge, prepared as prepared

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("transport", ["mcp", "cli"])
def test_real_client_submits_once_and_preserves_independent_work(prepared, monkeypatch, tmp_path, transport):
    from mcp.shared.memory import create_connected_server_and_client_session

    p = prepared
    discovery = tmp_path / "bridge.json"
    bridge = BridgeServer(p.gateway, p.workspace.workspace_id, discovery)
    monkeypatch.setenv("COUNT_DESIGN_BRIDGE_FILE", str(discovery))
    arguments = {
        "project_id": p.review.project_id,
        "base_revision": p.review.revision,
        "operations": [merge(1), merge(2)],
        "evidence_ids": ["e1", "e2"],
        "batch_size": 1,
        "request_id": f"real-{transport}-repair",
    }

    def value(reply):
        assert not reply.isError, reply.content
        return reply.structuredContent or json.loads(reply.content[0].text)

    async def native():
        async with create_connected_server_and_client_session(create_server(BridgeClient(discovery))) as session:
            names = {tool.name for tool in (await session.list_tools()).tools}
            assert {"start_repair_plan", "resume_repair_plan", "get_repair_plan"} <= names
            context = value(await session.call_tool("get_project_context", {"stage": 2}))
            assert context["repair_plan_client"]["cli"]["argv_prefix"][-2:] == ["--window", window_id(discovery)]
            return value(await session.call_tool("start_repair_plan", arguments))

    try:
        if transport == "mcp":
            started = asyncio.run(native())
        else:
            submission = tmp_path / "reviewed-plan.json"
            submission.write_text(json.dumps(arguments), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-m", "count_and_design", "--cli", "--window", window_id(discovery),
                 "call", "start_repair_plan", "--input", str(submission)],
                capture_output=True, timeout=30,
                env=child_process_environment(Path(__file__).resolve().parents[1] / "src"),
            )
            assert result.returncode == 0, result.stderr.decode(errors="replace") + result.stdout.decode(errors="replace")
            response = json.loads(result.stdout)
            assert response["ok"], response
            started = response["result"]
        status = p.workspace.jobs.wait(started["job_id"], 10)
        assert status.status == "succeeded"
        plan = p.plans.load(started["plan_id"])
        assert plan["next_batch"] == 2 and plan["completed_operations"] == 2
        assert len(plan["receipts"]) == 2
        assert all(r["preview_matches_published"] for r in plan["receipts"])
    finally:
        bridge.close()
