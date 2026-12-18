"""Import context gates without Qt windows or external services."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from count_and_design.application.ai_statistics.models import EOR_OPTIONS, PROJECT_TYPE_OPTIONS
from count_and_design.application.workspace.review.drawing_context import drawing_context_input

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("project_type,eor,missing", [
    ("", "", ["project_type", "eor"]),
    ("LYNX Plus Cluster", "", ["eor"]),
    ("", "Revamp", ["project_type"]),
    ("LYNX", "EVS", ["project_type"]),
    ("Harness or IBEX", "unknown", ["eor"]),
])
def test_missing_context_has_full_dropdown_choices_without_defaults(project_type, eor, missing):
    required = drawing_context_input(project_type, eor)
    assert required["json_schema"]["required"] == missing
    assert [f["field"] for f in required["fields"]] == missing
    options = {"project_type": PROJECT_TYPE_OPTIONS, "eor": EOR_OPTIONS}
    for field in required["fields"]:
        name = field["field"]
        assert field["options"] == list(options[name])
        assert field["widget"] == "select"
        assert required["json_schema"]["properties"][name]["enum"] == list(options[name])
        assert "default" not in field
        assert "default" not in required["json_schema"]["properties"][name]
    assert all(k not in missing for k in required["provided_values"])


@pytest.mark.parametrize("project_type,eor", [
    ("LYNX Plus Cluster", "EVS"), ("Harness or IBEX", "Revamp"),
])
def test_existing_explicit_choices_need_no_question(project_type, eor):
    assert drawing_context_input(project_type, eor) is None


@pytest.mark.parametrize("client_action,supplied,missing", [
    (None, {}, ["project_type", "eor"]),
    ("accept", {"project_type": "LYNX Plus Cluster"}, ["eor"]),
    ("accept", {"project_type": "unknown", "eor": "EVS"}, ["project_type"]),
    ("accept", {"project_type": "LYNX Plus Cluster", "eor": "EVS"}, []),
])
def test_import_pdf_collects_choices_without_native_form(monkeypatch, tmp_path, client_action, supplied, missing):
    pytest.importorskip("mcp")
    from mcp.shared.memory import create_connected_server_and_client_session
    from mcp.types import ElicitResult
    from count_and_design.integration.mcp_server import BridgeClient, create_server

    bridge = BridgeClient(tmp_path / "first.json")
    send = Mock(return_value={"imported": True})
    monkeypatch.setattr(bridge, "_call_file", send)
    path = str(tmp_path / "drawing.pdf")
    forms = []

    async def elicit(context, params):
        forms.append(params)
        return ElicitResult(action=client_action, content={})

    def value(result):
        assert not result.isError, result.content
        return result.structuredContent or json.loads(result.content[0].text)

    async def verify():
        async with create_connected_server_and_client_session(
            create_server(bridge), elicitation_callback=elicit if client_action else None,
        ) as session:
            result = value(await session.call_tool("import_pdf", {"path": path, **supplied}))
            if missing:
                send.assert_not_called()
                assert result["status"] == "requires_user_input"
                assert result["imported"] is False
                required = result["required_user_input"]
                assert required["json_schema"]["required"] == missing
                assert required["provided_values"] == {
                    k: v for k, v in supplied.items() if k not in missing
                }
                options = {"project_type": PROJECT_TYPE_OPTIONS, "eor": EOR_OPTIONS}
                for field in required["fields"]:
                    assert field["options"] == list(options[field["field"]])
                # A later explicit answer retries the ordinary import path.
                answered = {"project_type": "Harness or IBEX", "eor": "EVS"}
                answered.update(required["provided_values"])
                result = value(await session.call_tool("import_pdf", {"path": path, **answered}))
            else:
                answered = supplied
            assert result["imported"] is True
            send.assert_called_once_with(bridge.discovery_file, "import_pdf", {
                "path": path, "replace_existing": False, **answered,
            })
        assert forms == []

    asyncio.run(verify())


@pytest.mark.parametrize("scenario", [
    "near", "gap", "orientation", "cancel", "saved", "unsupported", "stale", "stale_during_form",
])
def test_stage_review_uses_clickable_choices_without_bypassing_review(monkeypatch, tmp_path, scenario):
    pytest.importorskip("mcp")
    from mcp.shared.memory import create_connected_server_and_client_session
    from mcp.types import ElicitResult
    from count_and_design.integration.mcp_server import BridgeClient, create_server

    first_window = tmp_path / "first.json"
    first_window.write_text(json.dumps({"workspace_id": "initial"}), encoding="utf-8")
    bridge = BridgeClient(first_window)
    orientation = scenario not in {"near", "gap"}
    labels = dict(zip(("P-N", "P-S", "P-E", "P-W", "P-B", "N-B"), (
        "P-N north", "P-S south", "P-E east", "P-W west", "P-B positive to box", "N-B negative to box",
    )))
    current = {"project_id": "test-project", "revision": 2 if scenario == "stale" else 1}
    if orientation and scenario != "saved":
        current["required_user_input"] = {
            "field": "panel_orientation", "options": list(labels), "option_labels": labels,
        }
    writes = []

    def bridge_call(discovery_file, tool, arguments, *, workspace_id=None):
        assert discovery_file == first_window
        assert workspace_id == "initial"
        if tool == "get_project_context":
            return current.copy()
        assert tool == "confirm_stage_review"
        if orientation and arguments["expected_review_revision"] != current["revision"]:
            raise ValueError("Review revision changed")
        writes.append(arguments)
        return {"confirmed": True}

    monkeypatch.setattr(bridge, "_call_file", bridge_call)
    forms = []

    async def elicit(context, params):
        assert not writes and orientation
        forms.append(params.requestedSchema)
        bridge.discovery_file = tmp_path / "second.json"
        if scenario == "cancel":
            return ElicitResult(action="cancel")
        if scenario == "stale_during_form":
            current["revision"] = 2
        return ElicitResult(action="accept", content={"panel_orientation": labels["N-B"]})

    async def verify():
        async with create_connected_server_and_client_session(
            create_server(bridge), elicitation_callback=None if scenario == "unsupported" else elicit,
        ) as session:
            return await session.call_tool("confirm_stage_review", {
                "project_id": "test-project", "base_revision": 1, "stage": 1 if orientation else 0,
                "evidence_ids": [], "notes": "Triaged",
                "gap_resolutions": [{"page_number": 5, "reason": "Notes sheet"}] if scenario == "gap" else None,
            })

    result = asyncio.run(verify())
    payload = result.structuredContent or json.loads(result.content[0].text) if not result.isError else None
    assert len(forms) == (1 if scenario in {"cancel", "orientation", "stale_during_form"} else 0)
    if scenario == "orientation":
        assert forms[0]["properties"]["panel_orientation"]["enum"] == list(labels.values())
        assert writes[0]["panel_orientation"] == "N-B"
    elif scenario in {"near", "gap", "saved"}:
        assert "threshold_review_decision" not in writes[0]
        assert "panel_orientation" not in writes[0]
    else:
        assert not writes
        if scenario == "unsupported":
            assert payload["required_user_input"]["option_labels"] == labels
        elif scenario in {"stale", "stale_during_form"}:
            assert result.isError and "revision changed" in result.content[0].text
        else:
            assert payload == {"status": "cancel"}


@pytest.mark.parametrize("answer", ["review", "skip", "cancel", "decline", "invalid", "unsupported", "stale"])
def test_optional_review_waits_for_submission_without_confirming(monkeypatch, tmp_path, answer):
    from mcp.shared.memory import create_connected_server_and_client_session
    from mcp.types import ElicitResult
    from count_and_design.integration.mcp_server import BridgeClient, create_server

    bridge_file = tmp_path / "bridge.json"
    bridge_file.write_text(json.dumps({"workspace_id": "original"}), encoding="utf-8")
    bridge = BridgeClient(bridge_file)
    current = {"project_id": "drawing", "revision": 7,
               "agent1_review": {"optional_review_pages": [68, 69], "layout_gaps": []}}
    writes = []

    def call(path, tool, arguments, *, workspace_id):
        assert path == bridge_file and workspace_id == "original"
        if tool == "get_project_context":
            return current.copy()
        assert tool == "confirm_stage_review"
        writes.append(arguments)
        return {"confirmed": True}

    monkeypatch.setattr(bridge, "_call_file", call)

    async def verify():
        shown, submit = asyncio.Event(), asyncio.Event()

        async def elicit(context, params):
            assert "68, 69" in params.message
            field = params.requestedSchema["properties"]["threshold_review_choice"]
            assert field["enum"] == ["核对这些页面的原图", "跳过复核，继续识别"]
            assert "default" not in field
            shown.set()
            await submit.wait()
            if answer in {"cancel", "decline"}:
                return ElicitResult(action=answer)
            if answer == "stale":
                current["revision"] = 8
            value = {"review": field["enum"][0], "skip": field["enum"][1],
                     "stale": field["enum"][1]}.get(answer, "invalid")
            return ElicitResult(action="accept", content={"threshold_review_choice": value})

        async with create_connected_server_and_client_session(
            create_server(bridge), elicitation_callback=None if answer == "unsupported" else elicit,
        ) as session:
            task = asyncio.create_task(session.call_tool("confirm_stage_review", {
                "project_id": "drawing", "base_revision": 7, "stage": 0,
                "evidence_ids": [], "notes": "Classification result triage",
            }))
            if answer != "unsupported":
                await shown.wait()
                assert not task.done() and writes == []
                submit.set()
            return await task

    result = asyncio.run(verify())
    if answer == "stale":
        assert result.isError and "revision changed" in result.content[0].text
        assert writes == []
        return
    assert not result.isError, result.content
    payload = result.structuredContent or json.loads(result.content[0].text)
    if answer == "skip":
        assert payload["confirmed"] is True
        assert len(writes) == 1
        assert writes[0]["threshold_review_decision"] == "declined"
        assert writes[0]["expected_review_revision"] == 7
    else:
        assert writes == []
        if answer == "review":
            assert payload["status"] == "requires_review" and payload["confirmed"] is False
            assert payload["page_numbers"] == [68, 69]
        elif answer in {"cancel", "decline"}:
            assert payload["status"] == answer
        else:
            assert payload["status"] == "requires_user_input"
            assert payload["required_user_input"]["page_numbers"] == [68, 69]


def test_bound_call_rejects_replacement_at_same_discovery_path(tmp_path):
    from count_and_design.integration.mcp_server import BridgeClient

    path = tmp_path / "window.json"
    path.write_text(json.dumps({"workspace_id": "original"}), encoding="utf-8")
    execute = BridgeClient(path).bind_call()
    path.write_text(json.dumps({"workspace_id": "replacement"}), encoding="utf-8")
    with pytest.raises(ValueError, match="workspace changed"):
        execute("import_pdf")


@pytest.mark.parametrize("tool", ["start_session", "preview_project_context"])
def test_other_missing_choices_share_the_native_form(monkeypatch, tmp_path, tool):
    pytest.importorskip("mcp")
    from mcp.shared.memory import create_connected_server_and_client_session
    from mcp.types import ElicitResult
    from count_and_design.integration.mcp_server import BridgeClient, WindowSelectionRequired, create_server

    path = tmp_path / "first.json"
    path.write_text(json.dumps({"workspace_id": "initial"}), encoding="utf-8")
    bridge = BridgeClient(path)
    sent = []
    forms = []

    def start(new_window=False, selected_window_id=None, *, expected_workspace_id=None):
        assert not new_window
        if selected_window_id is None:
            raise WindowSelectionRequired([
                {"window_id": "first", "pdf_path": "test.pdf"},
                {"window_id": "second", "workspace_id": "candidate"},
            ])
        assert expected_workspace_id == "candidate"
        sent.append(selected_window_id)
        return {"selected": True}

    def bridge_call(discovery_file, name, arguments, *, workspace_id):
        assert workspace_id == "initial"
        if name == "get_project_context":
            return {"project_id": "test-project", "revision": 1, "pdf_path": "test.pdf"}
        assert name == "preview_project_context"
        sent.append(arguments)
        return {"preview_id": "preview"}

    monkeypatch.setattr(bridge, "start", start)
    monkeypatch.setattr(bridge, "_call_file", bridge_call)

    async def elicit(context, params):
        assert not sent
        forms.append(params.requestedSchema)
        form = {"window_id": "空白窗口（窗口 second）"} if tool == "start_session" else {"eor": "EVS"}
        return ElicitResult(action="accept", content=form)

    async def verify():
        arguments = {} if tool == "start_session" else {
            "project_id": "test-project", "base_revision": 1, "reason": "Correction", "project_type": "Harness or IBEX",
        }
        async with create_connected_server_and_client_session(create_server(bridge), elicitation_callback=elicit) as session:
            result = await session.call_tool(tool, arguments)
        assert not result.isError, result.content
        return result.structuredContent or json.loads(result.content[0].text)

    result = asyncio.run(verify())
    if tool == "start_session":
        assert result == {"selected": True} and sent == ["second"]
        assert forms[0]["properties"]["window_id"]["enum"] == ["test.pdf（窗口 first）", "空白窗口（窗口 second）"]
    else:
        assert result == {"preview_id": "preview"}
        assert forms[0]["required"] == ["eor"]
        assert sent[0]["project_type"] == "Harness or IBEX" and sent[0]["eor"] == "EVS"


@pytest.mark.parametrize("tool,args", [
    ("import_pdf", {"path": "must-not-be-opened.pdf"}),
    ("import_pdf", {"path": "must-not-be-opened.pdf", "project_type": "LYNX Plus Cluster"}),
    ("start_recognition", {"stage": 0}),
    ("start_recognition", {"stage": 2}),
])
def test_direct_bridge_cannot_bypass_missing_context(tool, args, tmp_path):
    from support_workspace import make_workspace
    from count_and_design.application.ai_statistics import AIStatisticsWorkflow, FakePageClassificationProvider
    recognition, review, workspace, gateway = make_workspace(AIStatisticsWorkflow(FakePageClassificationProvider()), tmp_path / "review")
    response = gateway.execute_envelope({"api_version": 1, "op": tool, "args": args})
    assert response.ok
    assert response.value["status"] == "requires_user_input"
    assert recognition.snapshot.pdf_path is None
    assert not workspace.jobs.active_job_ids()


def test_gui_tools_loader_rejects_context_before_opening_pdf():
    from count_and_design.gui.views.ai_statistics.tab import AIStatisticsTab

    tab = SimpleNamespace(_upload_in_progress=False, _view_model=SimpleNamespace(is_ai_running=False))
    with pytest.raises(ValueError, match="valid project_type and EOR"):
        AIStatisticsTab.load_pdf_for_tools(tab, "must-not-be-opened.pdf")
