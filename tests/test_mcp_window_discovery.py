"""Read-only discovery skips exited processes and preserves uncertain windows."""

import ctypes
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import requests

from count_and_design.integration import mcp_server, runtime

pytestmark = pytest.mark.unit


def test_discovery_skips_exited_windows_without_deleting_records(monkeypatch, tmp_path):
    candidates = []
    for name, pid in (("exited", 101), ("live", 102), ("protected", 103), ("legacy", None)):
        path = tmp_path / name / "bridge.json"
        path.parent.mkdir()
        path.write_text(json.dumps({"pid": pid, "workspace_id": name}), encoding="utf-8")
        candidates.append(path)
    monkeypatch.setattr(mcp_server, "bridge_candidates", lambda: candidates)
    monkeypatch.setattr(mcp_server, "process_is_alive", lambda pid: {101: False, 102: True}.get(pid))
    client = mcp_server.BridgeClient(candidates[0])
    probed = []

    def probe(path, tool, arguments, *, timeout, workspace_id):
        probed.append(workspace_id)
        assert timeout == client._execution.bridge_probe_timeout_seconds
        if workspace_id == "protected":
            raise requests.Timeout()
        return {"page_count": 0}

    monkeypatch.setattr(client, "_call_file", probe)
    sessions = client.list_sessions()["sessions"]
    assert set(probed) == {"live", "protected", "legacy"}
    assert {s["workspace_id"] for s in sessions} == set(probed)
    assert next(s for s in sessions if s["workspace_id"] == "protected")["connection_status"] == "unresponsive"
    assert all(p.is_file() for p in candidates)


def test_start_reuses_live_window_despite_stale_discovery(monkeypatch, tmp_path):
    dead, live = tmp_path / "dead.json", tmp_path / "live.json"
    for path, pid in ((dead, 101), (live, 102)):
        path.write_text(json.dumps({"pid": pid, "workspace_id": str(pid)}), encoding="utf-8")
    monkeypatch.setattr(mcp_server, "bridge_file", lambda: tmp_path / "default.json")
    monkeypatch.setattr(mcp_server, "bridge_candidates", lambda: [dead, live])
    monkeypatch.setattr(mcp_server, "process_is_alive", lambda pid: pid == 102)
    launch = Mock(side_effect=AssertionError("An existing live window must be reused"))
    monkeypatch.setattr(mcp_server.subprocess, "Popen", launch)
    client = mcp_server.BridgeClient()

    def probe(path, tool, arguments, **kwargs):
        assert path == live
        return {"page_count": 0, "window_id": runtime.window_id(live)}

    monkeypatch.setattr(client, "_call_file", probe)
    assert client.start()["window_id"] == runtime.window_id(live)
    assert client.discovery_file == live
    launch.assert_not_called()


@pytest.mark.parametrize("handle,error,exit_code,read_ok,expected", [
    (None, 87, 0, True, False),
    (None, 5, 0, True, None),
    (42, 0, 259, True, True),
    (42, 0, 0, True, False),
    (42, 0, 0, False, None),
])
def test_windows_process_probe_is_read_only_and_closes_handles(monkeypatch, handle, error, exit_code, read_ok, expected):
    def read_exit(_handle, pointer):
        pointer._obj.value = exit_code
        return read_ok

    kernel = SimpleNamespace(OpenProcess=Mock(return_value=handle),
                             GetExitCodeProcess=Mock(side_effect=read_exit), CloseHandle=Mock())
    monkeypatch.setattr(runtime, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=kernel), raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: error, raising=False)
    assert runtime.process_is_alive(123) is expected
    kernel.OpenProcess.assert_called_once_with(0x1000, False, 123)
    if handle:
        kernel.CloseHandle.assert_called_once_with(handle)
    else:
        kernel.CloseHandle.assert_not_called()


@pytest.mark.parametrize("pid", [None, True, 2**80])
def test_legacy_or_invalid_pid_is_inconclusive(pid):
    assert runtime.process_is_alive(pid) is None
