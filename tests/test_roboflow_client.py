"""Roboflow transport contract tests without network calls."""

from config_fixtures import config_fixture

import base64
from unittest.mock import Mock, patch

import pytest
import httpx

from count_and_design.application.ai.roboflow import (
    RoboflowClient,
    RoboflowServiceError,
)
from count_and_design.application.config import RoboflowConfig
from count_and_design.application.env import ConfigError


pytestmark = pytest.mark.unit
_POST = "count_and_design.application.ai.roboflow.client.httpx.AsyncClient.post"


def test_inline_workflow_encodes_images_and_preserves_all_outputs(tmp_path):
    """Transport must preserve caller inputs and every server output."""
    path = tmp_path / "image.png"
    path.write_bytes(b"file-image")
    outputs = [{"model": {"predictions": []}}, {"mask": "encoded"}]
    response = Mock(status_code=200)
    response.json.return_value = {"outputs": outputs}
    config = config_fixture(RoboflowConfig,
        base_url="http://192.168.70.249:9001",
        api_key="private-key",
        timeout=90,
    )
    specification = {"version": "1.0", "steps": []}
    parameters = {"classes": ["caller-defined-class"]}

    with patch(_POST, return_value=response) as post:
        result = RoboflowClient(config).run_workflow(
            specification=specification,
            images={"image": path, "crop": b"bytes", "remote": "https://test/image.png"},
            parameters=parameters,
            use_cache=False,
        )

    assert result == outputs
    assert parameters == {"classes": ["caller-defined-class"]}
    assert post.call_args.args == ("http://192.168.70.249:9001/workflows/run",)
    options = post.call_args.kwargs
    assert options["timeout"] is None  # Runtime enforces the complete exchange deadline.
    assert options["headers"]["Authorization"] == "Bearer private-key"
    assert options["json"] == {
        "specification": specification,
        "api_key": "private-key",
        "use_cache": False,
        "inputs": {
            "classes": parameters["classes"],
            "image": {"type": "base64", "value": base64.b64encode(b"file-image").decode()},
            "crop": {"type": "base64", "value": base64.b64encode(b"bytes").decode()},
            "remote": {"type": "url", "value": "https://test/image.png"},
        },
    }


@pytest.mark.parametrize("kwargs", [
    {"specification": {}},
    {"specification": {"version": "1"}, "images": {"image": b""}},
    {"specification": {"version": "1"}, "images": {"image": b"x"},
     "parameters": {"image": "collision"}},
])
def test_invalid_workflow_inputs_fail_before_network(kwargs):
    """Reject malformed specifications and image inputs before sending."""
    with patch(_POST) as post, pytest.raises(RoboflowServiceError):
        RoboflowClient(config_fixture(RoboflowConfig)).run_workflow(**kwargs)
    post.assert_not_called()


@pytest.mark.parametrize("failure", ["network", "http", "json", "shape", "item"])
def test_transport_errors_use_service_error_and_redact_key(failure):
    """Normalize network, HTTP, and malformed responses for callers."""
    response = Mock(status_code=200, text="private-key rejected")
    response.json.return_value = {"outputs": [{}]}
    options = {"return_value": response}
    if failure == "network":
        options = {"side_effect": httpx.ConnectError("private-key disconnected")}
    elif failure == "http":
        response.status_code = 403
    elif failure == "json":
        response.json.side_effect = ValueError("bad JSON")
    elif failure == "shape":
        response.json.return_value = {"outputs": {}}
    else:
        response.json.return_value = {"outputs": [None]}

    with patch(_POST, **options), pytest.raises(RoboflowServiceError) as error:
        RoboflowClient(config_fixture(RoboflowConfig, api_key="private-key")).run_workflow(
            specification={"version": "1.0"},
        )
    assert "private-key" not in str(error.value)
    if failure == "http":
        assert "HTTP 403" in str(error.value)


@pytest.mark.parametrize("value", ["0", "1.5"])
def test_from_env_rejects_invalid_jobs(tmp_path, monkeypatch, value):
    """Invalid worker counts must fail before a batch executor is created."""
    monkeypatch.setenv("ROBOFLOW_JOBS", value)
    with pytest.raises(ConfigError, match="ROBOFLOW_JOBS"):
        RoboflowClient.from_env(tmp_path / "missing.env")
