"""LYNX cluster Bedrock recognition tests without remote inference."""

import base64

from config_fixtures import config_fixture
from io import BytesIO
import json
from threading import Barrier, Event
from unittest.mock import Mock

import pytest
from PIL import Image

from count_and_design.application.ai.llm.types import LlmServiceError
from count_and_design.application.ai_statistics.lynx_cluster_recognition import (
    PART_CLASSES,
    LynxClusterRecognizer,
    high_detail_view_size,
    polygons_to_model,
)
from count_and_design.application.config import (
    BedrockOpenAIConfig,
    ConfigError,
    LynxClusterConfig,
)


pytestmark = pytest.mark.unit


def _config(**overrides) -> LynxClusterConfig:
    values = dict(
        api_key="bedrock-key",
        model="us.openai.gpt-6.1-terra",
        fallback_model="",
        region="us-east-1",
        max_tokens=16384,
        reasoning="low",
        timeout=30.0,
        jobs=3,
        strategy="bedrock",
        transport_max_attempts=3,
    )
    values.update(overrides)
    return config_fixture(LynxClusterConfig, **values)


def _png(size: tuple[int, int] = (400, 100)) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size, "white").save(buffer, format="PNG")
    return buffer.getvalue()


def _posted_jpeg_size(body: dict) -> tuple[int, int]:
    image_url = body["input"][0]["content"][1]["image_url"]
    payload = image_url.split(",", 1)[1]
    with Image.open(BytesIO(base64.b64decode(payload))) as image:
        return image.size


def _response(detections: list[dict]) -> Mock:
    response = Mock(status_code=200)
    response.json.return_value = {
        "status": "completed",
        "output_text": json.dumps({"detections": detections}),
        "usage": {"input_tokens": 10, "output_tokens": 20},
    }
    response.text = ""
    return response


def _chain() -> list[dict]:
    return [
        {"class_name": "Label", "polygon": [10, 40, 40, 40, 40, 60, 10, 60]},
        {"class_name": "LeaderLine", "polygon": [40, 50, 200, 50]},
        {"class_name": "Arrowhead", "polygon": [195, 44, 210, 50, 195, 56]},
        {"class_name": "Box", "polygon": [210, 40, 230, 40, 230, 60, 210, 60]},
    ]


def test_recognition_posts_configured_model_and_associates(monkeypatch):
    """The business layer sends the env model and links the returned polygons."""
    posted = {}

    def post(url, json, headers, timeout):
        posted["url"] = url
        posted["body"] = json
        posted["headers"] = headers
        posted["timeout"] = timeout
        return _response(_chain())

    monkeypatch.setattr(
        "count_and_design.application.ai.llm.providers.bedrock.openai.requests.post",
        post,
    )
    result = LynxClusterRecognizer(_config()).recognize(_png())
    assert posted["url"] == (
        "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1/responses"
    )
    assert posted["body"]["model"] == "us.openai.gpt-6.1-terra"
    assert posted["body"]["reasoning"] == {"effort": "low"}
    assert posted["body"]["max_output_tokens"] == 16384
    assert posted["headers"]["Authorization"] == "Bearer bedrock-key"
    assert posted["timeout"] == pytest.approx(30.0, rel=0, abs=0.05)
    content = posted["body"]["input"][0]["content"]
    assert "Box:" in content[0]["text"]
    assert "Image size: 400 x 100 pixels." in content[0]["text"]
    assert content[1]["detail"] == "high"
    assert _posted_jpeg_size(posted["body"]) == (400, 100)
    assert result["summary"]["matched"] == 1
    relation = result["relations"][0]
    assert (relation["label_id"], relation["box_id"]) == (0, 0)
    assert relation["status"] == "matched"
    assert result["model"]["image"] == {"width": 400, "height": 100}
    assert result["usage"]["output_tokens"] == 20
    assert [value.split(":", 1)[0] for value in PART_CLASSES] == [
        "Box", "Label", "Arrowhead", "LeaderLine",
    ]


def test_high_detail_view_fits_the_patch_budget():
    """Squares above 1600 px become the documented 1600 px high-detail view."""
    assert high_detail_view_size(400, 100) == (400, 100)
    assert high_detail_view_size(1024, 1024) == (1024, 1024)
    assert high_detail_view_size(1600, 1600) == (1600, 1600)
    assert high_detail_view_size(2048, 2048) == (1600, 1600)
    assert high_detail_view_size(3072, 3072) == (1600, 1600)
    assert high_detail_view_size(6000, 4000) == (1920, 1280)


def test_scaled_polygons_are_rebuilt_on_the_original_canvas():
    """A polygon from a smaller view is scaled, and its mask uses the original size."""
    built, skipped = polygons_to_model(
        [{"class_name": "Box", "polygon": [0, 0, 10, 0, 10, 10, 0, 10]}],
        width=200,
        height=100,
        coordinate_width=100,
        coordinate_height=50,
    )
    assert skipped == 0
    assert built["image"] == {"width": 200, "height": 100}
    prediction = built["predictions"][0]
    assert prediction["rle_mask"]["size"] == [100, 200]
    assert prediction["width"] == pytest.approx(21)
    assert prediction["height"] == pytest.approx(21)


def test_oversized_image_is_sent_at_the_view_and_mapped_back(monkeypatch):
    """A 2048 image is posted at 1600, and detections land on the original canvas."""
    posted = {}

    def post(url, json, headers, timeout):
        posted["body"] = json
        return _response(_chain())

    monkeypatch.setattr(
        "count_and_design.application.ai.llm.providers.bedrock.openai.requests.post",
        post,
    )
    result = LynxClusterRecognizer(_config()).recognize(_png((2048, 2048)))
    content = posted["body"]["input"][0]["content"]
    assert "Image size: 1600 x 1600 pixels." in content[0]["text"]
    assert _posted_jpeg_size(posted["body"]) == (1600, 1600)
    assert result["model"]["image"] == {"width": 2048, "height": 2048}
    assert result["model"]["predictions"][0]["rle_mask"]["size"] == [2048, 2048]
    scale = 2048 / 1600
    label = result["detections"]["labels"][0]["xyxy"]
    assert label[0] == pytest.approx(10 * scale, abs=2)
    assert label[1] == pytest.approx(40 * scale, abs=2)
    assert result["summary"]["matched"] == 1


def test_explicit_model_override_replaces_env_model(monkeypatch):
    """A per-call model id overrides LYNX_CLUSTER_MODEL without changing the client."""
    posted = {}

    def post(url, json, headers, timeout):
        posted["model"] = json["model"]
        return _response([])

    monkeypatch.setattr(
        "count_and_design.application.ai.llm.providers.bedrock.openai.requests.post",
        post,
    )
    LynxClusterRecognizer(_config()).recognize(_png(), model="us.openai.gpt-6.1-sol")
    assert posted["model"] == "us.openai.gpt-6.1-sol"


def test_claude_model_uses_converse_endpoint(monkeypatch):
    """Anthropic cluster model ids hit Bedrock Converse, not OpenAI Responses."""
    posted = {}
    detection_payload = json.dumps({"detections": _chain()})

    def post(url, json=None, headers=None, timeout=None):
        posted["url"] = url
        response = Mock(status_code=200)
        response.json.return_value = {
            "output": {
                "message": {
                    "content": [{"text": detection_payload}],
                },
            },
            "stopReason": "end_turn",
            "usage": {"outputTokens": 20},
        }
        response.text = ""
        return response

    monkeypatch.setattr(
        "count_and_design.application.ai.llm.providers.bedrock.converse.requests.post",
        post,
    )
    result = LynxClusterRecognizer(
        _config(model="us.anthropic.claude-sonnet-4-5"),
    ).recognize(_png())
    assert "/converse" in posted["url"]
    assert result["summary"]["matched"] == 1


def test_primary_failure_retries_on_fallback_model(monkeypatch):
    """When the primary model fails, one retry uses LYNX_CLUSTER_FALLBACK_MODEL."""
    calls: list[str] = []

    def post(url, json, headers, timeout):
        calls.append(json["model"])
        if json["model"] == "us.openai.gpt-6.1-terra":
            response = Mock(status_code=400, text="bad request")
            return response
        return _response(_chain())

    monkeypatch.setattr(
        "count_and_design.application.ai.llm.providers.bedrock.openai.requests.post",
        post,
    )
    result = LynxClusterRecognizer(
        _config(
            model="us.openai.gpt-6.1-terra",
            fallback_model="us.openai.gpt-6.1-sol",
            transport_max_attempts=1,
        ),
    ).recognize(_png())
    assert calls == ["us.openai.gpt-6.1-terra", "us.openai.gpt-6.1-sol"]
    assert result["model_fallback"] == "us.openai.gpt-6.1-sol"
    assert result["response_model"] == "us.openai.gpt-6.1-sol"
    assert result["summary"]["matched"] == 1


def test_http_failure_is_explicit(monkeypatch):
    """A non-success Bedrock response does not enter association."""
    response = Mock(status_code=400, text="bad schema")
    monkeypatch.setattr(
        "count_and_design.application.ai.llm.providers.bedrock.openai.requests.post",
        lambda *args, **kwargs: response,
    )
    with pytest.raises(LlmServiceError, match="HTTP 400") as caught:
        LynxClusterRecognizer(_config()).recognize(_png())
    assert caught.value.status_code == 400


def test_batch_preserves_order_with_reverse_completion():
    """Configured jobs permit overlap while results stay matched to input images."""
    recognizer = LynxClusterRecognizer(_config(jobs=3))
    overlap = Barrier(3, timeout=5)
    release = [Event() for _ in range(3)]
    progress = []

    def recognize(image, *, model=None):
        index = int(image)
        overlap.wait()
        if index < 2:
            assert release[index + 1].wait(5)
        release[index].set()
        return {"index": index}

    recognizer.recognize = recognize
    results = recognizer.recognize_images(
        [b"0", b"1", b"2"],
        on_progress=lambda completed, total: progress.append((completed, total)),
    )
    assert results == [{"index": 0}, {"index": 1}, {"index": 2}]
    assert progress == [(1, 3), (2, 3), (3, 3)]


def test_explicit_batch_limit_and_errors_are_respected():
    """A per-call limit overrides jobs, and failed images cannot disappear."""
    recognizer = LynxClusterRecognizer(_config(jobs=0))
    recognizer.recognize = Mock(return_value={"ok": True})
    assert recognizer.recognize_images([b"image"], max_concurrent=1) == [{"ok": True}]
    with pytest.raises(LlmServiceError, match="concurrency"):
        recognizer.recognize_images([b"image"])
    recognizer.recognize.side_effect = LlmServiceError("failed image")
    with pytest.raises(LlmServiceError, match="failed image"):
        recognizer.recognize_images([b"image"], max_concurrent=1)


def test_env_selects_terra_model(tmp_path, monkeypatch):
    """Cluster model and token or reasoning overrides come from LYNX_CLUSTER_*."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join([
            "BEDROCK_API_KEY=bedrock-key",
            "BEDROCK_REGION=us-west-2",
            "AGENT3_CLUSTER_RECOGNITION_TIMEOUT_SECONDS=45",
            "BEDROCK_OPENAI_MAX_TOKENS=4096",
            "BEDROCK_OPENAI_REASONING=low",
            "LYNX_CLUSTER_MODEL=us.openai.gpt-6.1-terra",
            "LYNX_CLUSTER_FALLBACK_MODEL=us.openai.gpt-6.1-sol",
            "LYNX_CLUSTER_MAX_TOKENS=8192",
            "LYNX_CLUSTER_REASONING=medium",
            "LYNX_CLUSTER_JOBS=4",
        ]),
        encoding="utf-8",
    )
    monkeypatch.setenv("ENV_FILE", str(env_file))
    monkeypatch.delenv("LYNX_CLUSTER_STRATEGY", raising=False)
    shared = BedrockOpenAIConfig.from_env(env_file)
    assert shared.model == "us.openai.gpt-6.1-terra"
    assert shared.max_tokens == 4096
    assert shared.reasoning == "low"
    config = LynxClusterConfig.from_env(env_file)
    assert config.model == "us.openai.gpt-6.1-terra"
    assert config.fallback_model == "us.openai.gpt-6.1-sol"
    assert config.region == "us-west-2"
    assert config.timeout == 45
    assert config.max_tokens == 8192
    assert config.reasoning == "medium"
    assert config.jobs == 4
    assert config.strategy == "bedrock"
    assert config.api_key == "bedrock-key"
    assert config.to_openai_config().model == "us.openai.gpt-6.1-terra"
    with pytest.raises(ConfigError, match="LYNX_CLUSTER_REASONING"):
        env_file.write_text(
            "BEDROCK_API_KEY=bedrock-key\nLYNX_CLUSTER_REASONING=minimal\n",
            encoding="utf-8",
        )
        LynxClusterConfig.from_env(env_file)
