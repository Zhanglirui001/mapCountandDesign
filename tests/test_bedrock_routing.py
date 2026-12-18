"""Bedrock model-id routing and Converse vs Responses dispatch."""

import base64
import json
from io import BytesIO
from unittest.mock import Mock

import pytest
from PIL import Image

from count_and_design.application.ai.llm.deadline import recognition_deadline
from count_and_design.application.ai.llm.providers.bedrock.routing import route_bedrock_model
from count_and_design.application.ai.llm.providers.bedrock.router import BedrockRouterProvider
from count_and_design.application.config import BedrockOpenAIConfig


pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("model_id", "route"),
    [
        ("us.openai.gpt-6.1-terra", "openai"),
        ("us.anthropic.claude-sonnet-4-5", "converse"),
        ("anthropic.claude-3-haiku", "converse"),
    ],
)
def test_route_bedrock_model(model_id, route):
    assert route_bedrock_model(model_id) == route


def _config(**overrides) -> BedrockOpenAIConfig:
    values = dict(
        api_key="key",
        model="us.openai.gpt-6.1-terra",
        fallback_model="",
        region="us-east-1",
        max_tokens=4096,
        reasoning="low",
        timeout=60.0,
        transport_max_attempts=3,
    )
    values.update(overrides)
    return BedrockOpenAIConfig(**values)


def _png() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (40, 40), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def test_router_sends_claude_to_converse(monkeypatch):
    posted = {}

    def post(url, json=None, headers=None, timeout=None):
        posted["url"] = url
        response = Mock(status_code=200)
        response.json.return_value = {
            "output": {
                "message": {
                    "content": [{"text": '{"detections": []}'}],
                },
            },
            "stopReason": "end_turn",
            "usage": {},
        }
        response.text = ""
        return response

    monkeypatch.setattr(
        "count_and_design.application.ai.llm.providers.bedrock.converse.requests.post",
        post,
    )
    with recognition_deadline(60.0):
        BedrockRouterProvider(
            _config(model="us.anthropic.claude-sonnet-4-5"),
        ).respond_with_image(
            _png(),
            input_text="prompt",
            instructions="sys",
            json_schema={"type": "object"},
            model="us.anthropic.claude-sonnet-4-5",
        )
    assert "/converse" in posted["url"]
    assert "claude-sonnet-4-5" in posted["url"]


def test_router_sends_gpt_to_responses(monkeypatch):
    posted = {}

    def post(url, json=None, headers=None, timeout=None):
        posted["url"] = url
        payload = '{"detections": []}'
        return Mock(
            status_code=200,
            text="",
            json=lambda: {
                "status": "completed",
                "output_text": payload,
                "usage": {},
            },
        )

    monkeypatch.setattr(
        "count_and_design.application.ai.llm.providers.bedrock.openai.requests.post",
        post,
    )
    with recognition_deadline(60.0):
        BedrockRouterProvider(_config()).respond_with_image(
            _png(),
            input_text="prompt",
            instructions="sys",
            json_schema={"type": "object"},
            model="us.openai.gpt-6.1-terra",
        )
    assert posted["url"].endswith("/openai/v1/responses")