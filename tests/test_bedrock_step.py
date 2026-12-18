"""Bedrock transport retry helpers."""

import pytest
import requests

from count_and_design.application.ai.llm.deadline import recognition_deadline
from count_and_design.application.ai.llm.providers.bedrock.step import invoke_bedrock_http
from count_and_design.application.ai.llm.types import LlmServiceError


pytestmark = pytest.mark.unit


def test_invoke_bedrock_http_retries_timeouts():
    calls = 0

    def send():
        nonlocal calls
        calls += 1
        if calls < 3:
            raise requests.Timeout("read timed out")
        return "ok"

    with recognition_deadline(60.0):
        assert invoke_bedrock_http(send, max_transport_attempts=3) == "ok"
    assert calls == 3


def test_invoke_bedrock_http_does_not_retry_http_errors():
    calls = 0

    def send():
        nonlocal calls
        calls += 1
        error = LlmServiceError("Bedrock OpenAI returned HTTP 503")
        error.status_code = 503
        raise error

    with recognition_deadline(60.0), pytest.raises(LlmServiceError, match="HTTP 503"):
        invoke_bedrock_http(send, max_transport_attempts=3)
    assert calls == 1


def test_invoke_bedrock_http_does_not_retry_client_errors():
    def send():
        error = LlmServiceError("Bedrock OpenAI returned HTTP 400")
        error.status_code = 400
        raise error

    with recognition_deadline(60.0), pytest.raises(LlmServiceError, match="HTTP 400"):
        invoke_bedrock_http(send, max_transport_attempts=3)