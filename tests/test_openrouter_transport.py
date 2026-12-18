"""OpenRouter timeout-only transport retries."""

import asyncio

import httpx
import pytest

from count_and_design.application.ai.llm.deadline import recognition_deadline
from count_and_design.application.ai.llm.providers.openrouter_transport import (
    invoke_openrouter_http,
)
from count_and_design.application.ai.llm.types import LlmServiceError


pytestmark = pytest.mark.unit


def test_invoke_openrouter_http_retries_timeouts():
    calls = 0

    async def send():
        nonlocal calls
        calls += 1
        if calls < 3:
            raise httpx.ReadTimeout("read timed out")
        return "ok"

    async def run():
        return await invoke_openrouter_http(send, max_transport_attempts=3)

    with recognition_deadline(60.0):
        assert asyncio.run(run()) == "ok"
    assert calls == 3


def test_invoke_openrouter_http_does_not_retry_http_errors():
    calls = 0

    async def send():
        nonlocal calls
        calls += 1
        raise LlmServiceError("OpenRouter server request returned HTTP 503")

    async def run():
        await invoke_openrouter_http(send, max_transport_attempts=3)

    with recognition_deadline(60.0), pytest.raises(LlmServiceError, match="HTTP 503"):
        asyncio.run(run())
    assert calls == 1