"""OpenRouter HTTP retries within the active step deadline (timeout only)."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TypeVar

import httpx

from ..deadline import request_timeout
from ..types import LlmServiceError

T = TypeVar("T")


def openrouter_transport_retriable(exc: BaseException) -> bool:
    """Whether to retry: only transport timeouts, not HTTP status bodies."""

    if isinstance(exc, (asyncio.TimeoutError, httpx.TimeoutException)):
        return True
    if isinstance(exc, httpx.HTTPError):
        return "timed out" in str(exc).casefold()
    if isinstance(exc, LlmServiceError):
        return "timed out" in str(exc).casefold()
    return False


async def invoke_openrouter_http(
    send: Callable[[], Awaitable[T]],
    *,
    max_transport_attempts: int,
    step_timeout: float | None = None,
) -> T:
    """Run one OpenRouter HTTP exchange; retry only on timeout."""

    if max_transport_attempts < 1:
        raise LlmServiceError("OpenRouter transport attempt count must be at least 1.")
    last: BaseException | None = None
    for attempt in range(1, max_transport_attempts + 1):
        request_timeout(step_timeout)
        try:
            return await send()
        except (asyncio.TimeoutError, httpx.HTTPError, LlmServiceError) as exc:
            last = exc
            if attempt >= max_transport_attempts or not openrouter_transport_retriable(exc):
                break
    assert last is not None
    if isinstance(last, LlmServiceError):
        raise last
    raise LlmServiceError(f"OpenRouter request failed: {last}") from last