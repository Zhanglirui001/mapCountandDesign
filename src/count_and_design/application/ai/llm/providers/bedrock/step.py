"""Bedrock HTTP retries within the active step deadline."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

import requests

from ...deadline import request_timeout
from ...types import LlmServiceError

T = TypeVar("T")


def bedrock_http_retriable(exc: BaseException) -> bool:
    """Whether to retry: only transport timeouts, not HTTP status bodies."""

    if isinstance(exc, requests.Timeout):
        return True
    if isinstance(exc, LlmServiceError):
        message = str(exc).casefold()
        return "timed out" in message
    return False


def invoke_bedrock_http(
    send: Callable[[], T],
    *,
    max_transport_attempts: int,
) -> T:
    """Run one Bedrock HTTP exchange; retry only on timeout."""

    if max_transport_attempts < 1:
        raise LlmServiceError("Bedrock transport attempt count must be at least 1.")
    last: BaseException | None = None
    for attempt in range(1, max_transport_attempts + 1):
        request_timeout()
        try:
            return send()
        except (requests.RequestException, LlmServiceError) as exc:
            last = exc
            if attempt >= max_transport_attempts or not bedrock_http_retriable(exc):
                break
    assert last is not None
    if isinstance(last, LlmServiceError):
        raise last
    raise LlmServiceError(f"Bedrock request failed: {last}") from last