"""Bedrock API selection for a model id (Responses vs Converse)."""

from __future__ import annotations

from typing import Literal

from ...types import LlmServiceError

BedrockApiRoute = Literal["openai", "converse"]


def route_bedrock_model(model_id: str) -> BedrockApiRoute:
    """Return ``openai`` (Responses) or ``converse`` (Anthropic on Bedrock)."""

    normalized = model_id.strip()
    if not normalized:
        raise LlmServiceError("Bedrock model id is empty.")
    lowered = normalized.casefold()
    if lowered.startswith("us.anthropic.") or lowered.startswith("anthropic."):
        return "converse"
    if "claude" in lowered:
        return "converse"
    if lowered.startswith("us.openai.") or "gpt-" in lowered:
        return "openai"
    raise LlmServiceError(
        f"Unsupported Bedrock model id {model_id!r}; "
        "expected us.openai.* (Responses) or us.anthropic.*/claude (Converse)."
    )


def fallback_model_for(primary_model: str, fallback_model: str) -> str | None:
    """Return a Bedrock model id for one retry, or None when disabled."""

    candidate = fallback_model.strip()
    if not candidate or candidate == primary_model.strip():
        return None
    return candidate