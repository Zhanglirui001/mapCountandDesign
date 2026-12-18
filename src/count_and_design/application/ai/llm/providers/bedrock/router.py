"""Bedrock vision router across OpenAI Responses and Converse."""

from __future__ import annotations

from typing import Any

from count_and_design.application.config import BedrockOpenAIConfig

from ...types import LlmCompletionResult, LlmServiceError
from .converse import BedrockConverseConfig, BedrockConverseProvider
from .openai import BedrockOpenAIProvider
from .routing import fallback_model_for, route_bedrock_model


class BedrockRouterProvider:
    """Dispatch vision requests with HTTP retries and optional model fallback."""

    def __init__(self, config: BedrockOpenAIConfig) -> None:
        self._config = config
        self._openai = BedrockOpenAIProvider(config)
        timeout = config.timeout
        if timeout is None:
            raise LlmServiceError(
                "Bedrock cluster calls require a step timeout on BedrockOpenAIConfig."
            )
        self._converse = BedrockConverseProvider(
            BedrockConverseConfig(
                api_key=config.api_key,
                region=config.region,
                model=config.model,
                max_tokens=config.max_tokens,
                timeout=timeout,
                transport_max_attempts=config.transport_max_attempts,
            )
        )

    def respond_with_image(
        self,
        image_jpeg: bytes,
        *,
        input_text: str,
        instructions: str,
        json_schema: dict[str, Any] | None = None,
        schema_name: str = "response",
        model: str | None = None,
        reasoning_effort: str | None = None,
        max_output_tokens: int | None = None,
        detail: str = "high",
    ) -> LlmCompletionResult:
        primary_id = (self._config.model if model is None else model).strip()
        if not primary_id:
            raise LlmServiceError("Bedrock model id is empty.")
        common = dict(
            image_jpeg=image_jpeg,
            input_text=input_text,
            instructions=instructions,
            json_schema=json_schema,
            schema_name=schema_name,
            reasoning_effort=reasoning_effort,
            max_output_tokens=max_output_tokens,
            detail=detail,
        )
        try:
            completion = self._dispatch_once(model_id=primary_id, **common)
            return _annotate_bedrock_result(
                completion,
                model_requested=primary_id,
                model_used=primary_id,
                route=route_bedrock_model(primary_id),
            )
        except LlmServiceError as exc:
            fallback_id = fallback_model_for(primary_id, self._config.fallback_model)
            if fallback_id is None:
                raise
            try:
                completion = self._dispatch_once(model_id=fallback_id, **common)
                return _annotate_bedrock_result(
                    completion,
                    model_requested=primary_id,
                    model_used=fallback_id,
                    route=route_bedrock_model(fallback_id),
                    model_fallback=fallback_id,
                    primary_error=str(exc),
                )
            except LlmServiceError as fallback_exc:
                raise LlmServiceError(
                    f"primary model {primary_id!r} failed: {exc}; "
                    f"fallback model {fallback_id!r} also failed: {fallback_exc}"
                ) from fallback_exc

    def _dispatch_once(
        self,
        *,
        model_id: str,
        image_jpeg: bytes,
        input_text: str,
        instructions: str,
        json_schema: dict[str, Any] | None,
        schema_name: str,
        reasoning_effort: str | None,
        max_output_tokens: int | None,
        detail: str,
    ) -> LlmCompletionResult:
        route = route_bedrock_model(model_id)
        common = dict(
            image_jpeg=image_jpeg,
            input_text=input_text,
            instructions=instructions,
            json_schema=json_schema,
            schema_name=schema_name,
            model=model_id,
            reasoning_effort=reasoning_effort,
            max_output_tokens=max_output_tokens,
            detail=detail,
        )
        if route == "converse":
            return self._converse.respond_with_image(**common)
        return self._openai.respond_with_image(**common)


def _annotate_bedrock_result(
    result: LlmCompletionResult,
    *,
    model_requested: str,
    model_used: str,
    route: str,
    model_fallback: str | None = None,
    primary_error: str | None = None,
) -> LlmCompletionResult:
    raw = dict(result.raw)
    bedrock = {
        "model_requested": model_requested,
        "model_used": model_used,
        "route": route,
    }
    if model_fallback:
        raw["model_fallback"] = model_fallback
        bedrock["model_fallback"] = model_fallback
    if primary_error:
        bedrock["primary_error"] = primary_error
    raw["bedrock"] = bedrock
    return LlmCompletionResult(
        content=result.content,
        model=result.model or model_used,
        finish_reason=result.finish_reason,
        reasoning=result.reasoning,
        usage=result.usage,
        raw=raw,
    )