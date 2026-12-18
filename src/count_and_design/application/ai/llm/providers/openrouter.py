"""OpenRouter LLM provider using the OpenAI-compatible chat API."""

from __future__ import annotations

from ..deadline import request_timeout

import base64
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

import httpx
import requests

from count_and_design.application.config import OpenRouterLlmConfig

from ..types import ChatMessage, LlmCompletionResult, LlmServiceError
from .openrouter_runtime import get_openrouter_runtime
from .openrouter_transport import invoke_openrouter_http

_IMAGE_MIME_TYPES = frozenset(
    {"image/png", "image/jpeg", "image/jpg", "image/gif", "image/webp"}
)

# A response that stopped at its output budget carries no usable answer: the
# model ran out of tokens before finishing. It is retried on the fallback
# model exactly like an empty response.
_TRUNCATED_FINISH_REASONS = frozenset({"length", "max_tokens"})


def _is_empty_completion(result: LlmCompletionResult) -> bool:
    """True when a completion carries no usable answer.

    Empty (or whitespace-only) content is the direct case; a truncated
    response (``finish_reason`` reporting a length limit) counts as empty as
    well, because the model never delivered its answer.
    """

    if not str(getattr(result, "content", "") or "").strip():
        return True
    finish_reason = str(getattr(result, "finish_reason", "") or "")
    return finish_reason.strip().casefold() in _TRUNCATED_FINISH_REASONS


def _with_fallback_diagnostics(
    result: LlmCompletionResult,
    *,
    primary_model: str,
    fallback_model: str,
    primary_failure: str,
) -> LlmCompletionResult:
    """Attach which model answered and why the primary was skipped.

    The diagnostics land in ``raw["model_fallback"]`` so debug exports keep
    the full model chain without changing the normalized content contract.
    """

    raw = dict(getattr(result, "raw", None) or {})
    raw["model_fallback"] = {
        "primary_model": primary_model,
        "primary_failure": primary_failure,
        "fallback_model": fallback_model,
        "fallback_empty": _is_empty_completion(result),
    }
    return replace(result, raw=raw)


class OpenRouterLlmProvider:
    """Client for models routed through OpenRouter."""

    def __init__(self, config: OpenRouterLlmConfig) -> None:
        self._config = config

    @property
    def config(self) -> OpenRouterLlmConfig:
        return self._config

    @property
    def fallback_model(self) -> str:
        """Model that answers when the primary model returns nothing."""

        return self._config.fallback_model.strip()

    def list_models(self, *, refresh: bool = False) -> list[str]:
        del refresh
        try:
            response = requests.get(
                self._config.models_url,
                headers=self._auth_headers(),
                timeout=request_timeout(self._config.model_probe_timeout),
            )
        except requests.RequestException as exc:
            raise LlmServiceError(
                f"OpenRouter model discovery failed: {exc}"
            ) from exc
        self._raise_for_status(response, operation="model discovery")
        try:
            payload = response.json()
        except ValueError as exc:
            raise LlmServiceError(
                "OpenRouter model discovery returned invalid JSON."
            ) from exc
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, list):
            raise LlmServiceError(
                "OpenRouter model discovery response did not contain data[]."
            )
        model_ids = [
            str(item["id"])
            for item in data
            if isinstance(item, dict) and item.get("id")
        ]
        if not model_ids:
            raise LlmServiceError(
                "OpenRouter did not advertise any models."
            )
        return model_ids

    def resolve_model(self, *, refresh: bool = False) -> str:
        if self._config.model:
            return self._config.model
        return self.list_models(refresh=refresh)[0]

    def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_completion_tokens: int | None = None,
        reasoning_effort: str | None = None,
        include_reasoning: bool | None = None,
        stream: bool = False,
    ) -> LlmCompletionResult:
        del reasoning_effort, include_reasoning
        if not messages:
            raise LlmServiceError("No chat messages were provided.")
        if stream:
            raise LlmServiceError(
                "Streaming chat completions are not supported yet."
            )
        body = self._chat_body(
            [
                {"role": message.role, "content": message.content}
                for message in messages
            ],
            temperature=temperature,
            max_completion_tokens=max_completion_tokens,
        )
        return self._complete(body)

    def complete(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> LlmCompletionResult:
        if not prompt.strip():
            raise LlmServiceError("Prompt is empty.")
        messages: list[ChatMessage] = []
        if system_prompt:
            messages.append(ChatMessage(role="system", content=system_prompt))
        messages.append(ChatMessage(role="user", content=prompt))
        return self.chat(messages, **kwargs)

    def complete_with_image(
        self,
        prompt: str,
        image: bytes,
        *,
        mime_type: str = "image/png",
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_completion_tokens: int | None = None,
        validate_content: Callable[[str], None] | None = None,
    ) -> LlmCompletionResult:
        return self.complete_with_images(
            prompt,
            ((image, mime_type),),
            system_prompt=system_prompt,
            temperature=temperature,
            max_completion_tokens=max_completion_tokens,
            validate_content=validate_content,
        )

    def complete_with_images(
        self,
        prompt: str,
        images: Sequence[tuple[bytes, str]],
        *,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_completion_tokens: int | None = None,
        validate_content: Callable[[str], None] | None = None,
    ) -> LlmCompletionResult:
        """Complete one prompt with multiple ordered image inputs."""

        if not prompt.strip():
            raise LlmServiceError("Prompt is empty.")
        if not images:
            raise LlmServiceError("No images were provided.")
        content: list[dict[str, Any]] = []
        for image, mime_type in images:
            if not image:
                raise LlmServiceError("Image bytes are empty.")
            normalized_mime_type = mime_type.strip().lower()
            if normalized_mime_type not in _IMAGE_MIME_TYPES:
                raise LlmServiceError(
                    f"Unsupported OpenRouter image mime type: {mime_type}"
                )
            data_url = (
                f"data:{normalized_mime_type};base64,"
                f"{base64.b64encode(image).decode('ascii')}"
            )
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": data_url},
                }
            )
        content.append({"type": "text", "text": prompt})
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": content})
        body = self._chat_body(
            messages,
            temperature=temperature,
            max_completion_tokens=max_completion_tokens,
        )
        return self._complete(body, validate_content=validate_content)

    def _complete(
        self, body: dict[str, Any], *,
        validate_content: Callable[[str], None] | None = None,
    ) -> LlmCompletionResult:
        return get_openrouter_runtime().run(
            lambda client: self._complete_async(
                client, body, validate_content=validate_content,
            ),
            self._config.timeout,
        )

    async def _complete_async(
        self, client: httpx.AsyncClient, body: dict[str, Any], *,
        validate_content: Callable[[str], None] | None = None,
    ) -> LlmCompletionResult:
        """Send one chat request, retrying it once on the fallback model.

        The primary model is always tried first. When that request raises
        (timeout, transport or HTTP error) or yields nothing usable, the very
        same request is immediately sent to the configured fallback model,
        within the original total deadline (no fresh timeout for the retry).
        When the fallback is empty too, its empty answer is returned so the
        caller keeps its own no-answer handling; when it fails as well, the
        error names both models.
        """

        primary_model = str(body.get("model") or "")
        primary_result: LlmCompletionResult | None = None
        primary_error: LlmServiceError | None = None
        try:
            primary_result = self._parse_completion(await self._post(client, body))
            if validate_content is not None:
                validate_content(primary_result.content)
        except (LlmServiceError, ValueError) as exc:
            primary_error = LlmServiceError(str(exc))
            primary_result = None
        if primary_result is not None and not _is_empty_completion(
            primary_result
        ):
            return primary_result
        fallback_model = self._fallback_model_for(primary_model)
        if fallback_model is None:
            if primary_error is not None:
                raise primary_error
            if primary_result is None:  # pragma: no cover - defensive
                raise LlmServiceError(
                    f"OpenRouter model {primary_model!r} returned nothing."
                )
            return primary_result
        if primary_error is not None:
            primary_failure = f"failed: {primary_error}"
        else:
            primary_failure = "returned an empty result"
        try:
            fallback_result = self._parse_completion(
                await self._post(client, {**body, "model": fallback_model})
            )
            if validate_content is not None:
                if _is_empty_completion(fallback_result):
                    raise LlmServiceError("Fallback OCR returned an empty or truncated result.")
                validate_content(fallback_result.content)
        except (LlmServiceError, ValueError) as exc:
            raise LlmServiceError(
                f"OpenRouter model {primary_model!r} {primary_failure} and "
                f"the fallback model {fallback_model!r} also failed: {exc}"
            ) from exc
        return _with_fallback_diagnostics(
            fallback_result,
            primary_model=primary_model,
            fallback_model=fallback_model,
            primary_failure=primary_failure,
        )

    def _fallback_model_for(self, primary_model: str) -> str | None:
        """Return the model to retry on, or None when no retry applies."""

        fallback_model = self.fallback_model
        if not fallback_model or fallback_model == primary_model.strip():
            return None
        return fallback_model

    def _chat_body(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None,
        max_completion_tokens: int | None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.resolve_model(),
            "messages": messages,
        }
        resolved_max_tokens = (
            self._config.max_tokens
            if max_completion_tokens is None
            else max_completion_tokens
        )
        if resolved_max_tokens is not None:
            body["max_tokens"] = resolved_max_tokens
        resolved_temperature = (
            self._config.temperature
            if temperature is None
            else temperature
        )
        if resolved_temperature is not None:
            body["temperature"] = resolved_temperature
        return body

    def _auth_headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._config.api_key}",
            "Content-Type": "application/json",
        }
        if self._config.http_referer:
            headers["HTTP-Referer"] = self._config.http_referer
        if self._config.app_title:
            headers["X-Title"] = self._config.app_title
        return headers

    async def _post(
        self, client: httpx.AsyncClient, body: dict[str, Any],
    ) -> dict[str, Any]:
        async def send() -> dict[str, Any]:
            try:
                response = await client.post(
                    self._config.chat_completions_url,
                    json=body,
                    headers=self._auth_headers(),
                )
            except httpx.HTTPError as exc:
                raise LlmServiceError(
                    f"OpenRouter request failed: {exc}"
                ) from exc
            self._raise_for_status(response, operation="request")
            try:
                data = response.json()
            except ValueError as exc:
                raise LlmServiceError(
                    "OpenRouter server returned invalid JSON."
                ) from exc
            if not isinstance(data, dict):
                raise LlmServiceError(
                    "OpenRouter server returned an unsupported response."
                )
            return data

        return await invoke_openrouter_http(
            send,
            max_transport_attempts=self._config.transport_max_attempts,
            step_timeout=self._config.timeout,
        )

    @staticmethod
    def _raise_for_status(response: Any, *, operation: str) -> None:
        if 200 <= response.status_code < 300:
            return
        detail = response.text.strip()[:300]
        message = (
            f"OpenRouter server {operation} returned HTTP "
            f"{response.status_code}"
        )
        if detail:
            message = f"{message}: {detail}"
        raise LlmServiceError(message)

    @staticmethod
    def _parse_completion(payload: dict[str, Any]) -> LlmCompletionResult:
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LlmServiceError(
                "OpenRouter response contained no choices."
            )
        choice = choices[0]
        if not isinstance(choice, dict):
            raise LlmServiceError(
                "OpenRouter returned an unsupported choice format."
            )
        message = choice.get("message")
        if not isinstance(message, dict):
            raise LlmServiceError(
                "OpenRouter response did not contain a message."
            )
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict)
            )
        if not isinstance(content, str):
            content = ""
        reasoning = message.get("reasoning")
        if reasoning is not None and not isinstance(reasoning, str):
            reasoning = None
        usage = payload.get("usage")
        return LlmCompletionResult(
            content=content,
            model=str(payload.get("model") or ""),
            finish_reason=str(choice.get("finish_reason") or ""),
            reasoning=reasoning,
            usage=usage if isinstance(usage, dict) else {},
            raw=payload,
        )
