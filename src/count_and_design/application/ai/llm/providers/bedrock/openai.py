"""OpenAI GPT models on Bedrock, through the Responses API.

This is the shared GPT client. It reads ``BedrockOpenAIConfig``
(``LYNX_CLUSTER_MODEL`` on Bedrock). Callers pass their own config instance
when they need per-call overrides.
"""

from __future__ import annotations

import base64
from typing import Any

import requests

from count_and_design.application.config import BedrockOpenAIConfig

from ...deadline import request_timeout
from ...types import LlmCompletionResult, LlmServiceError
from .step import invoke_bedrock_http


class BedrockOpenAIProvider:
    """Call an OpenAI GPT model hosted on Bedrock."""

    def __init__(self, config: BedrockOpenAIConfig) -> None:
        self._config = config

    @property
    def config(self) -> BedrockOpenAIConfig:
        return self._config

    def respond(
        self,
        input_text: str,
        *,
        instructions: str | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
        max_output_tokens: int | None = None,
        json_schema: dict[str, Any] | None = None,
        schema_name: str = "response",
    ) -> LlmCompletionResult:
        """Ask for a text completion, optionally constrained to a JSON schema."""

        if not input_text.strip():
            raise LlmServiceError("Responses input is empty.")
        model_id = self._config.model if model is None else model
        body = self._body(
            model_id,
            instructions=instructions,
            content=[{"type": "input_text", "text": input_text}],
            reasoning_effort=reasoning_effort,
            max_output_tokens=max_output_tokens,
            json_schema=json_schema,
            schema_name=schema_name,
        )
        return self._complete(body, model_id)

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
        """Ask for a completion that can see one JPEG, optionally as strict JSON."""

        if not image_jpeg:
            raise LlmServiceError("Image bytes are empty.")
        if not input_text.strip():
            raise LlmServiceError("Responses input is empty.")
        model_id = self._config.model if model is None else model
        body = self._body(
            model_id,
            instructions=instructions,
            content=[
                {"type": "input_text", "text": input_text},
                {
                    "type": "input_image",
                    "image_url": "data:image/jpeg;base64,"
                    + base64.b64encode(image_jpeg).decode("ascii"),
                    "detail": detail,
                },
            ],
            reasoning_effort=reasoning_effort,
            max_output_tokens=max_output_tokens,
            json_schema=json_schema,
            schema_name=schema_name,
        )
        return self._complete(body, model_id)

    def _body(
        self,
        model_id: str,
        *,
        instructions: str | None,
        content: list[dict[str, Any]],
        reasoning_effort: str | None,
        max_output_tokens: int | None,
        json_schema: dict[str, Any] | None,
        schema_name: str,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model_id,
            "store": False,
            "max_output_tokens": (
                self._config.max_tokens
                if max_output_tokens is None
                else max_output_tokens
            ),
            "reasoning": {
                "effort": (
                    self._config.reasoning
                    if reasoning_effort is None
                    else reasoning_effort
                )
            },
            "input": [{"role": "user", "content": content}],
        }
        if instructions:
            body["instructions"] = instructions
        if json_schema is not None:
            body["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": schema_name,
                    "strict": True,
                    "schema": json_schema,
                }
            }
        return body

    def _complete(self, body: dict[str, Any], model_id: str) -> LlmCompletionResult:
        payload = invoke_bedrock_http(
            lambda: self._post(body),
            max_transport_attempts=self._config.transport_max_attempts,
        )
        status = payload.get("status")
        if status not in {None, "completed"}:
            reason = payload.get("incomplete_details") or status
            raise LlmServiceError(
                f"{model_id} stopped before finishing ({reason}). "
                "Raise max_output_tokens; reasoning tokens share that budget."
            )
        return self._parse_response(payload, model_id)

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        try:
            response = requests.post(
                self._config.responses_url,
                json=body,
                headers={
                    "Authorization": f"Bearer {self._config.api_key}",
                    "Content-Type": "application/json",
                },
                timeout=request_timeout(self._config.timeout),
            )
        except requests.RequestException as exc:
            raise LlmServiceError(f"Bedrock OpenAI request failed: {exc}") from exc
        if not 200 <= response.status_code < 300:
            detail = response.text.strip()[:300]
            message = f"Bedrock OpenAI returned HTTP {response.status_code}"
            if detail:
                message = f"{message}: {detail}"
            error = LlmServiceError(message)
            error.status_code = response.status_code
            raise error
        try:
            payload = response.json()
        except ValueError as exc:
            raise LlmServiceError("Bedrock OpenAI returned invalid JSON.") from exc
        if not isinstance(payload, dict):
            raise LlmServiceError("Bedrock OpenAI returned an unsupported response.")
        return payload

    @staticmethod
    def _parse_response(payload: dict[str, Any], model_id: str) -> LlmCompletionResult:
        direct = payload.get("output_text")
        if isinstance(direct, str) and direct.strip():
            content = direct.strip()
        else:
            chunks: list[str] = []
            output = payload.get("output")
            if isinstance(output, list):
                for item in output:
                    if not isinstance(item, dict) or item.get("type") != "message":
                        continue
                    parts = item.get("content")
                    if not isinstance(parts, list):
                        continue
                    for part in parts:
                        if isinstance(part, dict) and part.get("type") in {"output_text", "text"}:
                            text = part.get("text")
                            if isinstance(text, str):
                                chunks.append(text)
            content = "".join(chunks).strip()
        if not content:
            raise LlmServiceError(f"{model_id} returned no output text.")
        usage = payload.get("usage")
        return LlmCompletionResult(
            content=content,
            model=str(payload.get("model") or model_id),
            finish_reason=str(payload.get("status") or ""),
            usage=usage if isinstance(usage, dict) else {},
            raw=payload,
        )