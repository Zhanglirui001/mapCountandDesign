"""Anthropic Claude on Amazon Bedrock through the Converse API."""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import requests

from ...deadline import request_timeout
from ...types import LlmCompletionResult, LlmServiceError
from .step import invoke_bedrock_http


def converse_url(region: str, model_id: str) -> str:
    encoded = quote(model_id, safe="")
    return (
        f"https://bedrock-runtime.{region}.amazonaws.com"
        f"/model/{encoded}/converse"
    )


def extract_converse_text(payload: dict[str, Any]) -> str:
    output = payload.get("output")
    if not isinstance(output, dict):
        return ""
    message = output.get("message")
    if not isinstance(message, dict):
        return ""
    parts = message.get("content")
    if not isinstance(parts, list):
        return ""
    chunks: list[str] = []
    for part in parts:
        if isinstance(part, dict) and isinstance(part.get("text"), str):
            chunks.append(part["text"])
    return "".join(chunks).strip()


@dataclass(frozen=True)
class BedrockConverseConfig:
    api_key: str
    region: str
    model: str
    max_tokens: int
    timeout: float
    transport_max_attempts: int


class BedrockConverseProvider:
    """Vision + JSON prompts via Bedrock ``/converse``."""

    def __init__(self, config: BedrockConverseConfig) -> None:
        self._config = config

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
        del schema_name, detail, reasoning_effort, max_output_tokens
        if not image_jpeg:
            raise LlmServiceError("Image bytes are empty.")
        if not input_text.strip():
            raise LlmServiceError("Responses input is empty.")
        model_id = self._config.model if model is None else model
        schema_body = json_schema if json_schema is not None else {"type": "object"}
        prompt = (
            f"{input_text}\n\n"
            "Return only a JSON object matching this schema, with no Markdown fences:\n"
            f"{json.dumps(schema_body, separators=(',', ':'))}"
        )
        body: dict[str, Any] = {
            "system": [{"text": instructions}],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "image": {
                                "format": "jpeg",
                                "source": {
                                    "bytes": base64.b64encode(image_jpeg).decode("ascii"),
                                },
                            }
                        },
                        {"text": prompt},
                    ],
                }
            ],
            "inferenceConfig": {
                "maxTokens": self._config.max_tokens,
            },
        }
        def send() -> LlmCompletionResult:
            try:
                response = requests.post(
                    converse_url(self._config.region, model_id),
                    json=body,
                    headers={
                        "Authorization": f"Bearer {self._config.api_key}",
                        "Content-Type": "application/json",
                    },
                    timeout=request_timeout(self._config.timeout),
                )
            except requests.RequestException as exc:
                raise LlmServiceError(f"Bedrock Claude request failed: {exc}") from exc
            if not 200 <= response.status_code < 300:
                detail_text = response.text.strip()[:500]
                message = f"Bedrock Claude returned HTTP {response.status_code}"
                if detail_text:
                    message = f"{message}: {detail_text}"
                error = LlmServiceError(message)
                error.status_code = response.status_code
                raise error
            try:
                payload = response.json()
            except ValueError as exc:
                raise LlmServiceError("Bedrock Claude returned invalid JSON.") from exc
            if not isinstance(payload, dict):
                raise LlmServiceError("Bedrock Claude returned an unsupported response.")
            text = extract_converse_text(payload)
            if not text:
                stop = payload.get("stopReason")
                raise LlmServiceError(
                    f"{model_id} returned no text (stopReason={stop!r}). "
                    "Raise maxTokens or simplify the image."
                )
            usage = payload.get("usage")
            return LlmCompletionResult(
                content=text,
                model=model_id,
                finish_reason=str(payload.get("stopReason") or ""),
                usage=usage if isinstance(usage, dict) else {},
                raw=payload,
            )

        return invoke_bedrock_http(
            send,
            max_transport_attempts=self._config.transport_max_attempts,
        )