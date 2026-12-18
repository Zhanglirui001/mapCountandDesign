"""Roboflow Inference workflow client backed by the shared HTTP dependency."""

from __future__ import annotations

import base64
import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import atexit
from threading import Lock
import httpx

from count_and_design.application.config import RoboflowConfig

from .types import ImageInput, RoboflowServiceError
from ..llm.providers.openrouter_runtime import OpenRouterRuntime
from ..llm.types import LlmServiceError

_runtime = None
_runtime_lock = Lock()


def _transport(jobs):
    global _runtime
    with _runtime_lock:
        if _runtime is None:
            _runtime = OpenRouterRuntime(jobs, name="roboflow")
            atexit.register(_runtime.close)
        return _runtime


class RoboflowClient:
    """Run inline workflow specifications on a local or hosted Inference server."""

    def __init__(self, config: RoboflowConfig | None = None) -> None:
        self._config = config or RoboflowConfig.from_env()
        self._failure_lock = Lock()
        self._access_failure = None

    @classmethod
    def from_env(cls, env_path: str | Path | None = None) -> "RoboflowClient":
        return cls(RoboflowConfig.from_env(env_path))

    @property
    def config(self) -> RoboflowConfig:
        return self._config

    def diagnostics(self):
        return {"base_url": self._config.base_url, "vlm": self._config.vlm,
                "block_type": self._config.block_type, "jobs": self._config.jobs,
                "execution_timeout_seconds": self._config.timeout,
                "api_key_fingerprint": hashlib.sha256(self._config.api_key.encode()).hexdigest()[:12]
                if self._config.api_key else "missing"}

    def _check_access(self):
        with self._failure_lock:
            failure = self._access_failure
        if failure is not None:
            raise RoboflowServiceError(
                f"Roboflow skipped after earlier HTTP {failure.status_code} access rejection: {failure}",
                status_code=failure.status_code, error_type="access_rejected_cached",
                diagnostics=self.diagnostics())

    def run_workflow(
        self,
        *,
        specification: dict[str, Any],
        images: Mapping[str, ImageInput] | None = None,
        parameters: Mapping[str, Any] | None = None,
        use_cache: bool = True,
    ) -> list[dict[str, Any]]:
        """Run one inline workflow specification.

        Images accept local paths, HTTP(S) URLs, or bytes. Output objects
        retain the server's JSON representation, including encoded masks and
        visualizations. No resizing, result selection, or business parsing
        is performed here.
        """

        if not isinstance(specification, dict) or not specification:
            raise RoboflowServiceError("Workflow specification must be a non-empty object.")
        self._check_access()

        inputs = dict(parameters or {})
        for name, image in (images or {}).items():
            if name in inputs:
                raise RoboflowServiceError(f"Duplicate workflow input: {name}")
            inputs[name] = _image_input(image)
        payload: dict[str, Any] = {
            "inputs": inputs,
            "use_cache": use_cache,
            "specification": specification,
        }
        headers = {"Content-Type": "application/json"}
        if self._config.api_key:
            # Both channels support older local servers as well as hosted API.
            payload["api_key"] = self._config.api_key
            headers["Authorization"] = f"Bearer {self._config.api_key}"
        try:
            async def post(client):
                # Recheck after quota admission: waiting requests must not incur
                # another paid request after an earlier access denial.
                self._check_access()
                response = await client.post(
                    f"{self._config.base_url.rstrip('/')}/workflows/run",
                    json=payload, headers=headers,
                    timeout=None)
                if not 200 <= response.status_code < 300:
                    detail = self._redact(response.text.strip())[:2000]
                    error = RoboflowServiceError(
                        f"Roboflow server returned HTTP {response.status_code}: {detail}",
                        status_code=response.status_code,
                        error_type="access_rejected" if response.status_code in {401, 402, 403} else "http",
                        diagnostics=self.diagnostics())
                    if response.status_code in {401, 402, 403}:
                        with self._failure_lock:
                            self._access_failure = error
                    raise error
                return response
            response = _transport(self._config.jobs).run(
                post, self._config.timeout)
        except (httpx.HTTPError, LlmServiceError) as exc:
            raise RoboflowServiceError(
                f"Roboflow workflow request failed: {self._redact(str(exc))}",
                error_type="timeout" if "timeout" in str(exc).lower() or "timed out" in str(exc).lower() else "transport",
                diagnostics=self.diagnostics(),
            ) from exc
        try:
            data = response.json()
        except ValueError as exc:
            raise RoboflowServiceError("Roboflow server returned invalid JSON.") from exc
        outputs = data.get("outputs") if isinstance(data, dict) else None
        if not isinstance(outputs, list) or any(
            not isinstance(output, dict) for output in outputs
        ):
            raise RoboflowServiceError(
                "Roboflow response must contain an outputs list of objects."
            )
        return outputs

    def _redact(self, message: str) -> str:
        key = self._config.api_key
        return message.replace(key, "***") if key else message


def _image_input(image: ImageInput) -> dict[str, str]:
    if isinstance(image, str) and image.startswith(("http://", "https://")):
        return {"type": "url", "value": image}
    if isinstance(image, bytes):
        data = image
    else:
        path = Path(image).expanduser()
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise RoboflowServiceError(f"Could not read image file: {path}") from exc
    if not data:
        raise RoboflowServiceError("Image input is empty.")
    return {"type": "base64", "value": base64.b64encode(data).decode("ascii")}
