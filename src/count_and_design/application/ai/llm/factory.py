"""LLM provider factory driven by environment configuration."""

from __future__ import annotations

from count_and_design.application.config import (
    OpenRouterLlmConfig,
    ProviderRuntimeConfig,
    QwenLlmConfig,
    load_configuration,
)

from pathlib import Path


from .providers import (
    OpenRouterLlmProvider,
    QwenLlmProvider,
)
from .types import LlmProvider


def create_llm_provider_from_env(
    env_path: str | Path | None = None,
    *,
    provider: str | None = None,
    timeout: float | None = None,
) -> LlmProvider:
    if env_path is not None:
        load_configuration(env_path)
    selected = (provider or ProviderRuntimeConfig.from_env().llm_provider).strip().lower()
    if selected == "openrouter":
        return OpenRouterLlmProvider(OpenRouterLlmConfig.from_env(timeout=timeout))
    if selected == "qwen":
        return QwenLlmProvider(QwenLlmConfig.from_env(timeout=timeout))
    raise ValueError(
        f"Unsupported LLM provider '{selected}'. "
        "Expected 'qwen' or 'openrouter'."
    )
