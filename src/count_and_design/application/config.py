"""Typed application configuration. All I/O lives in env.py; defaults live in defaults.env."""
from __future__ import annotations
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import urlsplit
import os
import sys
from .env import (
    env_positive_float, env_nonnegative_float, env_probability, env_nonnegative_int,
    ConfigError, env_bool, env_float, env_float_or_none, env_int, env_integer,
    env_int_or_none, env_required, env_str, env_optional,
    env_load_report, effective_values, environment_snapshot, read_preference, write_preference,
    system_local_app_data, ensure_codex_review_skill,
)

SYSTEMONE_BACKENDS = frozenset({"local", "openrouter"})
_BEDROCK_OPENAI_REASONING = frozenset({"none", "low", "medium", "high", "xhigh", "max"})

@dataclass(frozen=True)
class EmbeddingConfig:
    """Remote embedding configuration loaded from .env/environment."""

    base_url: str
    endpoint_path: str
    models_path: str
    model: str
    timeout: float
    model_probe_timeout: float
    max_concurrency: int
    dimensions: int | None
    encoding_format: str
    system_prompt: str

    @classmethod
    def from_env(cls, env_path: str | Path | None = None, *, base_url: str | None = None) -> "EmbeddingConfig":
        if env_path is not None:
            load_configuration(env_path)
        return cls(
            base_url=base_url if base_url is not None else env_required("EMBEDDING_BASE_URL"),
            endpoint_path=env_str('EMBEDDING_ENDPOINT_PATH'),
            models_path=env_str('EMBEDDING_MODELS_PATH'),
            model=env_str('EMBEDDING_MODEL'),
            timeout=env_positive_float("AGENT1_EMBEDDING_TIMEOUT_SECONDS"),
            model_probe_timeout=env_positive_float("EMBEDDING_MODEL_PROBE_TIMEOUT"),
            max_concurrency=env_int('EMBEDDING_MAX_CONCURRENCY'),
            dimensions=env_int_or_none('EMBEDDING_DIMENSIONS'),
            encoding_format=env_str('EMBEDDING_ENCODING_FORMAT'),
            system_prompt=env_str('EMBEDDING_SYSTEM_PROMPT'),
        )

    @property
    def endpoint_url(self) -> str:
        return _join_url(self.base_url, self.endpoint_path)

    @property
    def models_url(self) -> str:
        return _join_url(self.base_url, self.models_path)

@dataclass(frozen=True)
class RoboflowConfig:
    """Roboflow transport and caller-side workflow execution configuration."""

    base_url: str
    api_key: str
    timeout: float
    vlm: str
    block_type: str
    max_tokens: int | None
    jobs: int

    @classmethod
    def from_env(cls, env_path: str | Path | None = None, *, lynx_cluster: bool = False) -> "RoboflowConfig":
        if env_path is not None:
            load_configuration(env_path)
        return cls(
            base_url=env_required('ROBOFLOW_API_URL') if lynx_cluster else env_str('ROBOFLOW_API_URL'),
            api_key=env_str('ROBOFLOW_API_KEY'),
            timeout=env_positive_float("AGENT3_CLUSTER_RECOGNITION_TIMEOUT_SECONDS" if lynx_cluster else "ROBOFLOW_WORKFLOW_TIMEOUT_SECONDS"),
            vlm=env_str('ROBOFLOW_VLM'),
            block_type=env_required('ROBOFLOW_BLOCK_TYPE') if lynx_cluster else env_str('ROBOFLOW_BLOCK_TYPE'),
            max_tokens=env_int_or_none('ROBOFLOW_MAX_TOKENS'),
            jobs=env_int('ROBOFLOW_JOBS'),
        )


_LYNX_CLUSTER_STRATEGIES = ("bedrock", "roboflow")


def lynx_cluster_strategy_from_env(env_path: str | Path | None = None) -> str:
    """Return ``bedrock`` or ``roboflow`` for LYNX cluster recognition."""

    if env_path is not None:
        load_configuration(env_path)
    strategy = env_required("LYNX_CLUSTER_STRATEGY").casefold()
    if strategy not in _LYNX_CLUSTER_STRATEGIES:
        allowed = ", ".join(_LYNX_CLUSTER_STRATEGIES)
        raise ConfigError(f"LYNX_CLUSTER_STRATEGY must be one of: {allowed}.")
    return strategy


def lynx_cluster_jobs_from_env(env_path: str | Path | None = None) -> int:
    """Region concurrency for the active LYNX cluster strategy."""

    if lynx_cluster_strategy_from_env(env_path) == "roboflow":
        return env_int("ROBOFLOW_JOBS")
    return env_int("LYNX_CLUSTER_JOBS")


@dataclass(frozen=True)
class DrawingClassificationConfig:
    """Agent1 page classification policy loaded from .env/environment."""

    min_score: float
    max_workers: int
    render_processes: int
    embedding_concurrency: int
    max_in_flight: int

    @classmethod
    def from_env(cls, env_path: str | Path | None = None) -> "DrawingClassificationConfig":
        if env_path is not None:
            load_configuration(env_path)
        return cls(
            min_score=env_probability("DRAWING_CLASSIFICATION_MIN_SCORE"),
            max_workers=env_int("AGENT1_MAX_WORKERS"),
            render_processes=env_int('AGENT1_RENDER_PROCESSES'),
            embedding_concurrency=env_int("AGENT1_EMBEDDING_CONCURRENCY") if env_optional("AGENT1_EMBEDDING_CONCURRENCY") or not env_optional("AGENT1_MAX_WORKERS") else env_int("AGENT1_MAX_WORKERS"),
            max_in_flight=env_int('AGENT1_MAX_IN_FLIGHT'),
        )

@dataclass(frozen=True)
class DeepSeekOcrConfig:
    """DeepSeek OCR service configuration."""

    base_url: str
    model: str
    prompt: str
    api_key: str
    max_tokens: int
    timeout: float

    @classmethod
    def from_env(cls, env_path: str | Path | None = None, *, base_url: str | None = None) -> "DeepSeekOcrConfig":
        if env_path is not None:
            load_configuration(env_path)
        return cls(
            base_url=base_url if base_url is not None else env_required("COUNT_AND_DESIGN_OCR_BASE_URL"),
            model=env_str('COUNT_AND_DESIGN_OCR_MODEL'),
            prompt=env_str('COUNT_AND_DESIGN_OCR_PROMPT'),
            api_key=env_str('COUNT_AND_DESIGN_OCR_API_KEY'),
            max_tokens=env_int('COUNT_AND_DESIGN_OCR_MAX_TOKENS'),
            timeout=env_positive_float("SCREENSHOT_OCR_TIMEOUT_SECONDS"),
        )

@dataclass(frozen=True)
class QwenLlmConfig:
    """Qwen LLM service configuration (OpenAI-compatible vLLM endpoint)."""

    base_url: str
    chat_completions_path: str
    responses_path: str
    models_path: str
    model: str
    api_key: str
    timeout: float | None
    model_probe_timeout: float
    max_completion_tokens: int
    temperature: float | None
    reasoning_effort: str
    include_reasoning: bool

    @classmethod
    def from_env(cls, env_path: str | Path | None = None, *, base_url: str | None = None, timeout: float | None = None) -> "QwenLlmConfig":
        if env_path is not None:
            load_configuration(env_path)
        return cls(
            base_url=base_url if base_url is not None else env_required("LLM_BASE_URL"),
            chat_completions_path=env_str('LLM_CHAT_COMPLETIONS_PATH'),
            responses_path=env_str('LLM_RESPONSES_PATH'),
            models_path=env_str('LLM_MODELS_PATH'),
            model=env_str('LLM_MODEL'),
            api_key=env_str('LLM_API_KEY'),
            timeout=timeout,
            model_probe_timeout=env_positive_float("LLM_MODEL_PROBE_TIMEOUT"),
            max_completion_tokens=env_int('LLM_MAX_COMPLETION_TOKENS'),
            temperature=env_float_or_none("LLM_TEMPERATURE"),
            reasoning_effort=env_str('LLM_REASONING_EFFORT'),
            include_reasoning=env_bool('LLM_INCLUDE_REASONING'),
        )

    @classmethod
    def for_responses_endpoint(cls, endpoint_url: str, *, model: str, api_key: str | None = None, timeout: float | None = None, max_completion_tokens: int | None = None) -> 'QwenLlmConfig':
        """Build Qwen configuration from a complete Responses API URL."""
        parsed = urlsplit(endpoint_url)
        if parsed.scheme not in {'http', 'https'} or not parsed.netloc or (not parsed.path) or parsed.query or parsed.fragment:
            raise ConfigError('Qwen Responses endpoint must be a complete HTTP(S) URL without a query or fragment.')
        return replace(cls.from_env(base_url=f'{parsed.scheme}://{parsed.netloc}'), responses_path=parsed.path, model=model, **{key: value for key, value in {'api_key': api_key, 'timeout': timeout, 'max_completion_tokens': max_completion_tokens}.items() if value is not None})

    @property
    def chat_completions_url(self) -> str:
        return _join_url(self.base_url, self.chat_completions_path)

    @property
    def responses_url(self) -> str:
        return _join_url(self.base_url, self.responses_path)

    @property
    def models_url(self) -> str:
        return _join_url(self.base_url, self.models_path)


@dataclass(frozen=True)
class BedrockOpenAIConfig:
    """OpenAI GPT models on Bedrock Responses.

Model id comes from ``LYNX_CLUSTER_MODEL``."""

    api_key: str
    model: str
    fallback_model: str
    region: str
    max_tokens: int
    reasoning: str
    timeout: float | None
    transport_max_attempts: int

    @classmethod
    def from_env(cls, env_path: str | Path | None = None, *, api_key: str | None = None, timeout: float | None = None) -> "BedrockOpenAIConfig":
        if env_path is not None:
            load_configuration(env_path)
        return cls(
            api_key=api_key if api_key is not None else env_required("BEDROCK_API_KEY"),
            model=env_str("LYNX_CLUSTER_MODEL"),
            fallback_model="",
            region=env_str('BEDROCK_REGION'),
            max_tokens=_bedrock_openai_max_tokens('BEDROCK_OPENAI_MAX_TOKENS'),
            reasoning=_bedrock_openai_reasoning('BEDROCK_OPENAI_REASONING'),
            timeout=timeout,
            transport_max_attempts=env_int("BEDROCK_TRANSPORT_MAX_ATTEMPTS"),
        )

    @property
    def responses_url(self) -> str:
        return f'https://bedrock-runtime.{self.region}.amazonaws.com/openai/v1/responses'


@dataclass(frozen=True)
class LynxClusterConfig:
    """LYNX cluster segmentation settings.

Transport settings start from ``BedrockOpenAIConfig``. ``LYNX_CLUSTER_*``
overrides the model, token cap, and reasoning for this caller only."""

    api_key: str
    model: str
    fallback_model: str
    region: str
    max_tokens: int
    reasoning: str
    timeout: float
    jobs: int
    strategy: str
    transport_max_attempts: int

    @classmethod
    def from_env(cls, env_path: str | Path | None = None, *, api_key: str | None = None) -> "LynxClusterConfig":
        shared = BedrockOpenAIConfig.from_env(env_path, api_key=api_key)
        return cls(
            api_key=shared.api_key,
            model=env_str("LYNX_CLUSTER_MODEL") or shared.model,
            fallback_model=env_str("LYNX_CLUSTER_FALLBACK_MODEL"),
            region=shared.region,
            max_tokens=_bedrock_openai_max_tokens("LYNX_CLUSTER_MAX_TOKENS") if env_str("LYNX_CLUSTER_MAX_TOKENS") else shared.max_tokens,
            reasoning=_bedrock_openai_reasoning("LYNX_CLUSTER_REASONING") if env_str("LYNX_CLUSTER_REASONING") else shared.reasoning,
            timeout=env_positive_float("AGENT3_CLUSTER_RECOGNITION_TIMEOUT_SECONDS"),
            jobs=env_int('LYNX_CLUSTER_JOBS'),
            strategy=lynx_cluster_strategy_from_env(),
            transport_max_attempts=shared.transport_max_attempts,
        )

    @staticmethod
    def jobs_from_env(env_path: str | Path | None = None) -> int:
        if env_path is not None:
            load_configuration(env_path)
        return env_int("LYNX_CLUSTER_JOBS")

    def to_openai_config(self) -> BedrockOpenAIConfig:
        """Transport settings for Bedrock cluster providers, without cluster jobs."""
        return BedrockOpenAIConfig(
            api_key=self.api_key,
            model=self.model,
            fallback_model=self.fallback_model,
            region=self.region,
            max_tokens=self.max_tokens,
            reasoning=self.reasoning,
            timeout=self.timeout,
            transport_max_attempts=self.transport_max_attempts,
        )

@dataclass(frozen=True)
class OpenRouterLlmConfig:
    """OpenRouter LLM configuration (OpenAI-compatible chat completions)."""

    api_key: str
    model: str
    fallback_model: str
    base_url: str
    chat_completions_path: str
    models_path: str
    max_tokens: int | None
    temperature: float | None
    timeout: float | None
    transport_max_attempts: int
    model_probe_timeout: float
    http_referer: str
    app_title: str

    @classmethod
    def from_env(cls, env_path: str | Path | None = None, *, api_key: str | None = None, timeout: float | None = None) -> "OpenRouterLlmConfig":
        if env_path is not None:
            load_configuration(env_path)
        return cls(
            api_key=api_key if api_key is not None else env_required("OPENROUTER_API_KEY"),
            model=env_str('OPENROUTER_MODEL'),
            fallback_model=env_str('OPENROUTER_FALLBACK_MODEL'),
            base_url=env_str('OPENROUTER_BASE_URL'),
            chat_completions_path=env_str('OPENROUTER_CHAT_COMPLETIONS_PATH'),
            models_path=env_str('OPENROUTER_MODELS_PATH'),
            max_tokens=env_int_or_none('OPENROUTER_MAX_TOKENS'),
            temperature=env_float_or_none("OPENROUTER_TEMPERATURE"),
            timeout=timeout,
            transport_max_attempts=env_int("OPENROUTER_TRANSPORT_MAX_ATTEMPTS"),
            model_probe_timeout=env_positive_float("OPENROUTER_MODEL_PROBE_TIMEOUT"),
            http_referer=env_str('OPENROUTER_HTTP_REFERER'),
            app_title=env_str('OPENROUTER_APP_TITLE'),
        )

    @property
    def chat_completions_url(self) -> str:
        return _join_url(self.base_url, self.chat_completions_path)

    @property
    def models_url(self) -> str:
        return _join_url(self.base_url, self.models_path)


@dataclass(frozen=True)
class SystemOneNodeConfig:
    """System One decision service used for Agent3 Node-name reading."""

    base_url: str
    backend: str
    endpoint_path: str
    model: str
    api_key: str
    timeout: float
    max_concurrency: int
    max_candidates: int
    no_match_label: str
    min_confidence: float
    retry_below: float

    @classmethod
    def from_env(cls, env_path: str | Path | None = None, *, base_url: str | None = None) -> "SystemOneNodeConfig":
        if env_path is not None:
            load_configuration(env_path)
        backend = _systemone_backend()
        hosted = backend == "openrouter"
        if base_url is None:
            base_url = (
                env_str("SYSTEMONE_BASE_URL") or env_required("SYSTEMONE_OPENROUTER_BASE_URL")
                if hosted else env_required("SYSTEMONE_BASE_URL")
            )
        model = env_str("SYSTEMONE_MODEL") or env_required(
            "SYSTEMONE_OPENROUTER_MODEL" if hosted else "SYSTEMONE_LOCAL_MODEL"
        )
        api_key = env_str("SYSTEMONE_API_KEY")
        if hosted and not api_key:
            api_key = env_required("OPENROUTER_API_KEY")
        return cls(
            base_url=base_url,
            backend=backend,
            endpoint_path=env_str('SYSTEMONE_ENDPOINT_PATH'),
            model=model,
            api_key=api_key,
            timeout=env_positive_float("AGENT3_NODE_NAME_TIMEOUT_SECONDS"),
            max_concurrency=cls.concurrency_from_env(),
            max_candidates=env_int('SYSTEMONE_MAX_CANDIDATES'),
            no_match_label=env_str('SYSTEMONE_NO_MATCH_LABEL'),
            min_confidence=_confidence_in_unit_interval('SYSTEMONE_NODE_MIN_CONFIDENCE', env_float('SYSTEMONE_NODE_MIN_CONFIDENCE')),
            retry_below=_confidence_in_unit_interval('SYSTEMONE_RETRY_BELOW', env_float('SYSTEMONE_RETRY_BELOW')),
        )

    @property
    def endpoint_url(self) -> str:
        return _join_url(self.base_url, self.endpoint_path)

    @classmethod
    def concurrency_from_env(cls, env_path: str | Path | None = None) -> int:
        if env_path is not None:
            load_configuration(env_path)
        backend = _systemone_backend()
        return env_int("SYSTEMONE_MAX_CONCURRENCY") if env_str("SYSTEMONE_MAX_CONCURRENCY") else env_int("SYSTEMONE_OPENROUTER_CONCURRENCY" if backend == "openrouter" else "SYSTEMONE_LOCAL_CONCURRENCY")

    @property
    def hosted(self) -> bool:
        """Whether requests carry the hosted model's image transport rules."""
        return self.backend == 'openrouter'

@dataclass(frozen=True)
class BlockDiagramTableConfig:
    """Block-diagram table recognition loaded from .env."""

    strategy: str
    bedrock_max_transport_bytes: int
    yolo_detection_confidence: float
    yolo_fallback_confidence: float
    yolo_bbox_expansion_ratio: float
    yolo_max_det: int

    @classmethod
    def from_env(cls, env_path: str | Path | None = None) -> "BlockDiagramTableConfig":
        if env_path is not None:
            load_configuration(env_path)
        yolo = YoloDetectionConfig.from_env()
        return cls(
            strategy=env_str('BLOCK_DIAGRAM_TABLE_STRATEGY'),
            bedrock_max_transport_bytes=env_int('BLOCK_DIAGRAM_TABLE_BEDROCK_MAX_TRANSPORT_BYTES'),
            yolo_detection_confidence=yolo.block_schedule_confidence,
            yolo_fallback_confidence=yolo.block_schedule_fallback_confidence,
            yolo_bbox_expansion_ratio=yolo.block_schedule_bbox_expansion_ratio,
            yolo_max_det=yolo.max_det,
        )

@dataclass(frozen=True)
class MinerUOcrConfig:
    """Built-in MinerU parsing service configuration."""

    base_url: str
    timeout: float | None
    backend: str
    effort: str
    lang_list: tuple[str, ...]

    @classmethod
    def from_env(cls, env_path: str | Path | None = None, *, base_url: str | None = None, timeout: float | None = None) -> "MinerUOcrConfig":
        if env_path is not None:
            load_configuration(env_path)
        return cls(
            base_url=base_url if base_url is not None else env_required("MINERU_BASE_URL"),
            timeout=timeout,
            backend=env_str('MINERU_BACKEND'),
            effort=env_str('MINERU_EFFORT'),
            lang_list=tuple(part.strip() for part in env_required("MINERU_LANG_LIST").split(",") if part.strip()),
        )


@dataclass(frozen=True)
class OverallSiteExtractionConfig:
    """Agent2 YOLO/MinerU table-location and vision-extraction configuration.

``strategy`` selects the table locator. ``yolo_glm`` detects with YOLO
and falls back to MinerU. ``mineru_glm`` locates with MinerU only.
Vision extraction uses OpenRouter. ``yolo_glm`` is the default."""

    strategy: str
    mineru_max_attempts: int
    mineru_retry_max_dimension: int
    bedrock_max_transport_bytes: int
    bedrock_max_tokens: int | None
    openrouter_model: str
    yolo_detection_confidence: float
    yolo_fallback_confidence: float
    yolo_weak_inv_confidence: float
    yolo_bbox_expansion_ratio: float
    yolo_max_det: int
    batch_claude_enabled: bool
    batch_claude_max_pages: int

    @classmethod
    def from_env(cls, env_path: str | Path | None = None) -> "OverallSiteExtractionConfig":
        if env_path is not None:
            load_configuration(env_path)
        yolo = YoloDetectionConfig.from_env()
        return cls(
            strategy=env_str('AGENT2_OVERALL_TABLE_STRATEGY'),
            mineru_max_attempts=env_int('AGENT2_MINERU_MAX_ATTEMPTS'),
            mineru_retry_max_dimension=env_int('AGENT2_MINERU_RETRY_MAX_DIMENSION'),
            bedrock_max_transport_bytes=env_int('AGENT2_BEDROCK_MAX_TRANSPORT_BYTES'),
            bedrock_max_tokens=env_int_or_none('AGENT2_BEDROCK_MAX_TOKENS'),
            openrouter_model=env_str("AGENT2_OVERALL_TABLE_OPENROUTER_MODEL") or env_required("OPENROUTER_MODEL"),
            yolo_detection_confidence=_confidence_in_unit_interval('AGENT2_YOLO_OVERALL_SCHEDULE_CONFIDENCE', env_float('AGENT2_YOLO_OVERALL_SCHEDULE_CONFIDENCE')),
            yolo_fallback_confidence=_confidence_in_unit_interval('AGENT2_YOLO_OVERALL_SCHEDULE_FALLBACK_CONFIDENCE', env_float('AGENT2_YOLO_OVERALL_SCHEDULE_FALLBACK_CONFIDENCE')),
            yolo_weak_inv_confidence=_confidence_in_unit_interval('AGENT2_YOLO_OVERALL_SCHEDULE_WEAK_INV_CONFIDENCE', env_float('AGENT2_YOLO_OVERALL_SCHEDULE_WEAK_INV_CONFIDENCE')),
            yolo_bbox_expansion_ratio=_confidence_in_unit_interval('AGENT2_YOLO_OVERALL_SCHEDULE_BBOX_EXPANSION_RATIO', env_float('AGENT2_YOLO_OVERALL_SCHEDULE_BBOX_EXPANSION_RATIO')),
            yolo_max_det=yolo.max_det,
            batch_claude_enabled=env_bool('AGENT2_BATCH_CLAUDE_ENABLED'),
            batch_claude_max_pages=max(2, env_int('AGENT2_BATCH_CLAUDE_MAX_PAGES')),
        )

    @property
    def uses_glm(self) -> bool:
        """Whether the configured strategy reads tables with GLM."""
        return self.strategy.casefold().endswith('_glm')

    @property
    def vision_provider(self) -> str:
        """Provider name recorded in extraction diagnostics."""
        return 'openrouter'

    @property
    def vision_provider_label(self) -> str:
        """Human-readable provider name used in errors and logs."""
        return 'GLM' if self.uses_glm else 'OpenRouter'

@dataclass(frozen=True)
class YoloDetectionConfig:
    """Agent3 local YOLO detection thresholds loaded from .env/environment."""

    tracker_confidence: float
    box_confidence: float
    matchline_confidence: float
    block_schedule_confidence: float
    block_schedule_fallback_confidence: float
    block_schedule_bbox_expansion_ratio: float
    max_det: int

    @classmethod
    def from_env(cls, env_path: str | Path | None = None) -> "YoloDetectionConfig":
        if env_path is not None:
            load_configuration(env_path)
        return cls(
            tracker_confidence=_confidence_in_unit_interval('AGENT3_YOLO_TRACKER_CONFIDENCE', env_float('AGENT3_YOLO_TRACKER_CONFIDENCE')),
            box_confidence=_confidence_in_unit_interval('AGENT3_YOLO_BOX_CONFIDENCE', env_float('AGENT3_YOLO_BOX_CONFIDENCE')),
            matchline_confidence=env_probability('AGENT3_YOLO_MATCHLINE_CONFIDENCE'),
            block_schedule_confidence=_confidence_in_unit_interval('AGENT3_YOLO_BLOCK_SCHEDULE_CONFIDENCE', env_float('AGENT3_YOLO_BLOCK_SCHEDULE_CONFIDENCE')),
            block_schedule_fallback_confidence=_confidence_in_unit_interval('AGENT3_YOLO_BLOCK_SCHEDULE_FALLBACK_CONFIDENCE', env_float('AGENT3_YOLO_BLOCK_SCHEDULE_FALLBACK_CONFIDENCE')),
            block_schedule_bbox_expansion_ratio=_confidence_in_unit_interval('AGENT3_YOLO_BLOCK_SCHEDULE_BBOX_EXPANSION_RATIO', env_float('AGENT3_YOLO_BLOCK_SCHEDULE_BBOX_EXPANSION_RATIO')),
            max_det=env_int('AGENT3_YOLO_MAX_DET'),
        )

def _bedrock_openai_reasoning(name: str) -> str:
    reasoning = env_str(name)
    if reasoning not in _BEDROCK_OPENAI_REASONING:
        allowed = ', '.join(sorted(_BEDROCK_OPENAI_REASONING))
        raise ConfigError(f'{name} must be one of: {allowed}.')
    return reasoning

def _bedrock_openai_max_tokens(name: str) -> int:
    max_tokens = env_int(name)
    if max_tokens < 16:
        raise ConfigError(f'{name} must be at least 16.')
    return max_tokens

def _confidence_in_unit_interval(name: str, value: float) -> float:
    if not 0.0 <= value <= 1.0:
        raise ConfigError(f'{name} must be between 0 and 1 inclusive, got {value}.')
    return value

def _join_url(base_url: str, path: str) -> str:
    return f"{base_url.rstrip('/')}/{path.lstrip('/')}"

def _systemone_backend() -> str:
    """Validate ``SYSTEMONE_BACKEND`` so a typo cannot silently switch hosts."""
    selected = env_str('SYSTEMONE_BACKEND').strip().lower()
    if selected not in SYSTEMONE_BACKENDS:
        raise ConfigError(f"Unsupported SYSTEMONE_BACKEND '{selected}'. Expected 'local' or 'openrouter'.")
    return selected


@dataclass(frozen=True)
class PathConfig:
    count_design_bridge_file: str
    count_design_queue_dir: str

    @classmethod
    def from_env(cls) -> "PathConfig":
        return cls(
            count_design_bridge_file=env_str("COUNT_DESIGN_BRIDGE_FILE"),
            count_design_queue_dir=env_str("COUNT_DESIGN_QUEUE_DIR"),
        )


@dataclass(frozen=True)
class UpdaterConfig:
    updater_gitlab_project_path: str
    updater_gitlab_api_base: str
    updater_gitlab_verify_ssl: bool
    updater_gitlab_token: str

    @classmethod
    def from_env(cls) -> "UpdaterConfig":
        return cls(
            updater_gitlab_project_path=env_str("UPDATER_GITLAB_PROJECT_PATH"),
            updater_gitlab_api_base=env_str("UPDATER_GITLAB_API_BASE"),
            updater_gitlab_verify_ssl=env_bool("UPDATER_GITLAB_VERIFY_SSL"),
            updater_gitlab_token=env_str("UPDATER_GITLAB_TOKEN"),
        )


@dataclass(frozen=True)
class Agent2RuntimeConfig:
    background_cpu_threads: int
    agent2_yolo_overall_schedule_weak_inv_confidence: float
    agent2_json_extraction_attempts: int
    agent2_max_inv_recovery_tables: int
    agent2_yolo_max_side: int
    background_mineru_workers: int
    agent2_io_workers: int
    agent2_prepare_workers: int
    agent2_mineru_workers: int
    agent2_stream_batch_pages: int

    @classmethod
    def from_env(cls) -> 'Agent2RuntimeConfig':
        return cls(
            background_mineru_workers=env_int('BACKGROUND_MINERU_WORKERS'),
            agent2_io_workers=env_int('AGENT2_IO_WORKERS'),
            agent2_prepare_workers=env_int('AGENT2_PREPARE_WORKERS'),
            agent2_mineru_workers=env_int('AGENT2_MINERU_WORKERS'),
            agent2_stream_batch_pages=env_int('AGENT2_STREAM_BATCH_PAGES'),
            agent2_yolo_max_side=env_int('AGENT2_YOLO_MAX_SIDE'),
            agent2_max_inv_recovery_tables=env_int('AGENT2_MAX_INV_RECOVERY_TABLES'),
            agent2_json_extraction_attempts=env_int('AGENT2_JSON_EXTRACTION_ATTEMPTS'),
            agent2_yolo_overall_schedule_weak_inv_confidence=env_float('AGENT2_YOLO_OVERALL_SCHEDULE_WEAK_INV_CONFIDENCE'),
            background_cpu_threads=env_int('BACKGROUND_CPU_THREADS'),
        )


@dataclass(frozen=True)
class Agent3RuntimeConfig:
    agent3_cab_page_workers: int
    agent3_cluster_prepare_workers: int
    agent3_lynx_local_workers: int
    agent3_lynx_branch_workers: int
    agent3_region_padding: float
    agent3_region_dpi: int
    agent3_cluster_crop_dpi: int
    agent3_lynx_crop_dpi: int
    agent3_lynx_evidence_path: str
    agent3_cluster_preview_dpi: int
    agent3_cluster_model_path: str
    agent3_scale_model_path: str
    agent3_region_threads: int
    agent3_scale_workers: int
    agent3_io_workers: int
    agent3_page_workers: int
    agent3_table_prepare_workers: int
    agent3_node_name_provider: str

    @classmethod
    def from_env(cls) -> 'Agent3RuntimeConfig':
        return cls(
            agent3_cab_page_workers=env_int("AGENT3_CAB_PAGE_WORKERS"),
            agent3_cluster_crop_dpi=env_int('AGENT3_CLUSTER_CROP_DPI'),
            agent3_lynx_crop_dpi=env_int('AGENT3_LYNX_CROP_DPI'),
            agent3_lynx_evidence_path=env_str('AGENT3_LYNX_EVIDENCE_PATH'),
            agent3_cluster_preview_dpi=env_int('AGENT3_CLUSTER_PREVIEW_DPI'),
            agent3_cluster_model_path=env_str('AGENT3_CLUSTER_MODEL_PATH'),
            agent3_scale_model_path=env_str('AGENT3_SCALE_MODEL_PATH'),
            agent3_region_threads=env_int('AGENT3_REGION_THREADS'),
            agent3_scale_workers=env_int('AGENT3_SCALE_WORKERS'),
            agent3_io_workers=env_int('AGENT3_IO_WORKERS'),
            agent3_page_workers=env_int('AGENT3_PAGE_WORKERS'),
            agent3_table_prepare_workers=env_int('AGENT3_TABLE_PREPARE_WORKERS'),
            agent3_node_name_provider=env_str('AGENT3_NODE_NAME_PROVIDER'),
            agent3_region_dpi=env_int('AGENT3_REGION_DPI'),
            agent3_region_padding=env_nonnegative_float('AGENT3_REGION_PADDING'),
            agent3_lynx_branch_workers=env_int('AGENT3_LYNX_BRANCH_WORKERS'),
            agent3_lynx_local_workers=env_int('AGENT3_LYNX_LOCAL_WORKERS'),
            agent3_cluster_prepare_workers=env_int('AGENT3_CLUSTER_PREPARE_WORKERS'),
        )



@dataclass(frozen=True)
class ProviderRuntimeConfig:
    embedding_max_concurrency: int
    agent1_embedding_timeout_seconds: float
    llm_provider: str
    openrouter_max_concurrency: int

    @classmethod
    def from_env(cls) -> 'ProviderRuntimeConfig':
        return cls(
            embedding_max_concurrency=env_int("EMBEDDING_MAX_CONCURRENCY"),
            agent1_embedding_timeout_seconds=env_positive_float("AGENT1_EMBEDDING_TIMEOUT_SECONDS"),
            llm_provider=env_str('LLM_PROVIDER'),
            openrouter_max_concurrency=env_int('OPENROUTER_MAX_CONCURRENCY'),
        )


@dataclass(frozen=True)
class YoloRuntimeConfig:
    yolo_threads_per_worker: int
    yolo_confidence: float
    yolo_tracker_nms_iou: float
    yolo_nms_iou: float
    yolo_device: str
    yolo_gpu_fallback: bool
    yolo_webgpu_adapter: str
    agent3_yolo_workers: int | None
    agent3_cpu_threads: int | None
    agent3_yolo_max_det: int
    agent3_yolo_max_side: int

    @classmethod
    def from_env(cls) -> 'YoloRuntimeConfig':
        return cls(
            yolo_device=env_str('YOLO_DEVICE'),
            yolo_gpu_fallback=env_bool('YOLO_GPU_FALLBACK'),
            yolo_webgpu_adapter=env_str('YOLO_WEBGPU_ADAPTER'),
            agent3_yolo_workers=env_int_or_none('AGENT3_YOLO_WORKERS'),
            agent3_cpu_threads=env_int_or_none('AGENT3_CPU_THREADS'),
            agent3_yolo_max_det=env_int('AGENT3_YOLO_MAX_DET'),
            agent3_yolo_max_side=env_int('AGENT3_YOLO_MAX_SIDE'),
            yolo_nms_iou=env_probability('YOLO_NMS_IOU'),
            yolo_tracker_nms_iou=env_probability('YOLO_TRACKER_NMS_IOU'),
            yolo_confidence=env_probability('YOLO_CONFIDENCE'),
            yolo_threads_per_worker=env_int('YOLO_THREADS_PER_WORKER'),
        )


@dataclass(frozen=True)
class OcrRuntimeConfig:
    count_and_design_ocr_timeout: float
    count_and_design_ocr_api_key: str
    count_and_design_ocr_max_tokens: int
    count_and_design_ocr_base_url: str
    count_and_design_ocr_model: str
    count_and_design_ocr_prompt: str

    @classmethod
    def from_env(cls) -> 'OcrRuntimeConfig':
        return cls(
            count_and_design_ocr_api_key=env_str('COUNT_AND_DESIGN_OCR_API_KEY'),
            count_and_design_ocr_max_tokens=env_int('COUNT_AND_DESIGN_OCR_MAX_TOKENS'),
            count_and_design_ocr_base_url=env_str('COUNT_AND_DESIGN_OCR_BASE_URL'),
            count_and_design_ocr_model=env_str('COUNT_AND_DESIGN_OCR_MODEL'),
            count_and_design_ocr_prompt=env_str('COUNT_AND_DESIGN_OCR_PROMPT'),
            count_and_design_ocr_timeout=env_positive_float('SCREENSHOT_OCR_TIMEOUT_SECONDS'),
        )


@dataclass(frozen=True)
class CabConfig:
    agent3_cab_memory_reserve: int
    agent3_cab_memory_per_worker: int
    agent3_cab_max_workers: int
    agent3_cab_min_workers: int
    agent3_cab_threads_per_worker: int
    agent3_cab_cpu_cap: int
    agent3_cab_cpu_reserve: int
    agent3_cab_max_tile_pixels: int
    agent3_cab_threads: int | None
    agent3_cab_workers: int | None
    agent3_cab_hull_padding_ratio: float
    agent3_cab_render_workers: int
    agent3_cab_model_path: str
    agent3_cab_tile_columns: int
    agent3_cab_tile_rows: int
    agent3_cab_dpi: int
    agent3_cab_tile_overlap: int
    agent3_cab_confidence: float
    agent3_cab_nms_iou: float
    agent3_cab_max_det: int
    agent3_cab_max_batch: int
    agent3_cab_batch_memory_ratio: float
    agent3_cab_batch_min_bytes_per_tile: int
    agent3_cab_gap_bodies: float
    agent3_cab_link_bodies: float
    agent3_cab_junction_bodies: float

    @classmethod
    def from_env(cls) -> 'CabConfig':
        return cls(
            agent3_cab_threads=env_int_or_none('AGENT3_CAB_THREADS'),
            agent3_cab_workers=env_int_or_none('AGENT3_CAB_WORKERS'),
            agent3_cab_hull_padding_ratio=env_probability('AGENT3_CAB_HULL_PADDING_RATIO'),
            agent3_cab_render_workers=env_nonnegative_int('AGENT3_CAB_RENDER_WORKERS'),
            agent3_cab_model_path=env_str('AGENT3_CAB_MODEL_PATH'),
            agent3_cab_tile_columns=env_int('AGENT3_CAB_TILE_COLUMNS'),
            agent3_cab_tile_rows=env_int('AGENT3_CAB_TILE_ROWS'),
            agent3_cab_dpi=env_int('AGENT3_CAB_DPI'),
            agent3_cab_tile_overlap=env_nonnegative_int('AGENT3_CAB_TILE_OVERLAP'),
            agent3_cab_confidence=env_probability('AGENT3_CAB_CONFIDENCE'),
            agent3_cab_nms_iou=env_probability('AGENT3_CAB_NMS_IOU'),
            agent3_cab_max_det=env_int('AGENT3_CAB_MAX_DET'),
            agent3_cab_max_batch=env_int('AGENT3_CAB_MAX_BATCH'),
            agent3_cab_batch_memory_ratio=env_probability('AGENT3_CAB_BATCH_MEMORY_RATIO'),
            agent3_cab_batch_min_bytes_per_tile=env_int('AGENT3_CAB_BATCH_MIN_BYTES_PER_TILE'),
            agent3_cab_gap_bodies=env_nonnegative_float('AGENT3_CAB_GAP_BODIES'),
            agent3_cab_link_bodies=env_nonnegative_float('AGENT3_CAB_LINK_BODIES'),
            agent3_cab_junction_bodies=env_nonnegative_float('AGENT3_CAB_JUNCTION_BODIES'),
            agent3_cab_max_tile_pixels=env_int('AGENT3_CAB_MAX_TILE_PIXELS'),
            agent3_cab_cpu_reserve=env_int('AGENT3_CAB_CPU_RESERVE'),
            agent3_cab_cpu_cap=env_int('AGENT3_CAB_CPU_CAP'),
            agent3_cab_threads_per_worker=env_int('AGENT3_CAB_THREADS_PER_WORKER'),
            agent3_cab_min_workers=env_int('AGENT3_CAB_MIN_WORKERS'),
            agent3_cab_max_workers=env_int('AGENT3_CAB_MAX_WORKERS'),
            agent3_cab_memory_per_worker=env_int('AGENT3_CAB_MEMORY_PER_WORKER'),
            agent3_cab_memory_reserve=env_int('AGENT3_CAB_MEMORY_RESERVE'),
        )


def load_configuration(env_path: str | Path | None = None) -> Path | None:
    from . import env
    return env.load_env_file() if env_path is None else env.load_env_file(env_path)


def preparation_settings(kind: str) -> dict[str, str]:
    prefixes = ("AGENT3_", "BLOCK_DIAGRAM_TABLE_", "MINERU_") if kind == "array" else ("AGENT2_", "MINERU_")
    return {key: value for key, value in effective_values().items()
            if key.startswith(prefixes) and key not in {"AGENT3_CPU_THREADS", "AGENT3_YOLO_WORKERS"}}


def child_process_environment(source_root: Path) -> dict[str, str]:
    result = environment_snapshot()
    if getattr(sys, "frozen", False):
        result["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
    else:
        result["PYTHONPATH"] = str(source_root) + os.pathsep + result.get("PYTHONPATH", "")
    return result


def local_app_data() -> Path:
    return Path(system_local_app_data() or Path.home() / ".local" / "share")


def configured_project_root() -> Path:
    return Path(env_str("COUNT_DESIGN_PROJECT_ROOT") or (Path(sys.executable).parent if getattr(sys, "frozen", False) else Path.cwd())).resolve()


@dataclass(frozen=True)
class ProjectHistoryConfig:
    directory: Path
    db_timeout_seconds: float

    @classmethod
    def from_env(cls):
        return cls(
            directory=Path(env_str("COUNT_DESIGN_HISTORY_DIR") or local_app_data() / "CountAndDesign" / "projects"),
            db_timeout_seconds=env_positive_float("PROJECT_HISTORY_DB_TIMEOUT_SECONDS"),
        )


def pipeline_log_directory(parent_log: str | None) -> Path:
    configured = env_str("COUNT_DESIGN_PIPELINE_LOG_DIR")
    if configured:
        return Path(configured)
    if parent_log:
        return Path(parent_log).parent
    return Path(system_local_app_data() or Path.home()) / "CountAndDesign" / "logs"


def get_update_channel() -> str:
    configured = env_required("UPDATER_CHANNEL")
    if configured not in {"stable", "preview"}:
        raise ConfigError("UPDATER_CHANNEL must be stable or preview")
    value = read_preference("updater", "update_channel", configured)
    return value if value in {"stable", "preview"} else configured


def set_update_channel(channel: str) -> None:
    if channel not in {"stable", "preview"}:
        raise ConfigError(f"Invalid channel: {channel}")
    write_preference("updater", "update_channel", channel)


def is_auto_check_enabled() -> bool:
    value = read_preference("updater", "auto_check_enabled", env_bool("UPDATER_AUTO_CHECK"))
    return value.lower() == "true" if isinstance(value, str) else bool(value)


def set_auto_check_enabled(enabled: bool) -> None:
    write_preference("updater", "auto_check_enabled", bool(enabled))


def get_skipped_version() -> str:
    return read_preference("updater", "skipped_version", env_str("UPDATER_SKIPPED_VERSION")) or ""


def set_skipped_version(version: str) -> None:
    write_preference("updater", "skipped_version", version)


@dataclass(frozen=True)
class RenderConfig:
    classification_white_threshold: int
    review_evidence_max_size: int
    agent3_render_max_side: int
    agent3_tracker_render_max_side: int
    render_classification_height: int
    render_classification_width: int
    render_page_height: int
    render_page_width: int
    render_thumbnail_width: int

    @classmethod
    def from_env(cls):
        return cls(
            classification_white_threshold=_bounded_int("CLASSIFICATION_WHITE_THRESHOLD", 1, 255),
            review_evidence_max_size=_bounded_int("REVIEW_EVIDENCE_MAX_SIZE", 256, 2400),
            render_thumbnail_width=env_int('RENDER_THUMBNAIL_WIDTH'),
            render_page_width=env_int('RENDER_PAGE_WIDTH'),
            render_page_height=env_int('RENDER_PAGE_HEIGHT'),
            render_classification_width=env_int('RENDER_CLASSIFICATION_WIDTH'),
            render_classification_height=env_int('RENDER_CLASSIFICATION_HEIGHT'),
            agent3_render_max_side=env_int('AGENT3_RENDER_MAX_SIDE'),
            agent3_tracker_render_max_side=env_int("AGENT3_TRACKER_RENDER_MAX_SIDE"),
        )



@dataclass(frozen=True)
class ExecutionConfig:
    process_task_poll_interval_seconds: float
    process_task_terminate_timeout_seconds: float
    process_task_kill_timeout_seconds: float
    agent3_process_poll_interval_seconds: float
    agent1_poll_interval_seconds: float
    provider_transport_shutdown_timeout_seconds: float
    preprocessing_shutdown_timeout_seconds: float
    data_fill_shutdown_timeout_ms: int
    agent3_process_terminate_timeout_seconds: float
    agent3_process_kill_timeout_seconds: float
    agent2_cancel_poll_interval_seconds: float
    agent2_prepare_poll_interval_seconds: float
    data_fill_solver_timeout_seconds: float
    ai_shutdown_timeout_ms: int
    voltage_shutdown_timeout_ms: int
    status_notice_duration_ms: int
    bridge_call_timeout_seconds: float
    bridge_probe_timeout_seconds: float
    bridge_start_timeout: float
    bridge_max_request_bytes: int
    bridge_queue_size: int
    pipeline_log_backup_count: int
    pipeline_log_max_bytes: int
    log_backup_count: int
    log_max_bytes: int
    queue_write_timeout: float
    updater_download_timeout: float
    updater_api_timeout: float
    updater_head_timeout: float
    queue_poll_timeout: float

    @classmethod
    def from_env(cls):
        return cls(
            provider_transport_shutdown_timeout_seconds=env_positive_float("PROVIDER_TRANSPORT_SHUTDOWN_TIMEOUT_SECONDS"),
            preprocessing_shutdown_timeout_seconds=env_positive_float("PREPROCESSING_SHUTDOWN_TIMEOUT_SECONDS"),
            data_fill_shutdown_timeout_ms=env_int("DATA_FILL_SHUTDOWN_TIMEOUT_MS"),
            agent3_process_terminate_timeout_seconds=env_positive_float("AGENT3_PROCESS_TERMINATE_TIMEOUT_SECONDS"),
            agent3_process_kill_timeout_seconds=env_positive_float("AGENT3_PROCESS_KILL_TIMEOUT_SECONDS"),
            agent2_cancel_poll_interval_seconds=env_positive_float("AGENT2_CANCEL_POLL_INTERVAL_SECONDS"),
            agent1_poll_interval_seconds=env_positive_float("AGENT1_POLL_INTERVAL_SECONDS"),
            process_task_poll_interval_seconds=env_positive_float("PROCESS_TASK_POLL_INTERVAL_SECONDS"),
            process_task_terminate_timeout_seconds=env_positive_float("PROCESS_TASK_TERMINATE_TIMEOUT_SECONDS"),
            process_task_kill_timeout_seconds=env_positive_float("PROCESS_TASK_KILL_TIMEOUT_SECONDS"),
            agent3_process_poll_interval_seconds=env_positive_float("AGENT3_PROCESS_POLL_INTERVAL_SECONDS"),
            agent2_prepare_poll_interval_seconds=env_positive_float("AGENT2_PREPARE_POLL_INTERVAL_SECONDS"),
            data_fill_solver_timeout_seconds=env_positive_float("DATA_FILL_SOLVER_TIMEOUT_SECONDS"),
            ai_shutdown_timeout_ms=env_int("AI_SHUTDOWN_TIMEOUT_MS"),
            voltage_shutdown_timeout_ms=env_int("VOLTAGE_SHUTDOWN_TIMEOUT_MS"),
            status_notice_duration_ms=env_int("STATUS_NOTICE_DURATION_MS"),
            bridge_call_timeout_seconds=env_positive_float("BRIDGE_CALL_TIMEOUT_SECONDS"),
            bridge_probe_timeout_seconds=env_positive_float("BRIDGE_PROBE_TIMEOUT_SECONDS"),
            queue_poll_timeout=env_positive_float('QUEUE_POLL_TIMEOUT'),
            updater_head_timeout=env_positive_float('UPDATER_HEAD_TIMEOUT'),
            updater_api_timeout=env_positive_float('UPDATER_API_TIMEOUT'),
            updater_download_timeout=env_positive_float('UPDATER_DOWNLOAD_TIMEOUT'),
            queue_write_timeout=env_positive_float('QUEUE_WRITE_TIMEOUT'),
            log_max_bytes=env_int('LOG_MAX_BYTES'),
            log_backup_count=env_int('LOG_BACKUP_COUNT'),
            pipeline_log_max_bytes=env_int('PIPELINE_LOG_MAX_BYTES'),
            pipeline_log_backup_count=env_int('PIPELINE_LOG_BACKUP_COUNT'),
            bridge_queue_size=env_int('BRIDGE_QUEUE_SIZE'),
            bridge_max_request_bytes=env_int('BRIDGE_MAX_REQUEST_BYTES'),
            bridge_start_timeout=env_positive_float('BRIDGE_START_TIMEOUT'),
        )




@dataclass(frozen=True)
class YoloModelConfig:
    path: str | Path
    labels: dict[int, str]
    confidence: float
    iou: float | None
    max_det: int
    device: str | None
    use_onnxruntime: bool

    @classmethod
    def from_env(cls, path: str | Path, *, labels=None, confidence=None, iou=None,
                 max_det=None, device=None, use_onnxruntime=None):
        return cls(path=path, labels=dict(labels or {}),
                   confidence=env_probability("YOLO_CONFIDENCE") if confidence is None else confidence,
                   iou=iou, max_det=env_int("AGENT3_YOLO_MAX_DET") if max_det is None else max_det,
                   device=device, use_onnxruntime=env_bool("YOLO_USE_ONNXRUNTIME") if use_onnxruntime is None else use_onnxruntime)


@dataclass(frozen=True)
class GeometryConfig:
    classification_review_margin: float
    agent2_inv_recovery_iou: float
    agent3_box_network_radius: float
    agent3_node_row_pitch_tolerance: float
    agent3_tracker_length_tolerance: float
    agent3_overlap_issue_iou: float
    agent3_cab_angle_tolerance_deg: float

    @classmethod
    def from_env(cls):
        return cls(
            classification_review_margin=env_probability("CLASSIFICATION_REVIEW_MARGIN"),
            agent3_cab_angle_tolerance_deg=env_nonnegative_float('AGENT3_CAB_ANGLE_TOLERANCE_DEG'),
            agent3_overlap_issue_iou=env_probability('AGENT3_OVERLAP_ISSUE_IOU'),
            agent3_tracker_length_tolerance=env_nonnegative_float('AGENT3_TRACKER_LENGTH_TOLERANCE'),
            agent3_node_row_pitch_tolerance=env_nonnegative_float('AGENT3_NODE_ROW_PITCH_TOLERANCE'),
            agent3_box_network_radius=env_nonnegative_float('AGENT3_BOX_NETWORK_RADIUS'),
            agent2_inv_recovery_iou=env_probability('AGENT2_INV_RECOVERY_IOU'),
        )



@dataclass(frozen=True)
class RecognitionTimeouts:
    """One budget per recognition step, including admission and retries."""

    agent2_table_location: float
    agent2_table_extraction: float
    agent3_table_location: float
    agent3_table_extraction: float
    agent3_node_name: float
    agent3_label_ocr: float
    agent3_scale_ocr: float
    cli_yolo_probe: float

    @classmethod
    def from_env(cls) -> "RecognitionTimeouts":
        return cls(
            agent2_table_location=env_positive_float("AGENT2_TABLE_LOCATION_TIMEOUT_SECONDS"),
            agent2_table_extraction=env_positive_float("AGENT2_TABLE_EXTRACTION_TIMEOUT_SECONDS"),
            agent3_table_location=env_positive_float("AGENT3_TABLE_LOCATION_TIMEOUT_SECONDS"),
            agent3_table_extraction=env_positive_float("AGENT3_TABLE_EXTRACTION_TIMEOUT_SECONDS"),
            agent3_node_name=env_positive_float("AGENT3_NODE_NAME_TIMEOUT_SECONDS"),
            agent3_label_ocr=env_positive_float("AGENT3_LABEL_OCR_TIMEOUT_SECONDS"),
            agent3_scale_ocr=env_positive_float("AGENT3_SCALE_OCR_TIMEOUT_SECONDS"),
            cli_yolo_probe=env_positive_float("CLI_YOLO_PROBE_TIMEOUT_SECONDS"),
        )


def _bounded_int(name: str, minimum: int, maximum: int) -> int:
    value = env_int(name)
    if not minimum <= value <= maximum:
        raise ConfigError(f"{name} must be between {minimum} and {maximum}.")
    return value
