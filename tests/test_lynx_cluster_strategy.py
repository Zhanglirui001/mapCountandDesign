"""LYNX cluster strategy selection without remote inference."""

from io import BytesIO
from unittest.mock import Mock

import pytest
from PIL import Image

from count_and_design.application.ai.roboflow import RoboflowServiceError
from count_and_design.application.ai_statistics.lynx_cluster_recognition import (
    PART_CLASSES,
    lynx_cluster_recognizer_from_env,
    polygons_to_model,
)
from count_and_design.application.ai_statistics.lynx_cluster_roboflow import (
    RoboflowLynxClusterRecognizer,
    build_lynx_cluster_workflow,
)
from config_fixtures import config_fixture

from count_and_design.application.config import (
    ConfigError,
    RoboflowConfig,
    lynx_cluster_jobs_from_env,
    lynx_cluster_strategy_from_env,
)


pytestmark = pytest.mark.unit


def _png() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (400, 100), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def _chain_model() -> dict:
    built, _skipped = polygons_to_model(
        [
            {"class_name": "Label", "polygon": [10, 40, 40, 40, 40, 60, 10, 60]},
            {"class_name": "LeaderLine", "polygon": [40, 50, 200, 50]},
            {"class_name": "Arrowhead", "polygon": [195, 44, 210, 50, 195, 56]},
            {"class_name": "Box", "polygon": [210, 40, 230, 40, 230, 60, 210, 60]},
        ],
        width=400,
        height=100,
    )
    return built


def test_strategy_defaults_to_bedrock(tmp_path, monkeypatch):
    """An unset strategy keeps the Bedrock recognizer."""
    monkeypatch.delenv("LYNX_CLUSTER_STRATEGY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "BEDROCK_API_KEY=bedrock-key\nLYNX_CLUSTER_REASONING=low\n",
        encoding="utf-8",
    )
    assert lynx_cluster_strategy_from_env(env_file) == "bedrock"
    recognizer = lynx_cluster_recognizer_from_env(env_file)
    assert recognizer.provider_name == "bedrock"


def test_strategy_selects_roboflow_and_its_job_count(tmp_path, monkeypatch):
    """roboflow uses the Inference client and ROBOFLOW_JOBS."""
    monkeypatch.delenv("ROBOFLOW_JOBS", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join([
            "LYNX_CLUSTER_STRATEGY=roboflow",
            "ROBOFLOW_API_URL=http://127.0.0.1:9001",
            "ROBOFLOW_BLOCK_TYPE=roboflow_core/open_ai@v7",
            "ROBOFLOW_VLM=gpt-6.1-sol",
            "ROBOFLOW_JOBS=7",
        ]),
        encoding="utf-8",
    )
    assert lynx_cluster_strategy_from_env(env_file) == "roboflow"
    assert lynx_cluster_jobs_from_env(env_file) == 7
    recognizer = lynx_cluster_recognizer_from_env(env_file)
    assert recognizer.provider_name == "roboflow"
    assert recognizer.config.vlm == "gpt-6.1-sol"
    assert recognizer.config.jobs == 7


def test_unknown_strategy_is_rejected(tmp_path):
    """Only bedrock and roboflow are accepted."""
    env_file = tmp_path / ".env"
    env_file.write_text("LYNX_CLUSTER_STRATEGY=claude\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="LYNX_CLUSTER_STRATEGY"):
        lynx_cluster_strategy_from_env(env_file)


def test_roboflow_workflow_requires_a_block_type():
    """The built-in graph cannot be sent without ROBOFLOW_BLOCK_TYPE."""
    with pytest.raises(RoboflowServiceError, match="ROBOFLOW_BLOCK_TYPE"):
        build_lynx_cluster_workflow(config_fixture(RoboflowConfig, block_type="  "))


def test_roboflow_recognition_posts_the_workflow_and_associates():
    """The restored workflow is instance segmentation and still links parts."""
    captured = {}

    def run_workflow(*, specification, images, parameters, use_cache=True):
        captured["specification"] = specification
        captured["parameters"] = parameters
        captured["images"] = images
        return [{"model": _chain_model()}]

    config = config_fixture(
        RoboflowConfig,
        base_url="http://127.0.0.1:9001",
        api_key="rf-key",
        vlm="gpt-6.1-sol",
        block_type="roboflow_core/open_ai@v7",
        max_tokens=16384,
        jobs=2,
    )
    client = Mock(config=config)
    client.run_workflow.side_effect = run_workflow
    result = RoboflowLynxClusterRecognizer(client).recognize(_png(), vlm="gpt-6-sol")
    step = captured["specification"]["steps"][0]
    assert step["type"] == "roboflow_core/open_ai@v7"
    assert step["task_type"] == "instance-segmentation"
    assert step["model_version"] == "gpt-6-sol"
    assert step["max_tokens"] == 16384
    assert captured["parameters"]["classes"] == list(PART_CLASSES)
    assert result["summary"]["matched"] == 1
    assert (result["relations"][0]["label_id"], result["relations"][0]["box_id"]) == (0, 0)
