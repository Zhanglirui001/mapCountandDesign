"""LYNX cluster annotation-part recognition through Roboflow workflows."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from ..ai.roboflow import ImageInput, RoboflowClient, RoboflowServiceError
from ..config import RoboflowConfig
from .lynx_cluster_geometry import associate_lynx_cluster_parts
from .lynx_cluster_recognition import (
    PART_CLASSES,
    LynxClusterProgressCallback,
)


LYNX_TASK_TYPE = "instance-segmentation"
LYNX_MODEL_API_KEY = "rf_key:account"


def build_lynx_cluster_workflow(
    config: RoboflowConfig,
    *,
    vlm: str | None = None,
) -> dict[str, Any]:
    """Build the annotation segmentation graph without image-specific data."""

    resolved_block = config.block_type.strip()
    if not resolved_block:
        raise RoboflowServiceError(
            "Configure ROBOFLOW_BLOCK_TYPE before running the built-in "
            "LYNX cluster workflow."
        )
    resolved_vlm = config.vlm if vlm is None else vlm
    model: dict[str, Any] = {
        "type": resolved_block,
        "name": "model",
        "images": "$inputs.image",
        "classes": "$inputs.classes",
        "task_type": LYNX_TASK_TYPE,
        "model_version": resolved_vlm,
        "api_key": LYNX_MODEL_API_KEY,
    }
    if config.max_tokens is not None and config.max_tokens > 0:
        model["max_tokens"] = config.max_tokens
    return {
        "version": "1.0",
        "inputs": [
            {"type": "InferenceImage", "name": "image"},
            {"type": "WorkflowParameter", "name": "classes"},
        ],
        "steps": [model],
        "outputs": [
            {
                "type": "JsonField",
                "name": "model",
                "coordinates_system": "own",
                "selector": "$steps.model.predictions",
            },
        ],
    }


class RoboflowLynxClusterRecognizer:
    """Recognize annotation parts with a Roboflow instance-segmentation workflow."""

    provider_name = "roboflow"

    def __init__(self, client: RoboflowClient | None = None) -> None:
        self._client = client if client is not None else RoboflowClient(RoboflowConfig.from_env(lynx_cluster=True))

    @classmethod
    def from_env(cls, env_path: str | Path | None = None) -> "RoboflowLynxClusterRecognizer":
        return cls(RoboflowClient(RoboflowConfig.from_env(env_path, lynx_cluster=True)))

    @property
    def config(self) -> RoboflowConfig:
        return self._client.config

    def recognize(
        self,
        image: ImageInput,
        *,
        vlm: str | None = None,
    ) -> dict[str, Any]:
        """Return workflow output plus geometric associations.

        Images are sent at their original size. Output coordinates follow the
        workflow model image. Pass ``vlm=`` to override ``ROBOFLOW_VLM`` for
        this call only.
        """

        specification = build_lynx_cluster_workflow(self.config, vlm=vlm)
        outputs = self._client.run_workflow(
            specification=specification,
            images={"image": image},
            parameters={"classes": list(PART_CLASSES)},
        )
        if len(outputs) != 1:
            raise RoboflowServiceError(
                "LYNX cluster recognition requires exactly one image output."
            )
        output = outputs[0]
        model = output.get("model")
        if not isinstance(model, dict):
            raise RoboflowServiceError("LYNX cluster output is missing model.")
        dimensions = model.get("image")
        if (
            not isinstance(dimensions, dict)
            or "width" not in dimensions
            or "height" not in dimensions
            or not isinstance(model.get("predictions"), list)
        ):
            raise RoboflowServiceError(
                "LYNX cluster model must contain image width/height and predictions."
            )
        return {**output, **associate_lynx_cluster_parts(model)}

    def recognize_images(
        self,
        images: Sequence[ImageInput],
        *,
        vlm: str | None = None,
        max_concurrent: int | None = None,
        on_progress: LynxClusterProgressCallback | None = None,
    ) -> list[dict[str, Any]]:
        """Recognize images concurrently and retain their input order."""

        workers = self.config.jobs if max_concurrent is None else max_concurrent
        if workers <= 0:
            raise RoboflowServiceError("LYNX cluster concurrency must be greater than zero.")
        image_list = list(images)
        if not image_list:
            return []
        results: dict[int, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=min(workers, len(image_list))) as executor:
            futures = {
                executor.submit(self.recognize, image, vlm=vlm): index
                for index, image in enumerate(image_list)
            }
            for completed, future in enumerate(as_completed(futures), start=1):
                results[futures[future]] = future.result()
                if on_progress is not None:
                    on_progress(completed, len(image_list))
        return [results[index] for index in range(len(image_list))]
