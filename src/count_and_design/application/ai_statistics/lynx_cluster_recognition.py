"""LYNX cluster annotation-part recognition through Bedrock OpenAI."""

from __future__ import annotations

from count_and_design.application.ai.llm.deadline import recognition_deadline

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from io import BytesIO
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

from ..ai.llm.providers.bedrock import BedrockRouterProvider
from ..ai.llm.types import LlmServiceError
from ..ai.roboflow import ImageInput
from ..config import LynxClusterConfig
from .lynx_cluster_geometry import associate_lynx_cluster_parts


PART_CLASSES = (
    "Box: small rectangular connection boxes directly targeted by annotation arrowheads, one symbol per instance even when symbols touch; do not include the solid black equipment body, bus bar, or support attached beside or below the symbol; exclude CAB pile tick marks, tracker hardware, and label outlines",
    "Label: complete electrical identification text labels visibly connected to annotation leader lines, excluding standalone labels without leader lines",
    "Arrowhead: small black arrowheads at the endpoints of annotation leader lines pointing toward connection boxes",
    "LeaderLine: thin annotation leader lines connecting electrical identification labels to arrowheads, including straight and bent lines",
)

CLASS_NAMES = tuple(item.split(":", 1)[0].strip() for item in PART_CLASSES)
_INSTRUCTIONS = (
    "You act as an instance-segmentation model. "
    "Return one outline polygon per visible instance of the requested classes. "
    "Each polygon is a flat list of absolute pixel coordinates "
    "[x1, y1, x2, y2, ...] on the uploaded image: origin at the top-left, "
    "x to the right, y down. Trace the visible silhouette tightly, including "
    "straight and bent leader lines as thin closed outlines. "
    "Each Box is only that small symbol. Touching boxes are separate polygons. "
    "Do not extend a Box into an adjacent solid black body. "
    "Do not return bounding boxes, and omit anything that is not visibly an "
    "instance of one requested class. class_name must be exactly one of the "
    "allowed names."
)

LynxClusterProgressCallback = Callable[[int, int], None]

# detail=high on terra-class vision models fits the longest side in 2048 px,
# then shrinks further until the image fits a 2,500-patch budget of 32 px
# patches. The model returns coordinates in that view.
_HIGH_DETAIL_MAX_SIDE = 2048
_HIGH_DETAIL_PATCH_BUDGET = 2500
_PATCH_SIZE = 32


def format_lynx_cluster_export(result: dict[str, Any]) -> dict[str, Any]:
    """Prepare the public JSON schema from a recognition/association result."""

    return {
        "detections": {
            name: [
                {
                    "id": detection["id"],
                    "xyxy": list(detection["xyxy"]),
                    "conf": detection["confidence"],
                }
                for detection in result["detections"][name]
            ]
            for name in ("labels", "boxes")
        },
        "relations": [
            {
                name: deepcopy(relation[name])
                for name in (
                    "label_id", "box_id", "leader_id", "arrowhead_id",
                    "status", "cost", "strategy", "geometry",
                )
            }
            for relation in result["relations"]
        ],
    }


def export_lynx_cluster_json(result: dict[str, Any], path: str | Path) -> Path:
    """Write only detections and relations as UTF-8 JSON, retaining precision."""

    payload = format_lynx_cluster_export(result)
    content = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(content + "\n", encoding="utf-8")
    return destination


def _schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["detections"],
        "properties": {
            "detections": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["class_name", "polygon"],
                    "properties": {
                        "class_name": {"type": "string", "enum": list(CLASS_NAMES)},
                        "polygon": {"type": "array", "items": {"type": "number"}},
                    },
                },
            }
        },
    }


def _class_prompt(width: int, height: int) -> str:
    lines = [
        f"Image size: {width} x {height} pixels.",
        "Segment every visible instance of these classes:",
    ]
    for item in PART_CLASSES:
        name, _, description = item.partition(":")
        lines.append(f"- {name.strip()}: {description.strip()}")
    return "\n".join(lines)


def _load_rgb(image: ImageInput) -> Image.Image:
    if isinstance(image, (bytes, bytearray)):
        handle = Image.open(BytesIO(image))
    else:
        handle = Image.open(image)
    try:
        handle.load()
        return handle.convert("RGB")
    finally:
        handle.close()


def _jpeg_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


def _patch_count(width: int, height: int) -> int:
    return math.ceil(width / _PATCH_SIZE) * math.ceil(height / _PATCH_SIZE)


def high_detail_view_size(width: int, height: int) -> tuple[int, int]:
    """Return the pixel size ``detail=high`` shows the model."""

    longest = max(width, height)
    if longest <= 0 or min(width, height) <= 0:
        raise ValueError("Image dimensions must be positive.")
    fit = min(1.0, _HIGH_DETAIL_MAX_SIDE / longest)
    fitted_width = math.floor(width * fit)
    fitted_height = math.floor(height * fit)
    if _patch_count(fitted_width, fitted_height) <= _HIGH_DETAIL_PATCH_BUDGET:
        return fitted_width, fitted_height
    shrink = math.sqrt(
        (_PATCH_SIZE ** 2 * _HIGH_DETAIL_PATCH_BUDGET)
        / (fitted_width * fitted_height)
    )
    scaled_width = fitted_width * shrink
    scaled_height = fitted_height * shrink
    adjusted = shrink * min(
        math.floor(scaled_width / _PATCH_SIZE) / (scaled_width / _PATCH_SIZE),
        math.floor(scaled_height / _PATCH_SIZE) / (scaled_height / _PATCH_SIZE),
    )
    return (
        math.floor(fitted_width * adjusted),
        math.floor(fitted_height * adjusted),
    )


def _model_view(image: Image.Image) -> tuple[Image.Image, int, int]:
    """Resize to the high-detail view when the original is larger than it."""

    width, height = image.size
    view_width, view_height = high_detail_view_size(width, height)
    if (view_width, view_height) == (width, height):
        return image, view_width, view_height
    return (
        image.resize((view_width, view_height), Image.Resampling.LANCZOS),
        view_width,
        view_height,
    )


def _scale_polygon(
    polygon: list[float],
    *,
    scale_x: float,
    scale_y: float,
) -> list[float]:
    if scale_x == 1.0 and scale_y == 1.0:
        return polygon
    return [
        value * (scale_x if index % 2 == 0 else scale_y)
        for index, value in enumerate(polygon)
    ]


def _parse_detections(text: str) -> list[dict[str, Any]]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("\n", 1)[-1]
        if "```" in stripped:
            stripped = stripped[: stripped.rfind("```")]
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise LlmServiceError("Bedrock did not return JSON detections.") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("detections"), list):
        raise LlmServiceError("Bedrock JSON is missing a detections list.")
    return [item for item in payload["detections"] if isinstance(item, dict)]


def _flat_polygon(value: Any) -> list[float]:
    if not isinstance(value, list) or not value:
        return []
    if isinstance(value[0], (int, float)):
        return [float(point) for point in value if isinstance(point, (int, float))]
    points: list[float] = []
    for point in value:
        if (
            isinstance(point, (list, tuple))
            and len(point) >= 2
            and isinstance(point[0], (int, float))
            and isinstance(point[1], (int, float))
        ):
            points.extend((float(point[0]), float(point[1])))
    return points


def _mask_from_polygon(polygon: list[float], width: int, height: int) -> np.ndarray | None:
    if len(polygon) < 4 or len(polygon) % 2:
        if len(polygon) % 2:
            polygon = polygon[:-1]
        if len(polygon) < 4:
            return None
    contour = np.round(np.asarray(polygon, dtype=np.float64).reshape(-1, 2)).astype(np.int32)
    mask = np.zeros((height, width), dtype=np.uint8)
    if len(contour) >= 3:
        cv2.fillPoly(mask, [contour], 1)
    if not np.any(mask):
        cv2.polylines(mask, [contour], isClosed=False, color=1, thickness=2)
    if not np.any(mask):
        return None
    return mask


def _prediction(class_name: str, mask: np.ndarray) -> dict[str, Any]:
    ys, xs = np.nonzero(mask)
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    encoded = mask_utils.encode(np.asfortranarray(mask))
    counts = encoded["counts"]
    if isinstance(counts, bytes):
        counts = counts.decode("ascii")
    size = encoded["size"]
    return {
        "class": class_name,
        "x": (x1 + x2) / 2.0,
        "y": (y1 + y2) / 2.0,
        "width": float(x2 - x1),
        "height": float(y2 - y1),
        "confidence": 1.0,
        "rle_mask": {"size": [int(size[0]), int(size[1])], "counts": counts},
    }


def polygons_to_model(
    detections: list[dict[str, Any]],
    *,
    width: int,
    height: int,
    coordinate_width: int | None = None,
    coordinate_height: int | None = None,
) -> tuple[dict[str, Any], int]:
    """Turn polygons into the model export ``associate_lynx_cluster_parts`` expects.

    ``width`` and ``height`` are the original image. ``coordinate_width`` and
    ``coordinate_height`` are the view the model saw. Polygons are scaled onto
    the original canvas and the masks are rasterized there.
    """

    view_width = width if coordinate_width is None else coordinate_width
    view_height = height if coordinate_height is None else coordinate_height
    if view_width <= 0 or view_height <= 0:
        raise ValueError("Coordinate dimensions must be positive.")
    scale_x = width / view_width
    scale_y = height / view_height
    predictions: list[dict[str, Any]] = []
    skipped = 0
    allowed = set(CLASS_NAMES)
    for detection in detections:
        name = str(detection.get("class_name") or detection.get("class") or "")
        name = name.split(":", 1)[0].strip()
        if name not in allowed:
            skipped += 1
            continue
        polygon = _scale_polygon(
            _flat_polygon(detection.get("polygon")),
            scale_x=scale_x,
            scale_y=scale_y,
        )
        mask = _mask_from_polygon(polygon, width, height)
        if mask is None:
            skipped += 1
            continue
        predictions.append(_prediction(name, mask))
    return {"image": {"width": width, "height": height}, "predictions": predictions}, skipped


class LynxClusterRecognizer:
    """Recognize annotation parts through Bedrock (Responses or Converse)."""

    provider_name = "bedrock"

    def __init__(
        self,
        config: LynxClusterConfig | None = None,
        *,
        provider: BedrockRouterProvider | None = None,
    ) -> None:
        self.config = config if config is not None else LynxClusterConfig.from_env()
        self._provider = (
            provider
            if provider is not None
            else BedrockRouterProvider(self.config.to_openai_config())
        )

    @classmethod
    def from_env(cls, env_path: str | Path | None = None) -> "LynxClusterRecognizer":
        return cls(LynxClusterConfig.from_env(env_path))

    def recognize(
        self,
        image: ImageInput,
        *,
        model: str | None = None,
    ) -> dict[str, Any]:
        """Return Bedrock polygons as masks, plus geometric associations.

        Images larger than the ``detail=high`` view are resized to that view
        before the request. Returned polygons are mapped back onto the original
        image, and masks are rebuilt at the original resolution. Pass
        ``model=`` to override ``LYNX_CLUSTER_MODEL`` for this call only.
        """

        with recognition_deadline(self.config.timeout):
            model_id = self.config.model if model is None else model
            rgb = _load_rgb(image)
            width, height = rgb.size
            view, view_width, view_height = _model_view(rgb)
            completion = self._provider.respond_with_image(
                _jpeg_bytes(view),
                input_text=_class_prompt(view_width, view_height),
                instructions=_INSTRUCTIONS,
                json_schema=_schema(),
                schema_name="lynx_instance_segmentation",
                model=model_id,
                detail="high",
            )
            detections = _parse_detections(completion.content)
            built, skipped_polygons = polygons_to_model(
                detections,
                width=width,
                height=height,
                coordinate_width=view_width,
                coordinate_height=view_height,
            )
            associated = associate_lynx_cluster_parts(built)
            payload = {
                **associated,
                "model": built,
                "response_model": completion.model,
                "usage": completion.usage,
                "skipped_polygons": skipped_polygons,
            }
            model_fallback = completion.raw.get("model_fallback")
            if model_fallback:
                payload["model_fallback"] = model_fallback
            bedrock = completion.raw.get("bedrock")
            if isinstance(bedrock, dict):
                payload["bedrock"] = bedrock
            return payload

    def recognize_images(
        self,
        images: Sequence[ImageInput],
        *,
        model: str | None = None,
        max_concurrent: int | None = None,
        on_progress: LynxClusterProgressCallback | None = None,
    ) -> list[dict[str, Any]]:
        """Recognize images concurrently and retain their input order."""

        workers = self.config.jobs if max_concurrent is None else max_concurrent
        if workers <= 0:
            raise LlmServiceError("LYNX cluster concurrency must be greater than zero.")
        image_list = list(images)
        if not image_list:
            return []
        results: dict[int, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=min(workers, len(image_list))) as executor:
            futures = {
                executor.submit(self.recognize, image, model=model): index
                for index, image in enumerate(image_list)
            }
            for completed, future in enumerate(as_completed(futures), start=1):
                results[futures[future]] = future.result()
                if on_progress is not None:
                    on_progress(completed, len(image_list))
        return [results[index] for index in range(len(image_list))]


def lynx_cluster_recognizer_from_env(env_path: str | Path | None = None):
    """Build the LYNX cluster recognizer selected by ``LYNX_CLUSTER_STRATEGY``."""

    from ..config import lynx_cluster_strategy_from_env

    if lynx_cluster_strategy_from_env(env_path) == "roboflow":
        from .lynx_cluster_roboflow import RoboflowLynxClusterRecognizer

        return RoboflowLynxClusterRecognizer.from_env()
    return LynxClusterRecognizer.from_env()
