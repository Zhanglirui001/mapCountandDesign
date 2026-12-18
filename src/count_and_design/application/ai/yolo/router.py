"""Model routing, default configuration, and compatibility helpers."""

from __future__ import annotations

from count_and_design.application.config import (
    YoloRuntimeConfig,
)


import json
import os
from collections.abc import Mapping
from pathlib import Path
from threading import BoundedSemaphore, RLock
from typing import Any

from PIL import Image

from ..types import DetectionResult
from .result import detection_result_to_dict
from .runtime import BOX_MODEL_FILENAME, BOX_MODEL_TYPE, MATCHLINE_MODEL_FILENAME, MATCHLINE_MODEL_TYPE, resolve_max_det, TRACKER_MODEL_FILENAME, TRACKER_MODEL_TYPE, ImageSource, OnnxRuntimeYoloDetector, UltralyticsYoloDetector, YoloDetectorError, YoloModelConfig, YoloModelType, bundled_yolo_model_dir, resolve_yolo_model_path


class YoloDetectorRouter:
    """Select and cache a YOLO detector by business model type."""

    def __init__(self, configs: Mapping[YoloModelType, YoloModelConfig]) -> None:
        if not configs:
            raise YoloDetectorError("At least one YOLO model config is required.")
        self._configs = {
            str(model_type): config
            for model_type, config in configs.items()
        }
        self._detectors: dict[str, Any] = {}
        self._lock = RLock()
        self._inference_slots = BoundedSemaphore(1)
        self._parallelism = (1, max(1, os.cpu_count() or 1))

    @property
    def model_types(self) -> tuple[str, ...]:
        return tuple(sorted(self._configs))

    def detect(
        self,
        model_type: YoloModelType,
        image: ImageSource,
        *,
        confidence: float | None = None,
        opencv_letterbox: bool = False,
    ) -> list[DetectionResult]:
        with self._inference_slots:
            detector = self._detector_for(model_type)
            if opencv_letterbox and isinstance(detector, OnnxRuntimeYoloDetector):
                return detector.detect(image, confidence=confidence, opencv_letterbox=True)
            return detector.detect(image, confidence=confidence)

    def configure_parallelism(self, page_count: int, *, cpu_threads: int | None = None) -> tuple[int, int]:
        """Size ONNX pools from page count and the logical CPU budget."""


        _yolo_runtime_config = YoloRuntimeConfig.from_env()
        cpu_count = min(max(1, os.cpu_count() or 1), (cpu_threads if cpu_threads is not None else (_yolo_runtime_config.agent3_cpu_threads or os.cpu_count() or 1)))
        configured = _yolo_runtime_config.agent3_yolo_workers
        desired = configured if configured is not None and configured > 0 else max(
            1, cpu_count // _yolo_runtime_config.yolo_threads_per_worker
        )
        workers = min(max(1, page_count), cpu_count, desired)
        intra_op_threads = max(1, cpu_count // workers)
        with self._lock:
            if self._parallelism == (workers, intra_op_threads):
                return self._parallelism
            self._parallelism = (workers, intra_op_threads)
            self._inference_slots = BoundedSemaphore(workers)
            for detector in self._detectors.values():
                configure = getattr(detector, "configure_parallelism", None)
                if callable(configure):
                    configure(workers, intra_op_threads)
        return self._parallelism

    def warmup(self) -> None:
        """Load every routed model and absorb first-inference cold-start."""

        for key in sorted(self._configs):
            self._detector_for(key).warmup()

    def model_path_for(self, model_type: YoloModelType) -> Path:
        return Path(self._config_for(model_type).path).expanduser()

    def _detector_for(
        self,
        model_type: YoloModelType,
    ) -> Any:
        key = str(model_type)
        with self._lock:
            if key not in self._detectors:
                config = self._config_for(key)
                model_path = Path(config.path).expanduser()
                if (
                    config.use_onnxruntime
                    and model_path.suffix.casefold() == ".onnx"
                ):
                    detector = OnnxRuntimeYoloDetector(
                        model_path,
                        labels=config.labels,
                        confidence=config.confidence,
                        iou=config.iou,
                        max_det=config.max_det,
                        source=f"onnxruntime:{key}",
                        device=config.device,
                    )
                    detector.configure_parallelism(*self._parallelism)
                else:
                    detector = UltralyticsYoloDetector(
                        config.path,
                        labels=config.labels,
                        confidence=config.confidence,
                        iou=config.iou,
                        max_det=config.max_det,
                        device=config.device,
                        source=f"ultralytics:{key}",
                    )
                self._detectors[key] = detector
            return self._detectors[key]

    def _config_for(self, model_type: YoloModelType) -> YoloModelConfig:
        key = str(model_type)
        try:
            return self._configs[key]
        except KeyError as exc:
            expected = ", ".join(self.model_types)
            raise YoloDetectorError(
                f"Unknown YOLO model type: {key}. Expected one of: {expected}"
            ) from exc


def detect_with_yolo(
    model_path: str | Path,
    image: ImageSource,
    *,
    labels: Mapping[int, str] | None = None,
    confidence: float | None = None,
    iou: float | None = None,
    max_det: int | None = None,
    device: str | None = None,
) -> list[DetectionResult]:
    """Compatibility helper for one detection with an explicit model."""

    confidence = YoloRuntimeConfig.from_env().yolo_confidence if confidence is None else confidence
    detector_type = (
        OnnxRuntimeYoloDetector
        if Path(model_path).suffix.casefold() == ".onnx"
        else UltralyticsYoloDetector
    )
    return detector_type(
        model_path,
        labels=labels,
        confidence=confidence,
        iou=iou,
        max_det=max_det,
        device=device,
    ).detect(image)


def detect_yolo(
    model_type: YoloModelType,
    image: ImageSource,
    *,
    confidence: float | None = None,
    iou: float | None = None,
    max_det: int | None = None,
    device: str | None = None,
    model_dir: str | Path | None = None,
) -> list[DetectionResult]:
    """Compatibility helper using a bundled YOLO model."""

    confidence = YoloRuntimeConfig.from_env().yolo_confidence if confidence is None else confidence
    router = create_yolo_router(
        model_dir,
        confidence=confidence,
        iou=iou,
        max_det=max_det,
        device=device,
    )
    return router.detect(model_type, image)


def detect_yolo_to_json(
    model_type: YoloModelType,
    image: ImageSource,
    output_path: str | Path,
    *,
    confidence: float | None = None,
    iou: float | None = None,
    max_det: int | None = None,
    device: str | None = None,
    model_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compatibility helper that writes one detection result as JSON."""

    confidence = YoloRuntimeConfig.from_env().yolo_confidence if confidence is None else confidence
    router = create_yolo_router(
        model_dir,
        confidence=confidence,
        iou=iou,
        max_det=max_det,
        device=device,
    )
    detections = router.detect(model_type, image)
    image_text = _image_text(image)
    payload = {
        "model_type": str(model_type),
        "model_path": str(router.model_path_for(model_type)),
        "image": image_text,
        "confidence": confidence,
        "device": device,
        "detections": [
            detection_result_to_dict(item)
            for item in detections
        ],
    }
    path = Path(output_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return payload


def _image_text(image: ImageSource) -> str:
    if isinstance(image, bytes):
        return "<bytes>"
    if isinstance(image, Image.Image):
        return f"<PIL Image {image.width}x{image.height}>"
    if isinstance(image, (str, Path)):
        return str(Path(image).expanduser())
    return f"<{type(image).__name__}>"


def default_yolo_configs(
    model_dir: str | Path | None = None,
    *,
    confidence: float | None = None,
    iou: float | None = None,
    max_det: int | None = None,
    device: str | None = None,
    use_onnxruntime: bool = True,
    matchline_confidence: float | None = None,
) -> dict[str, YoloModelConfig]:
    """Build tracker and box configs, plus Matchline when requested by Agent3."""

    _yolo_runtime_config = YoloRuntimeConfig.from_env()
    confidence = _yolo_runtime_config.yolo_confidence if confidence is None else confidence
    resolved_max_det = resolve_max_det(max_det)
    base_dir = (
        bundled_yolo_model_dir()
        if model_dir is None
        else Path(model_dir).expanduser()
    )
    tracker_iou = _yolo_runtime_config.yolo_tracker_nms_iou if iou is None else iou
    box_iou = _yolo_runtime_config.yolo_nms_iou if iou is None else iou
    configs = {
        TRACKER_MODEL_TYPE: YoloModelConfig.from_env(
            resolve_yolo_model_path(
                base_dir,
                TRACKER_MODEL_TYPE,
                TRACKER_MODEL_FILENAME,
            ),
            confidence=confidence,
            iou=tracker_iou,
            max_det=resolved_max_det,
            device=device,
            use_onnxruntime=use_onnxruntime,
        ),
        BOX_MODEL_TYPE: YoloModelConfig.from_env(
            resolve_yolo_model_path(
                base_dir,
                BOX_MODEL_TYPE,
                BOX_MODEL_FILENAME,
            ),
            confidence=confidence,
            iou=box_iou,
            max_det=resolved_max_det,
            device=device,
            use_onnxruntime=use_onnxruntime,
        ),
    }
    if matchline_confidence is not None:
        configs[MATCHLINE_MODEL_TYPE] = YoloModelConfig.from_env(
            base_dir / MATCHLINE_MODEL_FILENAME,
            labels={0: MATCHLINE_MODEL_TYPE},
            confidence=matchline_confidence,
            iou=box_iou,
            max_det=resolved_max_det,
            device=device,
            use_onnxruntime=use_onnxruntime,
        )
    return configs


def create_yolo_router(
    model_dir: str | Path | None = None,
    *,
    confidence: float | None = None,
    iou: float | None = None,
    max_det: int | None = None,
    device: str | None = None,
    use_onnxruntime: bool | None = None,
) -> YoloDetectorRouter:
    confidence = YoloRuntimeConfig.from_env().yolo_confidence if confidence is None else confidence
    direct_onnx = True if use_onnxruntime is None else use_onnxruntime
    return YoloDetectorRouter(
        default_yolo_configs(
            model_dir,
            confidence=confidence,
            iou=iou,
            max_det=max_det,
            device=device,
            use_onnxruntime=direct_onnx,
        )
    )
