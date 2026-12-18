"""Ultralytics runtime adapter and local YOLO model definitions."""

from __future__ import annotations

from count_and_design.application.config import (
    YoloModelConfig,
    YoloRuntimeConfig,
)


import ast
import logging
import os
import sys
import tempfile
from collections.abc import Mapping
from concurrent.futures import Executor, wait
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from queue import LifoQueue
from threading import Lock
from time import perf_counter
from typing import Any

from PIL import Image

logger = logging.getLogger(__name__)

from ..types import BoundingBox, DetectionResult


ImageSource = str | Path | bytes | Any
YoloModelType = str

TRACKER_MODEL_TYPE = "tracker"
BOX_MODEL_TYPE = "box"
MATCHLINE_MODEL_TYPE = "matchline"
BLOCK_SCHEDULE_MODEL_TYPE = "block_schedule"
OVERALL_SCHEDULE_MODEL_TYPE = "overall_schedule"
TRACKER_MODEL_FILENAME = "node_tracker_8n_reg48_1208.onnx"
CLUSTER_MODEL_FILENAME = "cluster_yolo26n_12_04.onnx"
SCALE_MODEL_FILENAME = "scale_yolo26n_11_20.onnx"
# YOLO26n, one-to-many export (dynamic batch, fixed [1, 5, anchors] rows per
# image, 1440 px training canvas) used by the tiled CAB line detector. NMS,
# confidence and the detection cap are applied by this runtime, not the graph.
CAB_MODEL_FILENAME = "cab_yolo26n_11_30_dynamic_neg.onnx"
BOX_MODEL_FILENAME = "box_yolov8n_1119.onnx"
MATCHLINE_MODEL_FILENAME = "matchline_26n1210.onnx"
BLOCK_SCHEDULE_MODEL_FILENAME = "block_schedule_yolov26n_11_20.onnx"
OVERALL_SCHEDULE_MODEL_FILENAME = "overall_schedule_yolov26n_11_20.onnx"

# Tracker instances may touch, but overlap above the Agent3 ambiguity limit is
# a duplicate candidate rather than a distinct tracker.


def resolve_max_det(max_det: int | None = None) -> int:
    if max_det is not None:
        return max_det

    return YoloRuntimeConfig.from_env().agent3_yolo_max_det


def _metadata_input_size(metadata: Mapping[str, Any]) -> tuple[int, int] | None:
    """Read the exported training canvas from dynamic-shape model metadata."""

    try:
        parsed = ast.literal_eval(str(metadata.get("imgsz", "")))
    except (SyntaxError, ValueError):
        return None
    if not isinstance(parsed, (list, tuple)) or len(parsed) != 2:
        return None
    try:
        height, width = int(parsed[0]), int(parsed[1])
    except (TypeError, ValueError):
        return None
    if width <= 0 or height <= 0:
        return None
    return width, height


class YoloDetectorError(RuntimeError):
    """Raised when local YOLO inference cannot be executed."""


def bundled_yolo_model_dir() -> Path:
    """Return the packaged directory containing bundled YOLO models."""

    if getattr(sys, "frozen", False):
        bundle_root = getattr(sys, "_MEIPASS", None)
        if bundle_root:
            return Path(bundle_root) / "count_and_design" / "resources" / "models"
    return Path(__file__).resolve().parents[3] / "resources" / "models"


def resolve_yolo_model_path(
    model_dir: str | Path,
    model_type: YoloModelType,
    preferred_filename: str,
) -> Path:
    """Resolve a local ONNX model path from the model directory."""

    base_dir = Path(model_dir).expanduser()
    preferred_path = base_dir / preferred_filename
    if preferred_path.exists():
        return preferred_path

    model_type_text = str(model_type).lower()
    candidates = sorted(
        path
        for path in base_dir.glob("*.onnx")
        if model_type_text in path.stem.lower()
    )
    if not candidates:
        return preferred_path

    preferred_prefixes = (
        f"{model_type_text}_",
        f"{model_type_text}-",
        f"node_{model_type_text}_",
        f"node-{model_type_text}-",
    )
    for candidate in candidates:
        stem = candidate.stem.lower()
        if stem == model_type_text or stem.startswith(preferred_prefixes):
            return candidate

    if len(candidates) == 1:
        return candidates[0]

    names = ", ".join(path.name for path in candidates)
    raise YoloDetectorError(
        f"Multiple YOLO {model_type_text} models found in {base_dir}: {names}"
    )


class UltralyticsYoloDetector:
    """Run local YOLO inference through a lazily loaded runtime."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        labels: Mapping[int, str] | None = None,
        confidence: float | None = None,
        iou: float | None = None,
        max_det: int | None = None,
        device: str | None = None,
        source: str = "ultralytics",
    ) -> None:
        _yolo_runtime_config = YoloRuntimeConfig.from_env()
        confidence = _yolo_runtime_config.yolo_confidence if confidence is None else confidence
        self._model_path = Path(model_path).expanduser()
        self._labels = dict(labels or {})
        self._confidence = confidence
        self._iou = _yolo_runtime_config.yolo_nms_iou if iou is None else iou
        self._max_det = resolve_max_det(max_det)
        self._device = device
        self._source = source
        self._model: Any | None = None

    @property
    def model_path(self) -> Path:
        return self._model_path

    def warmup(self, *, image: Image.Image | None = None) -> None:
        """Load the runtime and finish one tiny inference to absorb cold-start.

        The first predict pays torch/ultralytics imports, ONNX Runtime session
        creation and backend JIT; callers can run this ahead of real work so
        those costs leave the recognition critical path.
        """

        model = self._load_model()
        probe = image if image is not None else Image.new("RGB", (640, 640), "white")
        try:
            kwargs: dict[str, Any] = {
                "source": probe,
                "conf": self._confidence,
                "iou": self._iou,
                "max_det": self._max_det,
                "verbose": False,
            }
            if self._device:
                kwargs["device"] = self._device
            model.predict(**kwargs)
        except Exception as exc:  # pragma: no cover - backend-specific detail
            raise YoloDetectorError(f"YOLO warmup failed: {exc}") from exc

    def detect(
        self,
        image: ImageSource,
        *,
        confidence: float | None = None,
    ) -> list[DetectionResult]:
        model = self._load_model()
        threshold = self._confidence if confidence is None else confidence
        source, cleanup_path = self._prepare_source(image)
        try:
            kwargs: dict[str, Any] = {
                "source": source,
                "conf": threshold,
                "max_det": self._max_det,
                "verbose": False,
            }
            kwargs["iou"] = self._iou
            if self._device:
                kwargs["device"] = self._device
            return non_maximum_suppression(
                self._normalize_results(model.predict(**kwargs), threshold),
                self._iou,
            )
        except Exception as exc:  # pragma: no cover - backend-specific detail
            raise YoloDetectorError(f"YOLO inference failed: {exc}") from exc
        finally:
            if cleanup_path is not None:
                try:
                    os.unlink(cleanup_path)
                except OSError:
                    pass

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        if not self._model_path.exists():
            raise YoloDetectorError(
                f"YOLO model file does not exist: {self._model_path}"
            )
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover
            raise YoloDetectorError(
                "Ultralytics runtime could not be imported. Install "
                "count-and-design[ai] and its packaged dependencies: "
                f"{exc}"
            ) from exc
        try:
            self._model = YOLO(str(self._model_path), task="detect")
        except Exception as exc:  # pragma: no cover
            raise YoloDetectorError(f"Could not load YOLO model: {exc}") from exc
        return self._model

    def _prepare_source(self, image: ImageSource) -> tuple[Any, str | None]:
        # Pre-decoded PIL images are forwarded as-is so callers that
        # already paid the decode cost (large drawing PNGs) never pay it
        # twice.
        if isinstance(image, Image.Image):
            return image, None
        if isinstance(image, bytes):
            handle = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
            try:
                handle.write(image)
                return handle.name, handle.name
            finally:
                handle.close()
        source = (
            str(Path(image).expanduser())
            if isinstance(image, Path)
            else str(image)
        )
        if not source:
            raise YoloDetectorError("Image source is empty.")
        return source, None

    def _normalize_results(
        self,
        results: Any,
        threshold: float,
    ) -> list[DetectionResult]:
        detections: list[DetectionResult] = []
        for result in results or []:
            names = self._result_names(result)
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            xyxy = self._to_list(getattr(boxes, "xyxy", []))
            confidences = self._to_list(getattr(boxes, "conf", []))
            class_ids = self._to_list(getattr(boxes, "cls", []))
            for index, coords in enumerate(xyxy):
                if len(coords) < 4:
                    continue
                score = (
                    float(confidences[index])
                    if index < len(confidences)
                    else 0.0
                )
                if score < threshold:
                    continue
                class_id = self._class_id_at(class_ids, index)
                detections.append(
                    DetectionResult(
                        label=self._label_for(class_id, names),
                        confidence=score,
                        class_id=class_id,
                        box=BoundingBox(
                            float(coords[0]),
                            float(coords[1]),
                            float(coords[2]),
                            float(coords[3]),
                        ),
                        source=self._source,
                    )
                )
        return detections

    def _result_names(self, result: Any) -> Mapping[int, str]:
        names = getattr(result, "names", None)
        if isinstance(names, Mapping):
            return {int(key): str(value) for key, value in names.items()}
        return self._labels

    def _label_for(
        self,
        class_id: int | None,
        names: Mapping[int, str],
    ) -> str:
        if class_id is None:
            return "unknown"
        return self._labels.get(class_id) or names.get(class_id) or str(class_id)

    @staticmethod
    def _class_id_at(class_ids: list[Any], index: int) -> int | None:
        if index >= len(class_ids):
            return None
        try:
            return int(class_ids[index])
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _to_list(value: Any) -> list[Any]:
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "tolist"):
            value = value.tolist()
        return list(value or [])


class OnnxRuntimeYoloDetector:
    """GPU-first ONNX detector; one GPU session or a bounded CPU pool."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        labels: Mapping[int, str] | None = None,
        confidence: float | None = None,
        iou: float | None = None,
        max_det: int | None = None,
        source: str = "onnxruntime",
        device: str | None = None,
        allow_cpu_fallback: bool | None = None,
    ) -> None:
        _yolo_runtime_config = YoloRuntimeConfig.from_env()
        confidence = _yolo_runtime_config.yolo_confidence if confidence is None else confidence
        self._model_path = Path(model_path).expanduser()
        self._labels = dict(labels or {})
        self._confidence = confidence
        self._iou = _yolo_runtime_config.yolo_nms_iou if iou is None else iou
        self._max_det = resolve_max_det(max_det)
        from .onnx_backend import resolve_device

        self._source = source
        self._device = resolve_device(device)
        self._allow_cpu_fallback = allow_cpu_fallback
        self._active_session: Any | None = None
        self._workers = 1
        self._intra_op_threads = min(max(1, os.cpu_count() or 1), _yolo_runtime_config.agent3_cpu_threads or max(1, os.cpu_count() or 1))
        self._sessions: LifoQueue[Any] | None = None
        self._session_lock = Lock()
        self._input_size: tuple[int, int] | None = None
        # None means the exported batch dimension is symbolic; the CAB tiled
        # detector then decides a physical batch from sampled memory.
        self._input_batch: int | None = None
        self._batch_is_dynamic = False
        self._model_labels: dict[int, str] = {}

    @property
    def model_path(self) -> Path:
        return self._model_path

    @property
    def backend(self) -> str:
        """Actual active backend, including a run-time CPU fallback."""
        return self._active_session.backend if self._active_session is not None else "not_loaded"

    @property
    def device(self) -> str:
        """Configured execution device (webgpu or cpu)."""
        return self._device

    @property
    def supports_batching(self) -> bool:
        """True when the exported ONNX graph accepts a variable batch size."""
        return self._batch_is_dynamic

    def configure_parallelism(self, workers: int, intra_op_threads: int) -> None:
        workers = max(1, int(workers))
        intra_op_threads = max(1, int(intra_op_threads))
        with self._session_lock:
            if (
                workers == self._workers
                and intra_op_threads == self._intra_op_threads
            ):
                return
            self._workers = workers
            self._intra_op_threads = intra_op_threads
            # Configuration occurs before page tasks are submitted. Dropping
            # the old queue safely releases any warmup-created sessions.
            self._sessions = None
            self._active_session = None
            self._input_size = None
            self._input_batch = None
            self._batch_is_dynamic = False
            self._model_labels = {}

    def warmup(self, *, image: Image.Image | None = None) -> None:
        del image
        self._ensure_sessions()

    def detect(
        self,
        image: ImageSource,
        *,
        confidence: float | None = None,
        opencv_letterbox: bool = False,
    ) -> list[DetectionResult]:
        started = perf_counter()
        # Initialization fixes input shape and labels before CPU preparation.
        # Existing bounded callers control how many tensors can be prepared;
        # this method does not add a background queue or executor.
        sessions = self._ensure_sessions()
        session_ready = perf_counter()
        try:
            threshold = self._confidence if confidence is None else confidence
            options = {"opencv_letterbox": True} if opencv_letterbox else {}
            tensor, source_size, scale, padding = self._preprocess(image, **options)
            preprocessed = perf_counter()
            session = sessions.get()
            acquired = perf_counter()
            try:
                input_name = session.get_inputs()[0].name
                raw = session.run(None, {input_name: tensor})[0]
                inferred = perf_counter()
                # Another call may trigger CPU fallback after we return the
                # token, so log the backend that produced this result.
                backend = session.backend
                run_metrics = dict(getattr(session, "last_run_metrics", {}))
            finally:
                sessions.put(session)
            postprocess_started = perf_counter()
            detections = self._postprocess(
                raw,
                source_size=source_size,
                scale=scale,
                padding=padding,
                threshold=threshold,
            )
            postprocessed = perf_counter()
            logger.info(
                "yolo.detect size=%sx%s session=%.3f preprocess=%.3f "
                "pool_wait=%.3f infer=%.3f postprocess=%.3f "
                "gpu_wait=%.3f native_run=%.3f boxes=%d source=%s backend=%s",
                source_size[0],
                source_size[1],
                session_ready - started,
                preprocessed - session_ready,
                acquired - preprocessed,
                inferred - acquired,
                postprocessed - postprocess_started,
                run_metrics.get("context_wait_seconds", 0.0),
                run_metrics.get("native_run_seconds", inferred - acquired),
                len(detections),
                self._source,
                backend,
            )
            return detections
        except YoloDetectorError:
            raise
        except Exception as exc:
            raise YoloDetectorError(f"YOLO inference failed: {exc}") from exc

    def detect_batch(
        self,
        images: list[ImageSource],
        *,
        confidence: float | None = None,
        preprocess_executor: Executor | None = None,
    ) -> list[list[DetectionResult]]:
        """Run one dynamic-batch forward pass and decode each image separately."""

        items = list(images)
        if not items:
            return []
        if len(items) == 1:
            return [self.detect(items[0], confidence=confidence)]
        started = perf_counter()
        sessions = self._ensure_sessions()
        session_ready = perf_counter()
        if not self.supports_batching:
            raise YoloDetectorError("YOLO ONNX model has a fixed input batch.")
        import numpy as np

        try:
            threshold = self._confidence if confidence is None else confidence
            assert self._input_size is not None
            width, height = self._input_size
            tensor = np.empty((len(items), 3, height, width), dtype=np.float32)
            if preprocess_executor is None:
                prepared = [
                    self._preprocess(image, output=tensor[index : index + 1])
                    for index, image in enumerate(items)
                ]
            else:
                futures = []
                try:
                    for index, image in enumerate(items):
                        futures.append(preprocess_executor.submit(
                            self._preprocess, image, output=tensor[index : index + 1],
                        ))
                    prepared = [future.result() for future in futures]
                finally:
                    # The caller owns the images and may close them on any error.
                    wait(futures)
            preprocessed = perf_counter()
            session = sessions.get()
            acquired = perf_counter()
            try:
                input_name = session.get_inputs()[0].name
                raw = session.run(None, {input_name: tensor})[0]
                inferred = perf_counter()
                backend = session.backend
                run_metrics = dict(getattr(session, "last_run_metrics", {}))
            finally:
                sessions.put(session)
            prediction = np.asarray(raw)
            if prediction.ndim != 3 or prediction.shape[0] != len(items):
                raise YoloDetectorError(
                    f"Unsupported YOLO batch output shape: {prediction.shape}"
                )
            postprocess_started = perf_counter()
            results = [
                self._postprocess(
                    prediction[index : index + 1],
                    source_size=source_size,
                    scale=scale,
                    padding=padding,
                    threshold=threshold,
                )
                for index, (_tensor, source_size, scale, padding) in enumerate(
                    prepared
                )
            ]
            postprocessed = perf_counter()
            logger.info(
                "yolo.detect_batch batch=%d input=%sx%s session=%.3f "
                "preprocess=%.3f pool_wait=%.3f infer=%.3f postprocess=%.3f "
                "gpu_wait=%.3f native_run=%.3f boxes=%d source=%s backend=%s",
                len(items),
                width,
                height,
                session_ready - started,
                preprocessed - session_ready,
                acquired - preprocessed,
                inferred - acquired,
                postprocessed - postprocess_started,
                run_metrics.get("context_wait_seconds", 0.0),
                run_metrics.get("native_run_seconds", inferred - acquired),
                sum(len(result) for result in results),
                self._source,
                backend,
            )
            return results
        except YoloDetectorError:
            raise
        except Exception as exc:
            raise YoloDetectorError(f"YOLO inference failed: {exc}") from exc

    def _ensure_sessions(self) -> LifoQueue[Any]:
        if self._sessions is not None:
            return self._sessions
        with self._session_lock:
            if self._sessions is not None:
                return self._sessions
            if not self._model_path.exists():
                raise YoloDetectorError(
                    f"YOLO model file does not exist: {self._model_path}"
                )
            from .onnx_backend import OnnxSessionFactory

            try:
                factory = OnnxSessionFactory(
                    self._intra_op_threads,
                    device=self._device,
                    allow_cpu_fallback=self._allow_cpu_fallback,
                )
                first = factory.create(self._model_path)
                self._read_session_metadata(first)
                # GPU sessions hold model weights and intermediate buffers on
                # the adapter. Replicating a 3200px model per CPU/page worker
                # can exhaust VRAM. The backend additionally serializes native
                # GPU operations across models sharing the process context.
                count = 1 if first.backend == "webgpu" else self._workers
                queue: LifoQueue[Any] = LifoQueue(maxsize=count)
                queue.put(first)
                for _ in range(1, count):
                    session = factory.create(self._model_path)
                    self._read_session_metadata(session)
                    queue.put(session)
            except Exception as exc:
                raise YoloDetectorError(
                    f"Could not load YOLO ONNX model: {exc}"
                ) from exc
            self._active_session = first
            self._sessions = queue
            return queue

    def _read_session_metadata(self, session: Any) -> None:
        shape = session.get_inputs()[0].shape
        if len(shape) != 4 or shape[1] != 3:
            raise YoloDetectorError(
                "YOLO ONNX model requires a three-channel NCHW input."
            )
        dynamic_input = not (
            isinstance(shape[2], int) and isinstance(shape[3], int)
        )
        if dynamic_input:
            size = _metadata_input_size(session.get_modelmeta().custom_metadata_map)
            if size is None:
                raise YoloDetectorError(
                    "Dynamic YOLO ONNX input requires the exported imgsz metadata."
                )
        else:
            size = (int(shape[3]), int(shape[2]))
        if self._input_size is not None and self._input_size != size:
            raise YoloDetectorError("YOLO session pool has inconsistent input sizes.")
        self._input_size = size
        batch = shape[0]
        if isinstance(batch, int):
            if self._input_batch is not None and self._input_batch != int(batch):
                raise YoloDetectorError(
                    "YOLO session pool has inconsistent input batches."
                )
            self._input_batch = int(batch)
        else:
            self._input_batch = None
            self._batch_is_dynamic = True
        raw_names = session.get_modelmeta().custom_metadata_map.get("names", "")
        if raw_names and not self._model_labels:
            try:
                parsed = ast.literal_eval(raw_names)
            except (SyntaxError, ValueError):
                parsed = {}
            if isinstance(parsed, Mapping):
                self._model_labels = {
                    int(key): str(value) for key, value in parsed.items()
                }

    def _load_rgb(self, image: ImageSource) -> Image.Image:
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        try:
            if isinstance(image, bytes):
                from io import BytesIO

                with Image.open(BytesIO(image)) as loaded:
                    return loaded.convert("RGB")
            with Image.open(Path(image).expanduser()) as loaded:
                return loaded.convert("RGB")
        except Exception as exc:
            raise YoloDetectorError(f"Could not read YOLO image: {exc}") from exc

    def _preprocess(
        self,
        image: ImageSource,
        *,
        output: Any = None,
        opencv_letterbox: bool = False,
    ) -> tuple[Any, tuple[int, int], float, tuple[int, int]]:
        import numpy as np

        # A PIL RGB tile already belongs to the caller. Resize it directly.
        borrow_rgb = isinstance(image, Image.Image) and image.mode == "RGB"
        source = image if borrow_rgb else self._load_rgb(image)
        source_width, source_height = source.size
        assert self._input_size is not None
        input_width, input_height = self._input_size
        scale = min(input_width / source_width, input_height / source_height)
        resized_size = (
            max(1, round(source_width * scale)),
            max(1, round(source_height * scale)),
        )
        padding_width = input_width - resized_size[0]
        padding_height = input_height - resized_size[1]
        left = round(padding_width / 2 - 0.1)
        top = round(padding_height / 2 - 0.1)
        # Agent2/Agent3 drawings are often 6000px. The exported model is a
        # fixed exported canvas (read from the graph), so bilinear
        # letterbox of tens of megapixels dominates table location. BOX is
        # the correct downscale filter and much cheaper; boxes still map
        # back through `scale` to the original page.
        resample = (
            Image.Resampling.BOX
            if max(source_width, source_height) > 2 * max(resized_size)
            else Image.Resampling.BILINEAR
        )
        try:
            if opencv_letterbox:
                import cv2

                resized_pixels = cv2.resize(np.asarray(source), resized_size, interpolation=cv2.INTER_LINEAR)
                pixels = cv2.copyMakeBorder(
                    resized_pixels, top, padding_height - top, left, padding_width - left,
                    cv2.BORDER_CONSTANT, value=(114, 114, 114),
                )
            else:
                with closing(source.resize(resized_size, resample)) as resized:
                    with closing(Image.new("RGB", (input_width, input_height), (114, 114, 114))) as canvas:
                        canvas.paste(resized, (left, top))
                        pixels = np.asarray(canvas)
        finally:
            if not borrow_rgb:
                source.close()
        if output is None:
            output = np.empty((1, 3, input_height, input_width), dtype=np.float32)
        np.divide(pixels.transpose(2, 0, 1), np.float32(255), out=output[0], dtype=np.float32)
        return output, (source_width, source_height), scale, (left, top)

    def _postprocess(
        self,
        raw: Any,
        *,
        source_size: tuple[int, int],
        scale: float,
        padding: tuple[int, int],
        threshold: float,
    ) -> list[DetectionResult]:
        import numpy as np

        prediction = np.asarray(raw)
        if prediction.ndim != 3 or prediction.shape[0] != 1:
            raise YoloDetectorError(f"Unsupported YOLO output shape: {prediction.shape}")
        # YOLO end-to-end exports return [B, N, 6] rows containing
        # x1/y1/x2/y2/confidence/class, rather than [B, 4+C, N] xywh scores.
        end_to_end = prediction.shape[-1] == 6
        rows = prediction[0] if end_to_end else prediction[0].T
        if rows.shape[1] < 5:
            return []
        rows = rows[np.isfinite(rows).all(axis=1)]
        if end_to_end:
            rows = rows[(rows[:, 5] >= 0) & (rows[:, 5] == np.floor(rows[:, 5]))]
            class_ids = rows[:, 5].astype(np.int64)
            scores = rows[:, 4]
        else:
            class_scores = rows[:, 4:]
            class_ids = class_scores.argmax(axis=1)
            scores = class_scores[np.arange(len(rows)), class_ids]
        keep = (scores >= threshold) & (scores <= 1.)
        rows = rows[keep]
        scores = scores[keep]
        class_ids = class_ids[keep]
        if not len(rows):
            return []
        boxes = np.array(rows[:, :4], dtype=np.float32, copy=True)
        if not end_to_end:
            boxes[:, 0] = rows[:, 0] - rows[:, 2] / 2
            boxes[:, 1] = rows[:, 1] - rows[:, 3] / 2
            boxes[:, 2] = rows[:, 0] + rows[:, 2] / 2
            boxes[:, 3] = rows[:, 1] + rows[:, 3] / 2
        left, top = padding
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - left) / scale
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - top) / scale
        width, height = source_size
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)
        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        boxes, scores, class_ids = boxes[valid], scores[valid], class_ids[valid]
        selected = np.argsort(-scores).tolist() if end_to_end else _class_aware_nms(boxes, scores, class_ids, self._iou)
        labels = self._labels or self._model_labels
        return [
            DetectionResult(
                label=labels.get(int(class_ids[index]), str(int(class_ids[index]))),
                confidence=float(scores[index]),
                class_id=int(class_ids[index]),
                box=BoundingBox(*(float(value) for value in boxes[index])),
                source=self._source,
            )
            for index in selected[: self._max_det]
        ]


def _class_aware_nms(boxes: Any, scores: Any, class_ids: Any, iou: float) -> list[int]:
    """Pure-numpy class-aware non-maximum suppression."""

    import numpy as np

    selected: list[int] = []
    for class_id in np.unique(class_ids):
        indices = np.where(class_ids == class_id)[0]
        order = indices[np.argsort(scores[indices])[::-1]]
        while len(order):
            current = int(order[0])
            selected.append(current)
            if len(order) == 1:
                break
            rest = order[1:]
            x1 = np.maximum(boxes[current, 0], boxes[rest, 0])
            y1 = np.maximum(boxes[current, 1], boxes[rest, 1])
            x2 = np.minimum(boxes[current, 2], boxes[rest, 2])
            y2 = np.minimum(boxes[current, 3], boxes[rest, 3])
            intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
            current_area = max(0.0, boxes[current, 2] - boxes[current, 0]) * max(
                0.0, boxes[current, 3] - boxes[current, 1]
            )
            rest_area = np.maximum(0, boxes[rest, 2] - boxes[rest, 0]) * np.maximum(
                0, boxes[rest, 3] - boxes[rest, 1]
            )
            union = current_area + rest_area - intersection
            overlaps = np.divide(
                intersection,
                union,
                out=np.zeros_like(intersection),
                where=union > 0,
            )
            order = rest[overlaps <= iou]
    selected.sort(key=lambda index: float(scores[index]), reverse=True)
    return selected


def non_maximum_suppression(
    detections: list[DetectionResult],
    iou_threshold: float | None = None,
) -> list[DetectionResult]:
    """Keep only the highest-confidence detection for same-class overlaps."""

    iou_threshold = YoloRuntimeConfig.from_env().yolo_nms_iou if iou_threshold is None else iou_threshold
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("NMS IoU threshold must be between 0 and 1.")
    ordered = sorted(
        enumerate(detections),
        key=lambda item: (-item[1].confidence, item[0]),
    )
    selected: list[DetectionResult] = []
    for _index, candidate in ordered:
        if any(
            _same_detection_class(candidate, kept)
            and _detection_iou(candidate.box, kept.box) > iou_threshold
            for kept in selected
        ):
            continue
        selected.append(candidate)
    return selected


def _same_detection_class(left: DetectionResult, right: DetectionResult) -> bool:
    if left.class_id is not None and right.class_id is not None:
        return left.class_id == right.class_id
    return left.label.casefold() == right.label.casefold()


def _detection_iou(left: BoundingBox, right: BoundingBox) -> float:
    intersection_width = max(0.0, min(left.x2, right.x2) - max(left.x1, right.x1))
    intersection_height = max(0.0, min(left.y2, right.y2) - max(left.y1, right.y1))
    intersection = intersection_width * intersection_height
    left_area = max(0.0, left.x2 - left.x1) * max(0.0, left.y2 - left.y1)
    right_area = max(0.0, right.x2 - right.x1) * max(0.0, right.y2 - right.y1)
    union = left_area + right_area - intersection
    return intersection / union if union > 0.0 else 0.0
