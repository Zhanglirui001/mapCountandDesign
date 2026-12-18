"""Hidden, free preparation. Each document owns a disposable worker/cache."""

from __future__ import annotations

from count_and_design.application.config import ExecutionConfig

from count_and_design.application.config import (
    Agent2RuntimeConfig,
    Agent3RuntimeConfig,
    RenderConfig,
)


import hashlib
import atexit
from io import BytesIO
import logging
import os
from pathlib import Path
import pickle
import json
from tempfile import TemporaryDirectory
import threading

from PIL import Image

from .process_task import ProcessTask, TaskCancelled
from .timing import timed

logger = logging.getLogger(__name__)


def _write(path: Path, value: bytes):
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(value)
    temporary.replace(path)


def read_prepared_overall_image(directory, page_number: int) -> bytes | None:
    if directory:
        try:
            return (Path(directory) / f"{page_number}.overall.png").read_bytes()
        except OSError:
            pass
    return None


def read_preprocessed(directory, number, image, *, kind="array"):
    if not directory:
        return {}
    try:
        # This is an application-created, document-private temporary directory.
        suffix = ".local" if kind == "array" else ".overall.local"
        data = pickle.loads((Path(directory) / f"{number}{suffix}").read_bytes())
        if data["image_digest"] == hashlib.sha256(image).digest() and data.get("settings_digest") == preparation_signature(kind):
            return data
    except (OSError, EOFError, pickle.UnpicklingError, KeyError):
        pass
    return {}


def preparation_signature(kind="array"):
    from ..ai.yolo.runtime import bundled_yolo_model_dir
    from ..config import preparation_settings
    settings = preparation_settings(kind)
    paths = list(bundled_yolo_model_dir().glob("*.onnx"))
    paths.extend(Path(value) for key, value in settings.items() if key.endswith("MODEL_PATH") and value)
    for path in paths:
        try:
            info = path.stat()
            settings[str(path)] = (info.st_size, info.st_mtime_ns)
        except OSError:
            pass
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).digest()


class BackgroundPreprocessor:
    def __init__(self, *, target=None):
        self._target = target or _prepare_document
        self._directory = TemporaryDirectory(prefix="count-design-prepare-")
        self.directory = self._directory.name
        self._lock = threading.Lock()
        self._pending = None
        self._task = None
        self._thread = None
        atexit.register(self.close)

    def start(self, pdf_path, pages, project_type):
        with self._lock:
            self._pending = (str(pdf_path), tuple(pages), project_type, self.directory) if pages else None
            if self._task is not None:
                # Let the worker reap the old process before writing to the cache again.
                self._task.cancelled.set()
            if self._thread is None and self._pending is not None:
                self._thread = threading.Thread(
                    target=self._run, name="drawing-preparation", daemon=True
                )
                self._thread.start()

    def _run(self):
        while True:
            with self._lock:
                payload = self._pending
                self._pending = None
                if payload is None:
                    self._thread = None
                    return
                task = self._task = ProcessTask()
            try:
                task.run(self._target, payload)
            except TaskCancelled:
                pass
            except Exception:
                logger.warning("Background drawing preparation failed", exc_info=True)
            finally:
                with self._lock:
                    self._task = None

    def stop(self):
        with self._lock:
            self._pending = None
            if self._task is not None:
                self._task.cancelled.set()
            thread = self._thread
        if thread is not None:
            thread.join(ExecutionConfig.from_env().preprocessing_shutdown_timeout_seconds)
            if thread.is_alive():
                raise RuntimeError("Background preparation process did not stop.")

    def close(self):
        self.stop()
        self._directory.cleanup()
        atexit.unregister(self.close)


def _prepare_document(payload, send):
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=Agent2RuntimeConfig.from_env().background_mineru_workers,
                            thread_name_prefix="prepare-mineru") as pool:
        _prepare_local_document(payload, send, pool)


def _prepare_array_mineru(number, image, data, target, detector, send):
    try:
        from .element_recognition.block_diagram_table.recognizer import BlockDiagramTableRecognizer
        locator = BlockDiagramTableRecognizer.from_env(block_schedule_detector=detector)
        with timed(data.setdefault("timings", []), "background_array_mineru", page_number=number):
            data["table_location"] = locator.locate(None, image)
        data["complete"] = True
        _write(target, pickle.dumps(data))
        send("prepared", number)
    except Exception:
        logger.warning("Background MinerU preparation failed for page %d", number, exc_info=True)


def _prepare_overall_mineru(number, image, data, target, location, send):
    try:
        from .info_recognition.overall_site import Agent2OverallSiteRecognizer
        from time import perf_counter
        started = perf_counter()
        locator = Agent2OverallSiteRecognizer(config=data["config"])
        with timed(data.setdefault("timings", []), "background_overall_mineru", page_number=number):
            layout = locator._run_mineru(number, image)
        data["location"] = (layout.content_list,
            {**location.meta, "mineru_seconds": round(perf_counter() - started, 3)})
        data["complete"] = True
        _write(target, pickle.dumps(data))
        send("prepared", number)
    except Exception:
        logger.warning("Background overall-layout MinerU failed for page %d", number, exc_info=True)


def _prepare_local_document(payload, send, mineru_pool):
    _render_config = RenderConfig.from_env()
    _agent2_runtime_config = Agent2RuntimeConfig.from_env()
    from .pdf_rendering import render_high_resolution_page
    from .element_recognition.contracts import ArrayLayoutPageInput
    from .element_recognition.service import (
        _resolve_detect_max_side,
        _detect_page_trackers, _downscale_for_detection, _detection_order,
        _rescale_detection_boxes, encode_agent3_page_png,
    )
    from ..ai.yolo import YoloClient
    from ..ai.yolo.runtime import (
        BOX_MODEL_TYPE, CLUSTER_MODEL_FILENAME,
        SCALE_MODEL_FILENAME, bundled_yolo_model_dir,
    )
    from .element_recognition.node_label.recognizer import NodeNameRecognizer
    from .element_recognition.block_diagram_table.recognizer import BlockDiagramTableRecognizer
    from .element_recognition.block_diagram_table.common import select_yolo_table_bbox, TableLocation
    from .element_recognition.page_regions import YoloPageRegionProvider

    pdf_path, pages, project_type, directory = payload
    # Local detectors keep making progress while free MinerU requests wait in
    # their own bounded pool. Paid providers are never invoked here.
    yolo = table = detector = overall = None
    lynx_mode = project_type in {"LYNX", "LYNX Plus Cluster"}
    region_providers = ()
    for number, page_type in pages:
        timings = []
        target = Path(directory) / (f"{number}.png" if page_type == "Array Layout" else f"{number}.overall.png")
        try:
            with timed(timings, "background_render", page_number=number):
                display = target.read_bytes() if target.exists() else encode_agent3_page_png(render_high_resolution_page(
                    pdf_path, number - 1, width=_render_config.agent3_render_max_side if page_type == "Array Layout" else _render_config.render_page_width, height=_render_config.agent3_render_max_side if page_type == "Array Layout" else _render_config.render_page_height))
            _write(target, display)
            if page_type != "Array Layout":
                if read_preprocessed(directory, number, display, kind="overall").get("complete"):
                    continue
                from .info_recognition.overall_site import Agent2OverallSiteRecognizer, _DeferredMineruLocation
                if overall is None:
                    overall = Agent2OverallSiteRecognizer(mineru=object())
                    if overall.config.strategy.startswith("yolo"):
                        overall._schedule_detector().configure_parallelism(1, _agent2_runtime_config.background_cpu_threads)
                with timed(timings, "background_overall_table_location", page_number=number):
                    location = overall._locate_table_content(number, display, defer_mineru=True)
                data = {"image_digest": hashlib.sha256(display).digest(),
                        "settings_digest": preparation_signature("overall"),
                        "config": overall.config, "complete": False, "timings": timings}
                if not isinstance(location, _DeferredMineruLocation):
                    data["location"] = location
                    data["complete"] = True
                _write(target.with_suffix(".local"), pickle.dumps(data))
                if not data["complete"]:
                    mineru_pool.submit(_prepare_overall_mineru, number, display, data,
                                       target.with_suffix(".local"), location, send)
                continue
            image_bytes = display
            if read_preprocessed(directory, number, image_bytes).get("complete"):
                continue
            if yolo is None:
                yolo = YoloClient.from_defaults()
                yolo.configure_parallelism(1, cpu_threads=_agent2_runtime_config.background_cpu_threads)
                table = BlockDiagramTableRecognizer.from_env(mineru=object())
                detector = table._schedule_detector()
                detector.configure_parallelism(1, _agent2_runtime_config.background_cpu_threads)
                if lynx_mode:
                    model_dir = bundled_yolo_model_dir()
                    region_providers = tuple(YoloPageRegionProvider(
                        getattr(Agent3RuntimeConfig.from_env(), setting.lower()) or model_dir / filename, label=label)
                        for setting, filename, label in (
                            ("AGENT3_CLUSTER_MODEL_PATH", CLUSTER_MODEL_FILENAME, "Cluster"),
                            ("AGENT3_SCALE_MODEL_PATH", SCALE_MODEL_FILENAME, "Scale")))
            data = {"image_digest": hashlib.sha256(image_bytes).digest(), "settings_digest": preparation_signature(),
                    "timings": timings}
            with Image.open(BytesIO(image_bytes)) as source:
                decoded = source.convert("RGB")
            detect, sx, sy = (decoded, 1.0, 1.0) if lynx_mode else _downscale_for_detection(
                decoded, _resolve_detect_max_side(None),
            )
            try:
                data.update(scale_x=sx, scale_y=sy, detect_size=detect.size)
                with timed(timings, "background_tracker_detection", page_number=number):
                    data["tracker"], data["tracker_size"] = _detect_page_trackers(
                        yolo, pdf_path, number, detect,
                        render_max_side=_render_config.agent3_tracker_render_max_side,
                    )
                if not lynx_mode:
                    with timed(timings, "background_box_detection", page_number=number):
                        data["box"] = yolo.detect(detect, model_type=BOX_MODEL_TYPE)
                tracker_width, tracker_height = data["tracker_size"]
                page_trackers = _rescale_detection_boxes(
                    data["tracker"].detections, decoded.width / tracker_width, decoded.height / tracker_height,
                )
                nodes = sorted((d for d in page_trackers
                                if d.label.casefold() == "node"), key=_detection_order)
                with timed(timings, "background_node_crops", page_number=number):
                    data["node_crops"] = tuple(NodeNameRecognizer.encode_crop(decoded, d.box) for d in nodes)
            finally:
                if detect is not decoded:
                    detect.close()
                decoded.close()
            _write(target.with_suffix(".local"), pickle.dumps(data))
            # Confident local locations need no MinerU. Remaining locations
            # are prepared in the independent free-provider lane below.
            with timed(timings, "background_table_detection", page_number=number):
                detections = detector.detect(image_bytes, confidence=table.config.yolo_detection_confidence)
            with Image.open(BytesIO(image_bytes)) as image:
                bbox, confidence = select_yolo_table_bbox(detections, *image.size,
                    min_confidence=table.config.yolo_fallback_confidence)
            if bbox is not None and table.config.strategy.startswith("yolo"):
                data["table_location"] = TableLocation(table._expand_yolo_bbox(bbox), "yolo",
                    {"table_bbox_source": "yolo", "yolo_confidence": confidence, "preprocessed": True})
            if region_providers:
                page = ArrayLayoutPageInput(number, image_bytes, pdf_path)
                for provider in region_providers:
                    with timed(timings, f"background_region_{provider.label}", page_number=number):
                        data[f"regions:{provider.label}"] = provider.recognize(page)
            data["complete"] = "table_location" in data
            _write(target.with_suffix(".local"), pickle.dumps(data))
            if not data["complete"]:
                mineru_pool.submit(_prepare_array_mineru, number, image_bytes, data,
                                   target.with_suffix(".local"), detector, send)
            send("prepared", number)
        except Exception:
            # A failed speculative page is retried by normal recognition.
            logger.warning("Local preparation failed for page %d", number, exc_info=True)
