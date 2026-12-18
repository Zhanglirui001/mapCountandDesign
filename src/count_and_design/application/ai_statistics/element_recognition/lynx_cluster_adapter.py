"""Bridge Biyun's annotation geometry and label OCR to Agent3 page evidence."""

from __future__ import annotations

from count_and_design.application.config import Agent3RuntimeConfig

import math
import hashlib
import json
from pathlib import Path
from uuid import uuid4
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock, BoundedSemaphore
from io import BytesIO
from time import perf_counter

from PIL import Image, ImageOps

from ...ai.types import BoundingBox
from ..lynx_cluster_recognition import lynx_cluster_recognizer_from_env
from .cab_contracts import LynxDiagnostic, LynxPageEvidence, MatchedBox
from .drawing_ocr import DrawingOcr, png_bytes
from .page_regions import render_page_crop
from ..timing import timed, utc_now, phase


def unique_regions(regions):
    """Avoid sending nested/duplicate detections to paid inference twice."""
    kept = []
    for box in sorted(
        regions, key=lambda b: (b.x2 - b.x1) * (b.y2 - b.y1), reverse=True
    ):
        area = (box.x2 - box.x1) * (box.y2 - box.y1)
        if area <= 0:
            continue
        if any(
            max(0, min(box.x2, other.x2) - max(box.x1, other.x1))
            * max(0, min(box.y2, other.y2) - max(box.y1, other.y1))
            / area
            >= 0.95
            for other in kept
        ):
            continue
        kept.append(box)
    return tuple(sorted(kept, key=lambda box: (box.y1, box.x1)))


class RecognizedClusterBoxProvider:
    def __init__(self, ocr, *, recognizer=None, dpi=None):
        # Recognition resolution is independent of the GUI preview.
        _agent3_runtime_config = Agent3RuntimeConfig.from_env()
        dpi = _agent3_runtime_config.agent3_cluster_crop_dpi if dpi is None else dpi
        self.ocr, self.dpi = ocr, dpi
        self._recognizer = recognizer
        from ...config import lynx_cluster_jobs_from_env
        self._lock = Lock()
        self._pool = ThreadPoolExecutor(max_workers=lynx_cluster_jobs_from_env(),
                                        thread_name_prefix="lynx-region")
        from ...ai.llm.providers.openrouter_runtime import openrouter_concurrency
        self._prepare_pool = ThreadPoolExecutor(max_workers=_agent3_runtime_config.agent3_cluster_prepare_workers, thread_name_prefix="lynx-crop")
        self._adapt_pool = ThreadPoolExecutor(max_workers=openrouter_concurrency(), thread_name_prefix="lynx-label")
        self._local_slots = BoundedSemaphore(_agent3_runtime_config.agent3_cluster_prepare_workers)
        self.on_region = None
        self.on_partial = None

    @property
    def recognizer(self):
        with self._lock:
            if self._recognizer is None:
                self._recognizer = lynx_cluster_recognizer_from_env()
            return self._recognizer

    def close(self):
        self._prepare_pool.shutdown(wait=True, cancel_futures=True)
        self._pool.shutdown(wait=True, cancel_futures=True)
        self._adapt_pool.shutdown(wait=True, cancel_futures=True)

    def recognize(self, page, *, regions=(), on_crop=None) -> LynxPageEvidence:
        # CompositeLynxPageProvider supplies page-clipped regions with the
        # shared 10% margin; avoid adding a second, DPI-dependent margin.
        with Image.open(BytesIO(page.png_bytes)) as preview:
            width, height = preview.size
        boxes, diagnostics, runs = [], [], []
        def recognize_region(index, region, queued_at):
            found, notes = (), ()
            started = perf_counter()
            run = {"region_index": index, "status": "running", "queued_at": queued_at,
                   "started_at": utc_now(), "timings": []}
            cache_file = None
            provider = "bedrock"
            try:
                with timed(run["timings"], "region_crop", page_number=page.page_number, region_index=index), self._local_slots:
                    crop = render_page_crop(page, region, dpi=self.dpi, padding=0)
                    try:
                        bounds = crop.bounds
                        image_bytes = png_bytes(crop.image)
                        if on_crop is not None:
                            on_crop(index, crop)
                        run.update(crop_bounds=[bounds.x1, bounds.y1, bounds.x2, bounds.y2],
                            crop_size=[crop.image.width, crop.image.height], crop_dpi=self.dpi,
                            bounds_coordinates="original_page_pixels")
                    finally:
                        crop.image.close()
                # Only compressed crops survive either network wait. Vision
                # slots are released before starting independent label OCR.
                recognizer = self.recognizer
                if getattr(recognizer, "provider_name", None) == "roboflow":
                    provider = "roboflow"

                def request_impl():
                    nonlocal cache_file
                    directory = page.preprocessed.get("_cache_dir")
                    cache_file = None
                    if directory:
                        from ..lynx_cluster_recognition import PART_CLASSES
                        config = getattr(recognizer, "config", None)
                        key = hashlib.sha256(image_bytes + repr((config, PART_CLASSES)).encode()).hexdigest()
                        cache_file = Path(directory) / f"region-{key}.json"
                        try:
                            output = json.loads(cache_file.read_text(encoding="utf-8"))
                            run["cached"] = True
                            return output
                        except (OSError, ValueError):
                            pass
                    output = recognizer.recognize(image_bytes)
                    if cache_file is not None:
                        try:
                            temporary = cache_file.with_suffix(f".{uuid4().hex}.tmp")
                            temporary.write_text(json.dumps(output), encoding="utf-8")
                            temporary.replace(cache_file)
                        except (OSError, TypeError):
                            pass
                    return output
                def request():
                    from ...ai.llm.deadline import provider_status
                    with timed(run["timings"], provider, page_number=page.page_number,
                               region_index=index, queued_at=run[f"{provider}_queued_at"]) as trace:
                        trace["events"] = []
                        def status(detail):
                            phase(trace, detail)
                        if provider == "roboflow":
                            client = getattr(recognizer, "_client", None)
                            if callable(getattr(client, "diagnostics", None)):
                                run["roboflow"] = client.diagnostics()
                        else:
                            config = getattr(recognizer, "config", None)
                            if config is not None:
                                run["bedrock"] = {
                                    "model": getattr(config, "model", None),
                                    "requested_model": getattr(config, "model", None),
                                    "region": getattr(config, "region", None),
                                }
                        with provider_status(status):
                            output = request_impl()
                        if provider == "bedrock" and "bedrock" in run:
                            run["bedrock"]["model"] = (
                                output.get("response_model")
                                or output.get("model_fallback")
                                or run["bedrock"]["requested_model"]
                            )
                        return output
                run[f"{provider}_queued_at"] = utc_now()
                request_future = self._pool.submit(request)
                yield (request_future,)
                output = request_future.result()
                run.update(
                    model_image={key: output.get("model", {}).get("image", {}).get(key)
                                 for key in ("width", "height")},
                    coordinates="model_crop_pixels", detections=output.get("detections", {}),
                    relations=output.get("relations", []), summary=output.get("summary", {}),
                    skipped_prediction_indices=output.get("skipped_prediction_indices", []))
                if output.get("model_fallback"):
                    run["model_fallback"] = output["model_fallback"]
                bedrock = output.get("bedrock")
                if isinstance(bedrock, dict):
                    run["bedrock"] = {
                        **run.get("bedrock", {}),
                        **bedrock,
                    }
                def adapt():
                    from .page_regions import PageCrop
                    released = False
                    def prepared():
                        nonlocal released
                        released = True
                        self._local_slots.release()
                    self._local_slots.acquire()
                    crop = None
                    try:
                        with Image.open(BytesIO(image_bytes)) as source:
                            crop = PageCrop(source.convert("RGB"), bounds)
                        with timed(run["timings"], "label_ocr_and_adapt", page_number=page.page_number,
                                   region_index=index, queued_at=run["label_ocr_queued_at"]):
                            return self._adapt(output, crop, page.page_number, index, debug=run, on_prepared=prepared)
                    finally:
                        if not released:
                            self._local_slots.release()
                        if crop is not None:
                            crop.image.close()
                run["label_ocr_queued_at"] = utc_now()
                adapt_future = self._adapt_pool.submit(adapt)
                yield (adapt_future,)
                found, notes = adapt_future.result()
                run["status"] = "completed"
            except Exception as exc:
                if cache_file is not None:
                    try:
                        cache_file.unlink(missing_ok=True)
                    except OSError:
                        pass
                run.update(status="failed", error=str(exc))
                if getattr(exc, "status_code", None) is not None:
                    run["http_status"] = exc.status_code
                if getattr(exc, "error_type", None):
                    run["error_type"] = exc.error_type
                if getattr(exc, "diagnostics", None):
                    run[f"{provider}_error"] = exc.diagnostics
                notes = (LynxDiagnostic.from_exception("label_box", exc),)
            finally:
                run.update(ended_at=utc_now(), duration_ms=round((perf_counter() - started) * 1000, 3))
            return index, found, notes, run

        from .pipeline import submit_page
        futures = [submit_page(self._prepare_pool, recognize_region, index, region, utc_now())
                   for index, region in enumerate(unique_regions(regions), start=1)]
        completed = []
        for future in as_completed(futures):
            item = future.result()
            completed.append(item)
            if self.on_region is not None:
                self.on_region(page.page_number, len(completed), len(futures), item[3]["status"])
            if self.on_partial is not None:
                ordered = sorted(completed)
                self.on_partial(LynxPageEvidence(page.page_number, width, height,
                    boxes=tuple(box for entry in ordered for box in entry[1]),
                    cluster_regions=tuple(regions),
                    diagnostics=tuple(note for entry in ordered for note in entry[2]),
                    debug={"label_box_runs": [entry[3] for entry in ordered]}))
        for index, found, notes, run in sorted(completed):
            boxes.extend(found)
            diagnostics.extend(notes)
            runs.append(run)
        return LynxPageEvidence(
            page.page_number,
            width,
            height,
            boxes=tuple(boxes),
            cluster_regions=tuple(regions),
            diagnostics=tuple(diagnostics),
            debug={"label_box_runs": runs},
        )

    def _adapt(self, output, crop, page_number, region_index, *, debug=None, on_prepared=None):
        crop_width, crop_height = crop.image.size
        dimensions = output["model"]["image"]
        output_width, output_height = dimensions["width"], dimensions["height"]
        if any(
            type(value) is not int or value <= 0
            for value in (output_width, output_height)
        ):
            raise ValueError("Label-Box output has invalid dimensions.")

        def local_box(detection):
            values = detection["xyxy"]
            if len(values) != 4 or any(not math.isfinite(value) for value in values):
                raise ValueError("Label-Box detection has invalid coordinates.")
            x1, y1, x2, y2 = values
            box = BoundingBox(
                max(0, x1) * crop_width / output_width,
                max(0, y1) * crop_height / output_height,
                min(output_width, x2) * crop_width / output_width,
                min(output_height, y2) * crop_height / output_height,
            )
            if box.x2 <= box.x1 or box.y2 <= box.y1:
                raise ValueError("Label-Box detection lies outside its image.")
            return box

        detections = output["detections"]
        labels = {item["id"]: item for item in detections["labels"]}
        relations = {}
        for relation in output["relations"]:
            if relation["status"] == "matched" and relation.get("box_id") is not None:
                relations.setdefault(relation["box_id"], []).append(
                    relation["label_id"]
                )
        used_labels = sorted(
            {ids[0] for ids in relations.values() if len(ids) == 1 and ids[0] in labels}
        )
        readings = {
            identifier: str(labels[identifier].get("text") or "").strip()
            for identifier in used_labels
        }
        missing = [identifier for identifier in used_labels if not readings[identifier]]
        crops, diagnostics = [], []
        try:
            for identifier in missing:
                box = local_box(labels[identifier])
                image = crop.image.crop(
                    (
                        math.floor(box.x1),
                        math.floor(box.y1),
                        math.ceil(box.x2),
                        math.ceil(box.y2),
                    )
                )
                # Preserve context padding and improve small text without huge payloads.
                image.thumbnail((1600, 600))
                crops.append(ImageOps.expand(image, border=8, fill="white"))
                image.close()
            encoded = tuple(png_bytes(image) for image in crops) if isinstance(self.ocr, DrawingOcr) else ()
            if isinstance(self.ocr, DrawingOcr):
                for image in crops:
                    image.close()
            if on_prepared is not None:
                crop.image.close()
                on_prepared()
            if crops:
                if isinstance(self.ocr, DrawingOcr):
                    batches = [] if debug is not None else None
                    if debug is not None:
                        debug["ocr_batches"] = batches
                    texts = self.ocr.read_label_bytes(encoded, debug=batches)
                else:
                    texts = self.ocr.read_labels(tuple(crops))
                readings.update(zip(missing, texts, strict=True))
        except Exception as exc:  # noqa: BLE001 - retain geometry when OCR is unavailable
            diagnostics.append(LynxDiagnostic.from_exception("label_ocr", exc))
        finally:
            for image in crops:
                image.close()
        if debug is not None:
            debug["label_readings"] = [
                {"label_id": identifier, "text": readings.get(identifier, ""),
                 "source": "ocr" if identifier in missing else "model"}
                for identifier in used_labels
            ]
        boxes = []
        for detection in detections["boxes"]:
            identifier = detection["id"]
            linked = relations.get(identifier, [])
            label_id = linked[0] if len(linked) == 1 and linked[0] in labels else None
            text = readings.get(label_id, "")
            if not text:
                diagnostics.append(LynxDiagnostic(
                    "label_ocr",
                    f"Cluster {region_index} Box {identifier} has no unique readable label; review its spatial match.",
                    "missing_label",
                ))
            boxes.append(
                MatchedBox(
                    f"p{page_number}:region{region_index}:box{identifier}",
                    crop.to_page(local_box(detection)),
                    text,
                    crop.to_page(local_box(labels[label_id]))
                    if label_id is not None
                    else None,
                    float(detection.get("confidence", detection.get("conf", 1))),
                )
            )
        return tuple(boxes), tuple(diagnostics)
