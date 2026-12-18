"""Compose Cluster/Label-Box/scale recognition with the local tiled CAB model."""

from __future__ import annotations

from count_and_design.application.config import (
    Agent3RuntimeConfig,
    CabConfig,
    GeometryConfig,
)


import hashlib
import json
from uuid import uuid4
import os
from contextlib import closing, contextmanager, suppress
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from threading import BoundedSemaphore, Lock
from dataclasses import replace
from io import BytesIO
from math import atan2, cos, floor, hypot, sin
from pathlib import Path
from statistics import median

from PIL import Image

from ...ai.types import BoundingBox
from ...ai.yolo import memory as memory_probe
from ...ai.yolo.runtime import (
    CAB_MODEL_FILENAME, CLUSTER_MODEL_FILENAME, SCALE_MODEL_FILENAME,
    bundled_yolo_model_dir, OnnxRuntimeYoloDetector, UltralyticsYoloDetector,
)
from ....models.drawing_scale import DrawingScale
from .cab_contracts import (
    CabSegment,
    ClusterBoxProvider,
    ClusterRegionProvider,
    LynxDiagnostic,
    LynxPageEvidence,
    MatchedBox,
    PageScaleProvider,
    PageRegionImage,
)
from .cab_network import (
    bridge_collinear_gaps,
    bridge_corner_gaps,
    bridge_junction_gaps,
    cab_pixel_tolerance,
    merge_cab_segments,
    prune_junction_fragments,
)
from .contracts import Agent3ProgressUpdate
from ..timing import timed


def evidence_from_dict(data: dict) -> LynxPageEvidence:
    """Read a complete integration response in original-page coordinates."""
    return LynxPageEvidence(
        page_number=int(data["page_number"]),
        image_width=int(data["image_width"]),
        image_height=int(data["image_height"]),
        cluster_regions=tuple(
            BoundingBox(*box) for box in data.get("cluster_regions", ())
        ),
        boxes=tuple(
            MatchedBox(
                box_id=str(box["id"]),
                bbox=BoundingBox(*box["xyxy"]),
                label=str(box.get("label", "")),
                label_bbox=BoundingBox(*box["label_xyxy"])
                if box.get("label_xyxy")
                else None,
                confidence=float(box.get("confidence", 1.0)),
            )
            for box in data.get("boxes", ())
        ),
        cab_segments=tuple(
            CabSegment(tuple(segment[0]), tuple(segment[1]))
            for segment in data.get("cab_segments", ())
        ),
        scale=DrawingScale.from_dict({**data["scale"], "page": data["page_number"]})
        if data.get("scale")
        else None,
        scale_region=(
            BoundingBox(*data["scale_region"])
            if data.get("scale_region")
            else None
        ),
        diagnostics=tuple(
            LynxDiagnostic(
                str(message["component"]),
                str(message["detail"]),
                str(message.get("error_type", "service")),
                message.get("status_code"),
            )
            for message in data.get("diagnostics", ())
        ),
    )


class JsonLynxPageProvider:
    """Offline fixture/teammate export adapter; never starts remote inference."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def recognize(self, page) -> LynxPageEvidence:
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        rows = payload.get("pages", [payload])
        row = next(
            (row for row in rows if int(row["page_number"]) == page.page_number), None
        )
        if row is None:
            raise ValueError(f"No LYNX integration data for page {page.page_number}.")
        return evidence_from_dict(row)


class TiledCabDetector:
    """Detect CAB line samples on an overlapping grid, then restore pixels."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        columns: int | None = None,
        rows: int | None = None,
        dpi: int | None = None,
        overlap: int | None = None,
        confidence: float | None = None,
        iou: float | None = None,
        max_det: int | None = None,
        max_batch: int | None = None,
        batch_memory_ratio: float | None = None,
        gap_bodies: float | None = None,
        link_bodies: float | None = None,
        junction_bodies: float | None = None,
        detector=None,
        render_workers: int | None = None,
        config: CabConfig | None = None,
    ):
        _cab_config = CabConfig.from_env() if config is None else config
        columns = _cab_config.agent3_cab_tile_columns if columns is None else columns
        rows = _cab_config.agent3_cab_tile_rows if rows is None else rows
        dpi = _cab_config.agent3_cab_dpi if dpi is None else dpi
        overlap = _cab_config.agent3_cab_tile_overlap if overlap is None else overlap
        confidence = _cab_config.agent3_cab_confidence if confidence is None else confidence
        iou = _cab_config.agent3_cab_nms_iou if iou is None else iou
        max_det = _cab_config.agent3_cab_max_det if max_det is None else max_det
        max_batch = _cab_config.agent3_cab_max_batch if max_batch is None else max_batch
        batch_memory_ratio = _cab_config.agent3_cab_batch_memory_ratio if batch_memory_ratio is None else batch_memory_ratio
        gap_bodies = _cab_config.agent3_cab_gap_bodies if gap_bodies is None else gap_bodies
        link_bodies = _cab_config.agent3_cab_link_bodies if link_bodies is None else link_bodies
        junction_bodies = _cab_config.agent3_cab_junction_bodies if junction_bodies is None else junction_bodies
        self.columns, self.rows = columns, rows
        self.dpi, self.overlap = dpi, overlap
        self.model_path = str(model_path)
        self.confidence, self.iou, self.max_det = confidence, iou, max_det
        self.max_batch = max(1, int(max_batch))
        self.batch_memory_ratio = max(0.0, min(1.0, float(batch_memory_ratio)))
        self._per_image_ram = _cab_config.agent3_cab_batch_min_bytes_per_tile
        self._per_image_vram = _cab_config.agent3_cab_batch_min_bytes_per_tile
        # Pages share this detector and its budget until each batch completes.
        self._cache_enabled = detector is None
        self._cab_config = _cab_config
        self._angle_tolerance = GeometryConfig.from_env().agent3_cab_angle_tolerance_deg
        # Bound the two-stage pipeline to two resident batches.
        # The renderer already limits outstanding native PDF jobs globally.
        self._pipeline_slots = BoundedSemaphore(2)
        self._batch_lock = Lock()
        # One extra rendered tile across all pages, even when several pages
        # take turns using the GPU.
        self._prefetch_slot = BoundedSemaphore(1)
        # Post-processing scales are expressed in detection bodies so they keep
        # working when the preview resolution changes.
        self.gap_bodies = max(0.0, float(gap_bodies))
        # The same stroke is detected a few pixels off from sample to sample; a
        # page-pixel tolerance leaves those copies as separate parallel lines,
        # which the merge then joins before the graph is built.
        self.link_bodies = max(0.0, float(link_bodies))
        # The detector can miss several bodies around a crossing.
        self.junction_bodies = max(0.0, float(junction_bodies))
        if columns <= 0 or rows <= 0:
            raise ValueError("CAB tile counts must be positive.")
        if not 0 <= confidence <= 1:
            raise ValueError("CAB confidence must be between zero and one.")
        if not 0 <= iou <= 1:
            raise ValueError("CAB NMS IoU must be between zero and one.")
        if max_det <= 0:
            raise ValueError("CAB max_det must be positive.")
        if max_batch <= 0:
            raise ValueError("CAB max_batch must be positive.")
        runtime = (
            OnnxRuntimeYoloDetector
            if Path(model_path).suffix.lower() == ".onnx"
            else UltralyticsYoloDetector
        )
        self.detector = (
            detector
            if detector is not None
            else runtime(
                model_path, labels={0: "CAB"}, confidence=confidence,
                iou=iou, max_det=max_det,
            )
        )
        configure = getattr(self.detector, "configure_parallelism", None)
        configured_threads = _cab_config.agent3_cab_threads
        configured_workers = _cab_config.agent3_cab_workers
        # Leave CPU capacity for rendering/UI and favor two threads per session.
        logical_cpus = max(1, os.cpu_count() or 2)
        default_budget = min(_cab_config.agent3_cab_cpu_cap, max(1, logical_cpus - _cab_config.agent3_cab_cpu_reserve))
        cpu_budget = max(1, int(configured_threads or default_budget))
        self.available_memory_bytes = memory_probe.available_ram()
        if configured_workers:
            workers = max(1, int(configured_workers))
        else:
            workers = max(min(_cab_config.agent3_cab_min_workers, max(1, logical_cpus // _cab_config.agent3_cab_threads_per_worker)), min(_cab_config.agent3_cab_max_workers, max(1, cpu_budget // _cab_config.agent3_cab_threads_per_worker)))
            # CAB measurements approach 450 MiB/session. Allow 768 MiB for a
            # session plus tile/tensor workspace, leaving 2 GiB for other work.
            memory_workers = _cab_config.agent3_cab_min_workers if self.available_memory_bytes is None else max(
                1, (self.available_memory_bytes - _cab_config.agent3_cab_memory_reserve) // _cab_config.agent3_cab_memory_per_worker)
            workers = min(workers, memory_workers)
        self.workers = min(cpu_budget, workers)
        if not configured_threads:
            cpu_budget = min(cpu_budget, self.workers * _cab_config.agent3_cab_threads_per_worker)
        self.intra_op_threads = max(1, cpu_budget // self.workers)
        self._pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="cab-tile")
        # All pages share this budget, including decoded tiles awaiting inference.
        self._slots = BoundedSemaphore(self.workers)
        from .cab_rendering import CabPdfTileRenderer

        # Process rendering is opt-in: on simple vector pages the spawn/IPC
        # cost can exceed the render time saved, while the in-process pipeline
        # already overlaps rendering with inference. Set
        # AGENT3_CAB_RENDER_WORKERS=1..4 where PDFium rendering is the bottleneck.
        self.render_workers = int(
            _cab_config.agent3_cab_render_workers
            if render_workers is None else render_workers
        )
        if not 0 <= self.render_workers <= 4:
            raise ValueError("CAB render workers must be between zero and four.")
        # The renderer starts its spawn pool lazily. PNG/injected-detector paths
        # do not allocate extra processes; all PDF pages share this one budget.
        self._renderer = CabPdfTileRenderer(
            workers=self.render_workers, max_tile_pixels=_cab_config.agent3_cab_max_tile_pixels,
        )
        if callable(configure):
            configure(self.workers, self.intra_op_threads)

    def close(self):
        try:
            self._pool.shutdown(wait=True)
        finally:
            self._renderer.close()

    def _detect_tiles(self, tiles, on_tile=None, page_number=None, debug=None):
        if self._batching_enabled():
            yield from self._detect_tiles_batched(tiles, on_tile, page_number, debug)
        else:
            yield from self._detect_tiles_parallel(tiles, on_tile, page_number)

    def _batching_enabled(self):
        if self.max_batch <= 1:
            return False
        # CPU execution is faster one tile at a time: the pool keeps its
        # sessions busy, while stacking tiles only adds copies.
        if getattr(self.detector, "device", "cpu") == "cpu":
            return False
        warmup = getattr(self.detector, "warmup", None)
        if callable(warmup):
            try:
                warmup()
            except Exception:
                return False
        if getattr(self.detector, "backend", "") == "cpu":
            return False
        return bool(getattr(self.detector, "supports_batching", False))

    @staticmethod
    def _render_next_tile(iterator, page_number):
        timings = []
        with timed(timings, "cab_tile_render", page_number=page_number) as trace:
            tile = next(iterator, None)
            if tile is not None:
                metadata, image = tile
                trace.update(row=metadata[0], column=metadata[1])
                return metadata, image, timings
        return None

    def _detect_tiles_parallel(self, tiles, on_tile=None, page_number=None):
        """Stream completed tiles through one bounded pool shared by every page."""
        def detect(tile):
            metadata, image, timings = tile
            try:
                if on_tile:
                    on_tile(metadata, "running")
                with timed(timings, "cab_tile_inference", page_number=page_number,
                           row=metadata[0], column=metadata[1]):
                    detections = self.detector.detect(image)
                if on_tile:
                    on_tile(metadata, "completed")
                return metadata, image.size, detections, timings
            except BaseException:
                if on_tile:
                    on_tile(metadata, "failed")
                raise
            finally:
                image.close()
                self._slots.release()
        iterator = iter(tiles)
        pending = set()
        exhausted = False
        try:
            while pending or not exhausted:
                while len(pending) < self.workers and not exhausted:
                    # Publish ready results instead of waiting for another
                    # page to return a slot while this page has active work.
                    if not self._slots.acquire(blocking=not pending):
                        break
                    tile = None
                    try:
                        tile = self._render_next_tile(iterator, page_number)
                        if tile is None:
                            exhausted = True
                            self._slots.release()
                            break
                        pending.add(self._pool.submit(detect, tile))
                    except BaseException:
                        if tile is not None:
                            tile[1].close()
                        self._slots.release()
                        raise
                if pending:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        yield future.result()
        finally:
            # Let every running worker release its image and admission slot.
            wait(pending)
            close = getattr(iterator, "close", None)
            if close:
                close()

    def _collect_tiles(self, iterator, limit, page_number, first_tile=None):
        batch = [first_tile] if first_tile is not None else []
        try:
            while len(batch) < limit:
                tile = self._render_next_tile(iterator, page_number)
                if tile is None:
                    break
                batch.append(tile)
        except BaseException:
            for _, image, _ in batch:
                image.close()
            raise
        return batch

    def _run_batch(self, batch, on_tile, page_number):
        timings = []
        images = [image for _, image, _ in batch]
        sizes = [image.size for image in images]
        try:
            if on_tile:
                for metadata, _image, _timings in batch:
                    on_tile(metadata, "running")
            with timed(timings, "cab_tile_inference", page_number=page_number,
                       batch_size=len(batch)):
                detect_batch = getattr(self.detector, "detect_batch", None)
                if type(self.detector) is OnnxRuntimeYoloDetector:
                    results = detect_batch(images, preprocess_executor=self._pool)
                elif callable(detect_batch):
                    results = detect_batch(images)
                else:
                    results = [self.detector.detect(image) for image in images]
                if len(results) != len(batch):
                    raise RuntimeError(
                        "CAB batch inference returned an unexpected result count."
                    )
        except BaseException:
            if on_tile:
                for metadata, _image, _timings in batch:
                    on_tile(metadata, "failed")
            raise
        finally:
            for image in images:
                image.close()
        if on_tile:
            for metadata, _image, _timings in batch:
                on_tile(metadata, "completed")
        return [
            (metadata, size, detections, [*render_timings, *timings])
            for (metadata, _image, render_timings), size, detections in zip(batch, sizes, results)
        ]

    def _record_memory_probe(self, before, after, count):
        # A warm allocator can reuse existing buffers, giving a small or
        # zero delta even when a larger batch would allocate new buffers.
        if before.available_vram is not None and after.available_vram is not None:
            used = before.available_vram - after.available_vram
            self._per_image_vram = max(self._per_image_vram, used // count)
        if before.process_rss is not None and after.process_rss is not None:
            used = after.process_rss - before.process_rss
            self._per_image_ram = max(self._per_image_ram, used // count)

    def _plan_batch_size(self, sample, *, maximum):
        if sample.available_ram is None or sample.available_vram is None:
            return 1
        if getattr(self.detector, "backend", "") == "cpu":
            return 1
        capacity = memory_probe.plan_batch_size(
            maximum=maximum, ratio=self.batch_memory_ratio,
            available=sample.available_ram, per_item=self._per_image_ram,
        )
        return memory_probe.plan_batch_size(
            maximum=capacity, ratio=self.batch_memory_ratio,
            available=sample.available_vram, per_item=self._per_image_vram,
        )

    def _batching_debug(self, sample, capacity):
        return {
            "max_batch": self.max_batch,
            "batch_size": capacity,
            "memory_ratio": self.batch_memory_ratio,
            "available_ram_bytes": sample.available_ram,
            "available_vram_bytes": sample.available_vram,
            "process_rss_bytes": sample.process_rss,
            "per_image_ram_bytes": self._per_image_ram,
            "per_image_vram_bytes": self._per_image_vram,
        }

    def _detect_tiles_batched(self, tiles, on_tile, page_number, debug):
        iterator = iter(tiles)
        maximum = min(2, self.max_batch)
        prefetched = None
        try:
            while True:
                with self._pipeline_slots:
                    capacity = self._plan_batch_size(memory_probe.sample_memory(), maximum=maximum)
                    first_tile = None
                    if prefetched is not None:
                        try:
                            first_tile = prefetched.result()
                        finally:
                            prefetched = None
                            self._prefetch_slot.release()
                        if first_tile is None:
                            break
                    batch = self._collect_tiles(iterator, capacity, page_number, first_tile)
                    del first_tile
                    if not batch:
                        break
                    if len(batch) == capacity and self._prefetch_slot.acquire(blocking=False):
                        try:
                            prefetched = self._pool.submit(self._render_next_tile, iterator, page_number)
                        except BaseException:
                            self._prefetch_slot.release()
                            for _, image, _ in batch:
                                image.close()
                            raise
                    outputs = []
                    try:
                        with self._batch_lock:
                            # A concurrent forward pass can change the memory
                            # budget while PDFium is preparing this batch.
                            while batch:
                                before = memory_probe.sample_memory()
                                limit = self._plan_batch_size(before, maximum=capacity)
                                if debug is not None:
                                    debug["batching"] = self._batching_debug(before, limit)
                                current, batch = batch[:limit], batch[limit:]
                                outputs.extend(self._run_batch(current, on_tile, page_number))
                                self._record_memory_probe(before, memory_probe.sample_memory(), len(current))
                    finally:
                        for _, image, _ in batch:
                            image.close()
                yield from outputs
                maximum = self.max_batch
        finally:
            if prefetched is not None:
                try:
                    with suppress(BaseException):
                        if not prefetched.cancel():
                            tile = prefetched.result()
                            if tile is not None:
                                tile[1].close()
                finally:
                    self._prefetch_slot.release()
            close = getattr(iterator, "close", None)
            if close:
                close()

    @staticmethod
    def _page_boxes(detections, bounds, size):
        """Restore one tile's detections to preview-page coordinates."""
        left, top, right, bottom = bounds
        sx, sy = (right - left) / size[0], (bottom - top) / size[1]
        boxes = []
        for detection in detections:
            box = detection.box
            boxes.append((
                BoundingBox(left + box.x1 * sx, top + box.y1 * sy,
                            left + box.x2 * sx, top + box.y2 * sy),
                float(detection.confidence),
            ))
        return boxes

    def _finish_tiles(self, rounds, width, height, debug, on_tile=None, page_number=None, *, plan=None):
        boxes = []
        timings = []
        if debug is not None:
            debug["tiles"] = []
            debug.update(workers=self.workers, intra_op_threads=self.intra_op_threads,
                         cpu_threads=self.workers * self.intra_op_threads,
                         available_memory_at_start_bytes=self.available_memory_bytes,
                         timings=timings)
        # Completion order drives progress; stable grid order drives geometry.
        completed = {}
        for tiles in rounds:
            with closing(self._detect_tiles(tiles, on_tile, page_number, debug)) as outputs:
                for (row, column, bounds), size, detections, tile_timings in outputs:
                    key = row, column
                    completed[key] = self._page_boxes(detections, bounds, size)
                    if plan is not None and completed[key]:
                        plan.follow(key, completed[key])
                    if debug is not None:
                        debug["tiles"].append({"row": row, "column": column,
                            "page_bounds": list(bounds), "input_size": list(size),
                            "detection_count": len(detections), "timings": tile_timings})
        for key in sorted(completed):
            boxes.extend(completed[key])
        if debug is not None:
            debug["tiles"].sort(key=lambda tile: (tile["row"], tile["column"]))
        tolerance = cab_pixel_tolerance(width, height)
        # Detection length/thickness drive every scale below, so page size and
        # preview resolution never have to be tuned separately.
        body, thickness = _box_scale(boxes)
        # Positions of one stroke vary by more than a page pixel, so merging at
        # the page tolerance would keep several copies of the same line.
        link = max(tolerance, thickness * self.link_bodies)
        angle_tolerance = self._angle_tolerance
        with timed(timings, "cab_orientation", page_number=page_number):
            oriented = _orient_segments(boxes, tolerance)
        with timed(timings, "cab_segment_merge", page_number=page_number):
            merged = merge_cab_segments(oriented, link, angle_tolerance_deg=angle_tolerance)
        with timed(timings, "cab_gap_bridge", page_number=page_number):
            bridged = bridge_collinear_gaps(
                merged, link, max(body * self.gap_bodies, link),
                angle_tolerance_deg=angle_tolerance,
            )
            # Consolidate straight runs before placing junctions on their final geometry.
            runs = merge_cab_segments(bridged, link, angle_tolerance_deg=angle_tolerance)
        with timed(timings, "cab_junction_bridge", page_number=page_number):
            junction_gap = max(tolerance, body * self.junction_bodies)
            runs = prune_junction_fragments(
                runs, junction_gap, stroke=link, angle_tolerance_deg=angle_tolerance,
            )
            rejected: list[float] | None = [] if debug is not None else None
            junctions = bridge_junction_gaps(
                runs, junction_gap, tolerance=tolerance, end_margin=link,
                collinear_tolerance=link, angle_tolerance_deg=angle_tolerance,
                rejected=rejected,
            )
            result = bridge_corner_gaps(
                junctions, junction_gap, tolerance=tolerance, end_margin=link,
                angle_tolerance_deg=angle_tolerance,
            )
        if debug is not None:
            debug.update(
                # One segment per detection, kept under the historical key that
                # the debug export contract already publishes.
                raw_segment_count=len(boxes),
                oriented_segment_count=len(oriented),
                bridged_gap_count=len(bridged) - len(merged),
                junction_gap_pixels=junction_gap,
                junction_segment_count=len(junctions) - len(runs),
                corner_segment_count=len(result) - len(junctions),
                junction_rejected_gaps_pixels=sorted(round(span, 2) for span in (rejected or ())),
                merged_segment_count=len(result),
                merge_tolerance_pixels=link,
                detection_length_pixels=body,
                detection_thickness_pixels=thickness,
            )
        return result

    def detect(self, png_bytes: bytes, *, debug=None, on_tile=None, page_number=None) -> tuple[CabSegment, ...]:
        with Image.open(BytesIO(png_bytes)) as source:
            image = source.convert("RGB")
        try:
            width, height = image.size
            def tiles():
                for row in range(self.rows):
                    for column in range(self.columns):
                        bounds = (max(0, int((column - .05) * width / self.columns)),
                                  max(0, int((row - .05) * height / self.rows)),
                                  min(width, int((column + 1.05) * width / self.columns)),
                                  min(height, int((row + 1.05) * height / self.rows)))
                        yield (row, column, bounds), image.crop(bounds)
            return self._finish_tiles((tiles(),), width, height, debug, on_tile, page_number)
        finally:
            image.close()

    def _cache_path(self, page, tracker_boxes):
        directory = page.preprocessed.get("_cache_dir")
        if not directory or not self._cache_enabled:
            return None
        try:
            files = []
            for path in (Path(page.pdf_path), Path(self.model_path)):
                info = path.stat()
                files.append((str(path.resolve()), info.st_size, info.st_mtime_ns))
        except OSError:
            return None
        key = (files, page.page_number, hashlib.sha256(page.png_bytes).digest(),
               self._cab_config, self.columns, self.rows, self.overlap, self.dpi,
               self.confidence, self.iou, self.max_det, self.gap_bodies, self.link_bodies,
               self.junction_bodies, self._angle_tolerance,
               getattr(self.detector, "device", None), tracker_boxes)
        digest = hashlib.sha256(repr(key).encode()).hexdigest()
        return Path(directory) / f"{page.page_number}.{digest}.cab.json"

    def detect_page(self, page, *, debug=None, on_tile=None, tracker_boxes=()) -> tuple[CabSegment, ...]:
        if not page.pdf_path:
            return self.detect(page.png_bytes, debug=debug, on_tile=on_tile, page_number=page.page_number)
        cache = self._cache_path(page, tracker_boxes)
        if cache is not None:
            try:
                payload = json.loads(cache.read_bytes())
                segments = tuple(CabSegment(tuple(start), tuple(end)) for start, end in payload["segments"])
            except (OSError, KeyError, ValueError, TypeError, IndexError):
                pass
            else:
                if debug is not None:
                    debug.update(cache_hit=True, merged_segment_count=len(segments), tiles=[], timings=[])
                return segments
        segments = self._detect_pdf(page, debug, on_tile, tracker_boxes)
        if cache is not None:
            temporary = cache.with_suffix(f".{uuid4().hex}.tmp")
            try:
                temporary.write_text(json.dumps({"segments": [(s.start, s.end) for s in segments]}),
                                     encoding="utf-8")
                temporary.replace(cache)
            except OSError:
                with suppress(OSError):
                    temporary.unlink(missing_ok=True)
        return segments

    def _detect_pdf(self, page, debug, on_tile, tracker_boxes):
        import math
        import pypdfium2 as pdfium
        from ..pdf_rendering import _RENDER_LOCK
        with Image.open(BytesIO(page.png_bytes)) as source:
            output_width, output_height = source.size
        scale = self.dpi / 72.0
        with _RENDER_LOCK:
            document = pdfium.PdfDocument(page.pdf_path)
        pdf_page = None
        try:
            with _RENDER_LOCK:
                pdf_page = document[page.page_number - 1]
                width = math.ceil(pdf_page.get_width() * scale)
                height = math.ceil(pdf_page.get_height() * scale)
            render_stats = {} if debug is not None else None
            if debug is not None:
                debug["native_page_size"] = [width, height]
                debug["rendering"] = render_stats
            from .cab_rendering import CabTilePlan
            geometry = dict(width=width, height=height, output_width=output_width,
                            output_height=output_height, columns=self.columns, rows=self.rows,
                            scale=scale, overlap=self.overlap)
            plan = CabTilePlan(tracker_boxes, self._cab_config.agent3_cab_hull_padding_ratio,
                               max_tile_pixels=self._cab_config.agent3_cab_max_tile_pixels, **geometry)
            if debug is not None:
                debug.update(hull_padding_pixels=plan.padding, initial_tile_count=len(plan.pending),
                             tracker_box_count=len(tracker_boxes), tile_rounds=[])

            def rounds():
                while plan.pending:
                    selected = plan.take()
                    if debug is not None:
                        debug["selected_tile_count"] = len(plan.visited)
                        debug["tile_rounds"].append(len(selected))
                    yield self._renderer.iter_tiles(
                        page.pdf_path, page.page_number, pdf_page=pdf_page,
                        stats=render_stats, selected=selected, **geometry,
                    )

            return self._finish_tiles(rounds(), output_width, output_height, debug, on_tile,
                                      page.page_number, plan=plan)
        finally:
            with _RENDER_LOCK:
                if pdf_page is not None:
                    pdf_page.close()
                document.close()


def _box_scale(boxes):
    """Return the typical detection length and thickness for one page."""
    if not boxes:
        return 1.0, 1.0
    lengths = sorted(max(box.x2 - box.x1, box.y2 - box.y1) for box, _ in boxes)
    thicknesses = sorted(min(box.x2 - box.x1, box.y2 - box.y1) for box, _ in boxes)
    return max(1.0, median(lengths)), max(1.0, median(thicknesses))


def _merge_positions(boxes, radius):
    """Collapse overlapping tile and stride duplicates into one position."""
    grid = {}
    positions = []
    owners = [0] * len(boxes)
    for index, (box, confidence) in enumerate(boxes):
        center_x = (box.x1 + box.x2) / 2.0
        center_y = (box.y1 + box.y2) / 2.0
        column, row = floor(center_x / radius), floor(center_y / radius)
        target = None
        for offset_x in (-1, 0, 1):
            for offset_y in (-1, 0, 1):
                for candidate in grid.get((column + offset_x, row + offset_y), ()):
                    position = positions[candidate]
                    if hypot(position[0] - center_x, position[1] - center_y) <= radius:
                        target = candidate
                        break
                if target is not None:
                    break
            if target is not None:
                break
        if target is None:
            owners[index] = len(positions)
            positions.append([center_x, center_y, confidence, [index]])
            grid.setdefault((column, row), []).append(len(positions) - 1)
        else:
            owners[index] = target
            position = positions[target]
            position[3].append(index)
            position[2] = max(position[2], confidence)
    return positions, owners


def _principal_direction(points):
    """Return the longest axis of a point set, or None when it is a point."""
    count = len(points)
    if count < 2:
        return None
    mean_x = sum(point[0] for point in points) / count
    mean_y = sum(point[1] for point in points) / count
    sxx = sum((point[0] - mean_x) ** 2 for point in points)
    syy = sum((point[1] - mean_y) ** 2 for point in points)
    sxy = sum((point[0] - mean_x) * (point[1] - mean_y) for point in points)
    if abs(sxy) <= 1e-12:
        return (1.0, 0.0) if sxx >= syy else (0.0, 1.0)
    angle = 0.5 * atan2(2.0 * sxy, sxx - syy)
    return cos(angle), sin(angle)


def _local_direction(origin, positions, neighbours, inlier):
    """Pick the direction on which the most neighbouring samples line up."""
    offsets = [
        (span, index, positions[index][0] - origin[0], positions[index][1] - origin[1])
        for span, index in neighbours
    ]
    best = None
    for span, _index, delta_x, delta_y in offsets:
        unit_x, unit_y = delta_x / span, delta_y / span
        count = 0
        support = 0.0
        spread = 0.0
        for other_span, other, other_x, other_y in offsets:
            if abs(-unit_y * other_x + unit_x * other_y) > inlier:
                continue
            count += 1
            support += positions[other][2]
            spread = max(spread, other_span)
        score = (count, support, spread)
        if best is None or score > best[0]:
            best = (score, (unit_x, unit_y))
    if best is None or best[0][0] < 2:
        return None
    direction = best[1]
    # Refine on the samples that supported the vote: a total least squares fit
    # removes the quantisation of the single neighbour that won it.
    for _pass in range(2):
        unit_x, unit_y = direction
        points = [(origin[0], origin[1])]
        for _span, other, other_x, other_y in offsets:
            if abs(-unit_y * other_x + unit_x * other_y) <= inlier:
                points.append((positions[other][0], positions[other][1]))
        if len(points) < 3:
            break
        refined = _principal_direction(points)
        if refined is None:
            break
        direction = refined
    return direction


def _position_directions(positions, near, far, inlier):
    """Fit one local direction per sample position from its neighbours."""
    cell = max(1.0, far)
    grid = {}
    for index, position in enumerate(positions):
        grid.setdefault(
            (floor(position[0] / cell), floor(position[1] / cell)), []
        ).append(index)
    directions = [None] * len(positions)
    for index, position in enumerate(positions):
        column, row = floor(position[0] / cell), floor(position[1] / cell)
        neighbours = []
        for offset_x in (-1, 0, 1):
            for offset_y in (-1, 0, 1):
                for other in grid.get((column + offset_x, row + offset_y), ()):
                    if other == index:
                        continue
                    span = hypot(
                        positions[other][0] - position[0],
                        positions[other][1] - position[1],
                    )
                    if near <= span <= far:
                        neighbours.append((span, other))
        if len(neighbours) < 2:
            continue
        neighbours.sort()
        directions[index] = _local_direction(
            position, positions, neighbours[:12], inlier
        )
    return directions


def _orient_segments(boxes, tolerance):
    """Turn axis-aligned detections into segments that carry a real direction.

    A CAB run is sampled many times and every sample is an axis-aligned box
    whose centre sits on the run. Fitting a line through neighbouring centres
    therefore recovers the run direction at any angle. The CAB symbol tick
    marks, background hatch and every other page element only change how large
    a box is, never where its centre lies, so this step reads no pixel at all.
    """
    if not boxes:
        return ()
    length, _thickness = _box_scale(boxes)
    radius = max(1.0, length * 0.4)
    positions, owners = _merge_positions(boxes, radius)
    directions = _position_directions(
        positions,
        radius,
        max(radius * 2.0, length * 4.0),
        max(2.0, tolerance * 1.5),
    )
    segments = []
    for index, (box, _confidence) in enumerate(boxes):
        width = box.x2 - box.x1
        height = box.y2 - box.y1
        if width <= 0.0 and height <= 0.0:
            continue
        direction = directions[owners[index]]
        if direction is None:
            # A sample with no neighbours carries no direction of its own; keep
            # the axis-aligned centre line this pipeline used before.
            if width >= height:
                start = (box.x1, box.y1 + height / 2.0)
                end = (box.x2, box.y1 + height / 2.0)
            else:
                start = (box.x1 + width / 2.0, box.y1)
                end = (box.x1 + width / 2.0, box.y2)
            if start != end:
                segments.append(CabSegment(start, end))
            continue
        unit_x, unit_y = direction
        half = (width * abs(unit_x) + height * abs(unit_y)) / 2.0
        if half <= 1e-9:
            continue
        center_x = box.x1 + width / 2.0
        center_y = box.y1 + height / 2.0
        segments.append(CabSegment(
            (center_x - unit_x * half, center_y - unit_y * half),
            (center_x + unit_x * half, center_y + unit_y * half),
        ))
    return tuple(segments)


def _cluster_preview(page_number, index, crop, ratio):
    from .drawing_ocr import png_bytes

    size = tuple(max(1, round(v * ratio)) for v in crop.image.size)
    with crop.image.resize(size, Image.Resampling.LANCZOS) as small:
        return PageRegionImage(f"p{page_number}:cluster-region:{index}",
                               crop.bounds, *size, png_bytes(small))


class CompositeLynxPageProvider:
    def __init__(
        self,
        cluster_boxes: ClusterBoxProvider | None = None,
        scale: PageScaleProvider | None = None,
        cab: TiledCabDetector | None = None,
        regions: ClusterRegionProvider | None = None,
        page_scales: tuple[DrawingScale, ...] = (),
        region_dpi: int | None = None,
    ):
        _agent3_runtime_config = Agent3RuntimeConfig.from_env()
        region_dpi = _agent3_runtime_config.agent3_cluster_preview_dpi if region_dpi is None else region_dpi
        self.cluster_boxes, self.scale, self.cab = cluster_boxes, scale, cab
        self.regions = regions
        self.page_scales = {scale.page_number: scale for scale in page_scales}
        self.region_dpi = region_dpi
        self.on_step = None
        self.on_partial = None
        self._branches = ThreadPoolExecutor(max_workers=_agent3_runtime_config.agent3_lynx_branch_workers, thread_name_prefix="lynx-branch")
        self._local = ThreadPoolExecutor(max_workers=_agent3_runtime_config.agent3_lynx_local_workers, thread_name_prefix="lynx-local")
        self._cab_pool = ThreadPoolExecutor(max_workers=_agent3_runtime_config.agent3_cab_page_workers,
                                            thread_name_prefix="lynx-cab")
        if hasattr(cluster_boxes, "on_region"):
            def region_progress(number, done, total, status):
                if self.on_step:
                    self.on_step(Agent3ProgressUpdate("lynx_regions", "progress", number,
                        f"{done}/{total} regions; last {status}", f"lynx_regions:{number}",
                        fraction=done / (total + 1)))
            cluster_boxes.on_region = region_progress
        if hasattr(cluster_boxes, "on_partial"):
            cluster_boxes.on_partial = lambda evidence: self.on_partial(evidence) if self.on_partial else None

    def close(self):
        self._branches.shutdown(wait=True, cancel_futures=True)
        self._local.shutdown(wait=True, cancel_futures=True)
        self._cab_pool.shutdown(wait=True, cancel_futures=True)
        close = getattr(self.cluster_boxes, "close", None)
        if callable(close):
            close()
        close = getattr(self.cab, "close", None)
        if callable(close):
            close()

    def _step(self, page, step, status, detail="", *, fraction=None):
        if self.on_step is not None:
            self.on_step(Agent3ProgressUpdate(step, status, page.page_number, detail,
                                             f"{step}:{page.page_number}", fraction=fraction))

    @contextmanager
    def _stage(self, page, step, timings):
        self._step(page, step, "running")
        try:
            with timed(timings, step, page_number=page.page_number):
                yield
        except BaseException:
            self._step(page, step, "failed")
            raise
        else:
            self._step(page, step, "completed")

    def recognize(self, page, *, tracker_boxes=None) -> LynxPageEvidence:
        with Image.open(BytesIO(page.png_bytes)) as image:
            width, height = image.size
        diagnostics, provider_debug = [], {
            "cluster_padding_fraction_per_side": 0.1,
            "cluster_preview_dpi": self.region_dpi,
            "timings": [],
        }
        known_scale = self.page_scales.get(page.page_number)

        def scale_branch():
            if known_scale is not None or self.scale is None:
                self._step(page, "scale_recognition", "completed")
                return known_scale, None
            from .scale_recognition import GraphicScaleProvider
            with self._stage(page, "scale_recognition", provider_debug["timings"]):
                if isinstance(self.scale, GraphicScaleProvider):
                    provider_debug["scale_recognition"] = debug = {}
                    return self.scale.recognize_with_region(page, debug=debug)
                return self.scale.recognize(page), None

        def cab_branch():
            if self.cab is None:
                self._step(page, "cab_detection", "completed")
                return ()
            with self._stage(page, "cab_detection", provider_debug["timings"]):
                if isinstance(self.cab, TiledCabDetector):
                    provider_debug["cab_detection"] = debug = {
                        "model_path": self.cab.model_path, "confidence": self.cab.confidence,
                        "max_det_requested_per_tile": self.cab.max_det, "dpi": self.cab.dpi,
                        "columns": self.cab.columns, "rows": self.cab.rows,
                        "overlap_pixels": self.cab.overlap,
                        "source": "native_pdf" if page.pdf_path else "page_png",
                        "coordinates": "original_page_pixels",
                    }
                    progress_lock = Lock()
                    finished = 0
                    fraction = 0.0
                    def on_tile(metadata, status):
                        nonlocal finished, fraction
                        row, column, _ = metadata
                        task_id = f"cab-tile:{page.page_number}:{row}:{column}"
                        if self.on_step:
                            self.on_step(Agent3ProgressUpdate("cab_tile", status, page.page_number,
                                f"Tile {row + 1},{column + 1}", task_id, task_id=task_id))
                        if status in {"completed", "failed"}:
                            with progress_lock:
                                finished += 1
                                total = debug.get("selected_tile_count", self.cab.columns * self.cab.rows)
                                fraction = max(fraction, finished / (total + 1))
                                self._step(page, "cab_detection", "progress",
                                    f"{finished}/{total} tiles; {self.cab.workers} workers "
                                    f"× {self.cab.intra_op_threads} CPU threads",
                                    # Segment merging follows tile inference.
                                    fraction=fraction)
                    boxes = tracker_boxes.result() if tracker_boxes is not None else ()
                    return self.cab.detect_page(page, debug=debug, on_tile=on_tile, tracker_boxes=boxes)
                return self.cab.detect_page(page)

        # Only CAB needs the local array boxes. Neither branch waits for OCR.
        scale_future = self._branches.submit(scale_branch)
        cab_future = self._cab_pool.submit(cab_branch)
        regions = ()
        if self.regions is not None:
            try:
                from .page_regions import YoloPageRegionProvider, expand_cluster_regions
                with self._stage(page, "cluster_region_detection", provider_debug["timings"]):
                    if isinstance(self.regions, YoloPageRegionProvider):
                        provider_debug["cluster_region_detection"] = region_debug = {}
                        raw_regions = self.regions.recognize(page, debug=region_debug)
                    else:
                        raw_regions = self.regions.recognize(page)
                        provider_debug["raw_cluster_regions"] = [
                            [box.x1, box.y1, box.x2, box.y2] for box in raw_regions]
                regions = expand_cluster_regions(raw_regions, width, height)
            except Exception as exc:
                diagnostics.append(LynxDiagnostic.from_exception("cluster", exc))

        from .lynx_cluster_adapter import RecognizedClusterBoxProvider
        from .drawing_ocr import png_bytes
        reuse = (page.pdf_path and isinstance(self.cluster_boxes, RecognizedClusterBoxProvider)
                 and self.region_dpi <= self.cluster_boxes.dpi)
        previews = {}

        def save_preview(index, crop):
            try:
                preview = _cluster_preview(page.page_number, index, crop, self.region_dpi / self.cluster_boxes.dpi)
            except Exception:
                # Preview failure must never prevent recognition. Retry natively below.
                return
            previews[index] = preview

        def boxes_branch():
            with self._stage(page, "lynx_regions", provider_debug["timings"]):
                if reuse:
                    return self.cluster_boxes.recognize(page, regions=regions, on_crop=save_preview)
                if self.cluster_boxes is not None:
                    return self.cluster_boxes.recognize(page, regions=regions)
                return LynxPageEvidence(page.page_number, width, height)

        def render_previews():
            from .lynx_cluster_adapter import unique_regions
            from .page_regions import render_page_crop
            images, errors = [], []
            for index, region in enumerate(unique_regions(regions), 1):
                if index in previews:
                    images.append(previews[index])
                    continue
                try:
                    crop = render_page_crop(page, region, dpi=self.region_dpi, padding=0)
                    try:
                        images.append(PageRegionImage(
                            f"p{page.page_number}:cluster-region:{index}", crop.bounds,
                            crop.image.width, crop.image.height, png_bytes(crop.image)))
                    finally:
                        crop.image.close()
                except Exception as exc:
                    errors.append(LynxDiagnostic.from_exception("preview", exc))
            return tuple(images), errors

        def previews_branch():
            with self._stage(page, "cluster_previews", provider_debug["timings"]):
                return render_previews()

        boxes_future = self._branches.submit(boxes_branch)
        previews_future = None if reuse else self._local.submit(previews_branch)
        evidence = LynxPageEvidence(page.page_number, width, height)
        try:
            evidence = boxes_future.result()
        except Exception as exc:
            diagnostics.append(LynxDiagnostic.from_exception("label_box", exc))
        if reuse:
            provider_debug["reused_preview_count"] = len(previews)
            images, preview_errors = previews_branch()
        else:
            images, preview_errors = previews_future.result()
        diagnostics.extend(preview_errors)
        if regions:
            evidence = replace(evidence, cluster_regions=regions)
        if not evidence.region_images:
            evidence = replace(evidence, region_images=images)
        try:
            scale, scale_region = scale_future.result()
            if evidence.scale is None:
                evidence = replace(
                    evidence,
                    scale=scale,
                    scale_region=scale_region if scale is not None else None,
                )
        except Exception as exc:
            diagnostics.append(LynxDiagnostic.from_exception("scale", exc))
        try:
            segments = cab_future.result()
            if not evidence.cab_segments:
                evidence = replace(evidence, cab_segments=segments)
        except Exception as exc:
            diagnostics.append(LynxDiagnostic.from_exception("cab", exc))
        return replace(evidence, diagnostics=(*evidence.diagnostics, *diagnostics),
                       debug={**evidence.debug, **provider_debug})


def default_lynx_provider(*, page_scales: tuple[DrawingScale, ...] = ()):
    from .drawing_ocr import DrawingOcr
    from .lynx_cluster_adapter import RecognizedClusterBoxProvider
    from .page_regions import YoloPageRegionProvider
    from .scale_recognition import GraphicScaleProvider

    _agent3_runtime_config = Agent3RuntimeConfig.from_env()
    _cab_config = CabConfig.from_env()
    fixture = _agent3_runtime_config.agent3_lynx_evidence_path.strip()
    if fixture:
        return JsonLynxPageProvider(fixture)
    model_dir = bundled_yolo_model_dir()
    # The CAB weights ship with the program, like the Cluster and Scale models.
    # AGENT3_CAB_MODEL_PATH only overrides them while comparing exports.
    model_path = (
        _cab_config.agent3_cab_model_path.strip()
        or model_dir / CAB_MODEL_FILENAME
    )
    ocr = DrawingOcr()
    # Scale ticks retain their independent high-resolution crop;
    # both resolutions come from the typed runtime configuration.
    cluster_crop_dpi = int(_agent3_runtime_config.agent3_cluster_crop_dpi)
    scale_crop_dpi = int(_agent3_runtime_config.agent3_lynx_crop_dpi)
    return CompositeLynxPageProvider(
        region_dpi=int(_agent3_runtime_config.agent3_cluster_preview_dpi),
        cluster_boxes=RecognizedClusterBoxProvider(ocr, dpi=cluster_crop_dpi),
        regions=YoloPageRegionProvider(
            _agent3_runtime_config.agent3_cluster_model_path or model_dir / CLUSTER_MODEL_FILENAME,
            label="Cluster",
        ),
        scale=GraphicScaleProvider(YoloPageRegionProvider(
            _agent3_runtime_config.agent3_scale_model_path or model_dir / SCALE_MODEL_FILENAME,
            label="Scale",
        ), ocr, dpi=scale_crop_dpi),
        page_scales=page_scales,
        cab=TiledCabDetector(model_path, config=_cab_config),
    )
