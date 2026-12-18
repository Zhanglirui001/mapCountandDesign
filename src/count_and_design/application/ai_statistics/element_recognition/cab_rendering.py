"""Bounded, pixel-exact CAB PDF rendering in independent PDFium processes.

Do not replace these per-tile renders with a wider band followed by PIL crops:
PDFium's antialiasing can depend on the clipping bitmap. Even the overlap of two
legacy tiles can contain different pixel values for the same global location.
Independent spawn workers preserve each original viewport while avoiding the
single process's PDFium lock as a rendering throughput bottleneck.
"""
from __future__ import annotations

from count_and_design.application.config import CabConfig

from collections import deque
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
import math
import multiprocessing
from pathlib import Path
from threading import BoundedSemaphore, Lock
from typing import Any

from PIL import Image
import pypdfium2 as pdfium

from ..pdf_rendering import _RENDER_LOCK


_worker_document: Any = None
_worker_page: Any = None
_worker_path: str | None = None
_worker_page_number: int | None = None


def _crop_points(value: int, scale: float) -> float:
    return (value - 0.5) / scale if value > 0 else 0.0


def _render_region(pdf_page: Any, bounds: tuple[int, int, int, int], *,
                   width: int, height: int, scale: float) -> Image.Image:
    left, top, right, bottom = bounds
    with _RENDER_LOCK:
        bitmap = pdf_page.render(scale=scale, crop=(
            _crop_points(left, scale), _crop_points(height - bottom, scale),
            _crop_points(width - right, scale), _crop_points(top, scale),
        ))
        try:
            view = bitmap.to_pil()
            try:
                image = view.copy()
            finally:
                view.close()
        finally:
            bitmap.close()
    if image.size != (right - left, bottom - top):
        image.close()
        raise ValueError("CAB native dimensions do not match the PDFium page at this scale.")
    return image


def _tile_specs(*, width: int, height: int, output_width: int, output_height: int,
                columns: int, rows: int, scale: float, overlap: int, max_tile_pixels: int):
    for name, value in (("width", width), ("height", height),
                        ("output_width", output_width), ("output_height", output_height),
                        ("columns", columns), ("rows", rows)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"CAB {name} must be a positive integer.")
    if not isinstance(overlap, int) or isinstance(overlap, bool) or overlap < 0:
        raise ValueError("CAB overlap must be a non-negative integer.")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("CAB scale must be finite and positive.")
    for row in range(min(rows, height)):
        top = max(0, round(row * height / rows) - overlap)
        bottom = min(height, round((row + 1) * height / rows) + overlap)
        for column in range(min(columns, width)):
            left = max(0, round(column * width / columns) - overlap)
            right = min(width, round((column + 1) * width / columns) + overlap)
            if (right - left) * (bottom - top) > max_tile_pixels:
                raise ValueError(f"CAB tile exceeds {max_tile_pixels:,} pixels; increase tile rows/columns.")
            if right <= left or bottom <= top:
                raise ValueError("CAB tile bounds must have positive area.")
            bounds = (left * output_width / width, top * output_height / height,
                      right * output_width / width, bottom * output_height / height)
            yield (row, column, bounds), (left, top, right, bottom)


def array_boxes(detections):
    """Require both classes to avoid inferring an array from isolated symbols."""
    groups = {"node": [], "tracker": []}
    for label, box in detections:
        group = groups.get(label.casefold())
        if group is not None and all(math.isfinite(v) for v in box.to_tuple()):
            if box.x1 < box.x2 and box.y1 < box.y2:
                group.append(box)
    return tuple(groups["node"] + groups["tracker"]) if all(groups.values()) else ()


class CabTilePlan:
    """Select native viewports, then follow detections across tile seams."""

    def __init__(self, boxes, padding_ratio, **geometry):
        self.bounds = {(r, c): bounds for (r, c, bounds), _ in _tile_specs(**geometry)}
        self.pending = set(self.bounds)
        self.padding = padding_ratio * max(geometry["output_width"], geometry["output_height"])
        if boxes:
            import cv2
            import numpy as np

            points = [(x, y) for box in boxes for x in (box.x1, box.x2) for y in (box.y1, box.y2)]
            hull = cv2.convexHull(np.asarray(points, dtype=np.float32))
            pad = self.padding
            hits = set()
            for key, (left, top, right, bottom) in self.bounds.items():
                # Intersecting a padded viewport is equivalent to expanding
                # the hull by a square of the same radius in page coordinates.
                rect = np.asarray([
                    (left - pad, top - pad), (right + pad, top - pad),
                    (right + pad, bottom + pad), (left - pad, bottom + pad),
                ], dtype=np.float32)
                if cv2.intersectConvexConvex(hull, rect)[0] > 0:
                    hits.add(key)
            if hits:
                self.pending = hits
        self.visited = set()

    def take(self):
        batch, self.pending = self.pending, set()
        self.visited.update(batch)
        return batch

    def follow(self, key, boxes):
        """Touching a neighbour's overlap requests its full, unmodified viewport."""
        row, column = key
        for r in range(row - 1, row + 2):
            for c in range(column - 1, column + 2):
                other = (r, c)
                if other in self.visited or other in self.pending or other not in self.bounds:
                    continue
                left, top, right, bottom = self.bounds[other]
                if any(box.x1 <= right and box.x2 >= left and box.y1 <= bottom and box.y2 >= top
                       for box, _ in boxes):
                    self.pending.add(other)


def _init_stats(stats: dict | None, mode: str, workers: int) -> None:
    if stats is not None:
        # A page shares these counters across all frontier rounds.
        stats.update(mode=mode, process_workers=workers)
        for field in ("render_calls", "native_tile_count", "peak_tile_pixels"):
            stats.setdefault(field, 0)


def _record_render(stats: dict | None, bounds: tuple[int, int, int, int]) -> None:
    if stats is not None:
        left, top, right, bottom = bounds
        stats["render_calls"] += 1
        stats["peak_tile_pixels"] = max(stats["peak_tile_pixels"], (right-left)*(bottom-top))


def iter_cab_pdf_tiles(
    pdf_page: Any, *, width: int, height: int, output_width: int, output_height: int,
    columns: int, rows: int, scale: float, overlap: int,
    selected=None, stats: dict | None = None, max_tile_pixels: int | None = None,
) -> Iterator[tuple[tuple[int, int, tuple[float, float, float, float]], Image.Image]]:
    """Exact legacy fallback; the caller owns its page and all yielded images.

    No band optimization is performed: real PDFium counterexamples preclude
    a general pixel-equivalence guarantee. No tile is rescaled or whole-page
    intermediate allocated. Use CabPdfTileRenderer for bounded process parallelism.
    """
    _init_stats(stats, "per_tile", 0)
    if max_tile_pixels is None:
        max_tile_pixels = CabConfig.from_env().agent3_cab_max_tile_pixels
    for metadata, bounds in _tile_specs(
        width=width, height=height, output_width=output_width, output_height=output_height,
        columns=columns, rows=rows, scale=scale, overlap=overlap, max_tile_pixels=max_tile_pixels,
    ):
        if selected is not None and metadata[:2] not in selected:
            continue
        image = _render_region(pdf_page, bounds, width=width, height=height, scale=scale)
        _record_render(stats, bounds)
        if stats is not None:
            stats["native_tile_count"] += 1
        yield metadata, image


def _close_worker_cache() -> None:
    global _worker_document, _worker_page, _worker_path, _worker_page_number
    with _RENDER_LOCK:
        if _worker_page is not None:
            _worker_page.close()
            _worker_page = None
        if _worker_document is not None:
            _worker_document.close()
            _worker_document = None
        _worker_path = _worker_page_number = None


def _initialize_worker() -> None:
    # multiprocessing finalizers run during normal spawned-worker shutdown.
    from multiprocessing.util import Finalize
    from ..process_task import watch_parent

    watch_parent()
    Finalize(None, _close_worker_cache, exitpriority=10)


def _cached_worker_page(path: str, page_number: int):
    global _worker_document, _worker_page, _worker_path, _worker_page_number
    with _RENDER_LOCK:
        if _worker_path != path:
            # Do not recurse through _close_worker_cache's non-reentrant lock.
            if _worker_page is not None:
                _worker_page.close()
                _worker_page = None
            if _worker_document is not None:
                _worker_document.close()
                _worker_document = None
            _worker_path = _worker_page_number = None
            _worker_document = pdfium.PdfDocument(path)
            _worker_path = path
        if _worker_page_number != page_number:
            if _worker_page is not None:
                _worker_page.close()
                _worker_page = None
            _worker_page_number = None
            _worker_page = _worker_document[page_number - 1]
            _worker_page_number = page_number
        return _worker_page


def _render_tile_worker(path: str, page_number: int, bounds: tuple[int, int, int, int],
                        width: int, height: int, scale: float):
    page = _cached_worker_page(path, page_number)
    image = _render_region(page, bounds, width=width, height=height, scale=scale)
    try:
        # Raw owned pixels avoid PNG encoding/decoding and native handles over
        # IPC. At most `workers` submitted tasks retain payloads in the parent.
        return image.mode, image.size, image.tobytes()
    finally:
        image.close()


class CabPdfTileRenderer:
    """Share a bounded spawn pool across CAB pages; workers=0 is exact local mode.

    The submission budget covers queued/running/completed-but-unconsumed futures
    across ALL iterators, not just one page. Yielded PIL images belong to callers
    and need not be closed before advancing or closing the iterator.
    """

    def __init__(self, workers: int, *, max_tile_pixels: int | None = None):
        if not isinstance(workers, int) or isinstance(workers, bool) or workers < 0:
            raise ValueError("CAB render workers must be a non-negative integer.")
        self.workers = workers
        self._max_tile_pixels = (
            CabConfig.from_env().agent3_cab_max_tile_pixels if max_tile_pixels is None else max_tile_pixels
        )
        self._state_lock = Lock()
        self._closed = False
        self._slots = BoundedSemaphore(max(1, workers))
        # No executor or child process exists until the first PDF tile submit.
        self._pool = None

    def _check_open(self) -> None:
        with self._state_lock:
            if self._closed:
                raise RuntimeError("CAB PDF tile renderer is closed.")

    def close(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            pool = self._pool
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *args):
        self.close()

    def iter_tiles(self, pdf_path: str | Path, page_number: int, *, width: int,
                   height: int, output_width: int, output_height: int, columns: int,
                   rows: int, scale: float, overlap: int, stats: dict | None = None,
                   pdf_page: Any = None, selected=None):
        self._check_open()
        if not isinstance(page_number, int) or isinstance(page_number, bool) or page_number < 1:
            raise ValueError("CAB page_number must be a positive integer.")
        geometry = dict(width=width, height=height, output_width=output_width,
                        output_height=output_height, columns=columns, rows=rows,
                        scale=scale, overlap=overlap, max_tile_pixels=self._max_tile_pixels)
        if not self.workers:
            if pdf_page is not None:
                yield from iter_cab_pdf_tiles(pdf_page, selected=selected, **geometry, stats=stats)
                return
            with _RENDER_LOCK:
                document = pdfium.PdfDocument(str(pdf_path))
                try:
                    page = document[page_number - 1]
                except BaseException:
                    document.close()
                    raise
            try:
                yield from iter_cab_pdf_tiles(page, selected=selected, **geometry, stats=stats)
            finally:
                with _RENDER_LOCK:
                    page.close()
                    document.close()
            return
        path = str(Path(pdf_path).expanduser().resolve())
        _init_stats(stats, "process_pool", self.workers)
        specs = (spec for spec in _tile_specs(**geometry)
                 if selected is None or spec[0][:2] in selected)
        pending = deque()
        exhausted = False
        try:
            while pending or not exhausted:
                while len(pending) < self.workers and not exhausted:
                    self._check_open()
                    # Never wait for another slot while holding a future: other
                    # page producers may own the rest of the shared budget.
                    if not self._slots.acquire(blocking=not pending):
                        break
                    try:
                        spec = next(specs, None)
                        if spec is None:
                            exhausted = True
                            self._slots.release()
                            break
                        metadata, bounds = spec
                        with self._state_lock:
                            if self._closed:
                                raise RuntimeError("CAB PDF tile renderer is closed.")
                            if self._pool is None:
                                self._pool = ProcessPoolExecutor(max_workers=self.workers,
                                    mp_context=multiprocessing.get_context("spawn"),
                                    initializer=_initialize_worker)
                            future = self._pool.submit(_render_tile_worker, path,
                                page_number, bounds, width, height, scale)
                        pending.append((metadata, bounds, future))
                    except BaseException:
                        self._slots.release()
                        raise
                if pending:
                    metadata, bounds, future = pending.popleft()
                    try:
                        mode, size, pixels = future.result()
                        _record_render(stats, bounds)
                        image = Image.frombytes(mode, size, pixels)
                    finally:
                        self._slots.release()
                    # Do not retain a second raw-pixel copy while suspended at yield.
                    del pixels, future
                    if stats is not None:
                        stats["native_tile_count"] += 1
                    yield metadata, image
        finally:
            for _metadata, _bounds, future in pending:
                try:
                    if not future.cancel():
                        future.result()  # Drain raw payload; no PIL image to leak.
                except BaseException:
                    pass  # Do not mask the original render/cancellation exception.
                finally:
                    self._slots.release()
            pending.clear()
