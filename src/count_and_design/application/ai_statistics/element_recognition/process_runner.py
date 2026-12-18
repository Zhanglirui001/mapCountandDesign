"""Killable process boundary for production Agent3 execution.

Agent3 mixes blocking HTTP requests with CPU-heavy ONNX inference.  Neither a
``QThread`` interruption request nor ``Future.cancel()`` can stop work that is
already running.  Keeping the complete production pipeline in a child process
gives the UI one reliable cancellation primitive: terminate that process.
"""

from __future__ import annotations

from count_and_design.application.config import ExecutionConfig, RenderConfig

import multiprocessing
import os
import threading
import traceback
from collections.abc import Callable
from dataclasses import replace
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

from ...recognition_queue import RecognitionWorkerLease
from ...logging_setup import configure_worker_logging, worker_log_directory

from ..pdf_rendering import render_high_resolution_page
from .service import encode_agent3_page_png
from .contracts import (
    Agent3Cancelled,
    Agent3Error,
    Agent3ProgressUpdate,
    ArrayLayoutPageInput,
    ElementRecognitionRequest,
    ElementRecognitionResult,
)


_worker_admission_guard: RecognitionWorkerLease | None = None


class Agent3ProcessRunner:
    """Run one production Agent3 job and make it synchronously terminable."""

    def __init__(self, process_target: Callable[..., None] | None = None) -> None:
        self._execution = ExecutionConfig.from_env()
        self._lock = threading.RLock()
        self._cancelled = threading.Event()
        self._process: multiprocessing.Process | None = None
        self._process_target = process_target or _agent3_process_main

    def reset(self) -> None:
        """Prepare for a new run after the previous process has been reaped."""

        with self._lock:
            if self._process is not None and self._process.is_alive():
                raise RuntimeError("Cannot reset Agent3 while its process is running.")
            self._cancelled.clear()

    def cancel(self) -> None:
        """Stop the active process without waiting for model or HTTP results."""

        self._cancelled.set()
        with self._lock:
            process = self._process
            if process is not None and process.is_alive():
                process.terminate()

    def run(
        self,
        request: ElementRecognitionRequest,
        pdf_path: str | Path,
        cached_images: dict[int, bytes],
        *,
        on_progress: Callable[[int, int], None] | None = None,
        on_step: Callable[[Agent3ProgressUpdate], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
        admission: tuple[str, str] | None = None,
        on_partial: Callable[[ElementRecognitionResult], None] | None = None,
        on_image: Callable[[int, bytes], None] | None = None,
    ) -> tuple[ElementRecognitionResult, dict[int, bytes]]:
        """Run Agent3 in a spawned process and relay only progress/result data."""

        if self._is_cancelled(is_cancelled):
            raise Agent3Cancelled("Element recognition was cancelled.")

        context = multiprocessing.get_context("spawn")
        receive, send = context.Pipe(duplex=False)
        # Only the production entry point writes a worker log; an injected
        # test target keeps its own behaviour and inherits no path.
        log_dir = (
            str(worker_log_directory())
            if self._process_target is _agent3_process_main
            else None
        )
        process = context.Process(
            target=_guarded_agent3_process,
            args=(
                self._process_target,
                request,
                str(pdf_path),
                cached_images,
                send,
                admission,
                log_dir,
            ),
            name="agent3-model-process",
        )
        try:
            with self._lock:
                if self._cancelled.is_set():
                    receive.close()
                    send.close()
                    raise Agent3Cancelled("Element recognition was cancelled.")
                self._process = process
            # Spawning serializes cached page images and can take noticeable
            # time. Do it outside the lock so the GUI-side cancel call never
            # waits for process startup to finish.
            process.start()
            if self._cancelled.is_set():
                process.terminate()
        except BaseException:
            with self._lock:
                if self._process is process:
                    self._process = None
            receive.close()
            send.close()
            process.close()
            raise
        send.close()

        result: ElementRecognitionResult | None = None
        rendered_images: dict[int, bytes] = {}
        try:
            while True:
                if self._is_cancelled(is_cancelled):
                    self.cancel()
                    raise Agent3Cancelled("Element recognition was cancelled.")
                if receive.poll(self._execution.agent3_process_poll_interval_seconds):
                    try:
                        message = receive.recv()
                    except (EOFError, OSError):
                        message = None
                    if message is None:
                        if not process.is_alive():
                            break
                        continue
                    kind = message[0]
                    if kind == "progress":
                        if on_progress is not None:
                            on_progress(message[1], message[2])
                    elif kind == "step":
                        if on_step is not None:
                            on_step(message[1])
                    elif kind == "partial" and on_partial is not None:
                        on_partial(message[1])
                    elif kind == "image":
                        rendered_images[message[1]] = message[2]
                        if on_image is not None:
                            on_image(message[1], message[2])
                    elif kind == "result":
                        result = message[1]
                        break
                    elif kind == "error":
                        detail = f"{message[1]}: {message[2]}"
                        if len(message) > 3:
                            detail += "\n" + message[3]
                        raise Agent3Error(detail)
                elif not process.is_alive():
                    # Give the pipe a final chance to expose a message already
                    # flushed by the child just before it exited.
                    if receive.poll(self._execution.agent3_process_poll_interval_seconds):
                        continue
                    break

            if self._is_cancelled(is_cancelled):
                raise Agent3Cancelled("Element recognition was cancelled.")
            if result is None:
                raise Agent3Error(
                    "Agent3 model process exited before returning a result "
                    f"(exit code {process.exitcode})."
                )
            return result, rendered_images
        finally:
            receive.close()
            self._reap(process)

    def _is_cancelled(
        self,
        callback: Callable[[], bool] | None,
    ) -> bool:
        return self._cancelled.is_set() or (
            callback is not None and callback()
        )

    def _reap(self, process: multiprocessing.Process) -> None:
        execution = self._execution
        if process.is_alive():
            process.terminate()
        process.join(timeout=execution.agent3_process_terminate_timeout_seconds)
        if process.is_alive():
            process.kill()
            process.join(timeout=execution.agent3_process_kill_timeout_seconds)
        with self._lock:
            if self._process is process:
                self._process = None
        process.close()


def _guarded_agent3_process(
    target,
    request,
    pdf_path,
    cached_images,
    connection,
    admission,
    log_dir=None,
):
    """Watch the spawning parent and retain admission until actual process exit."""

    # A spawned process starts with no handlers. Without this the packaged
    # build, which has no console, loses every transport retry and failure the
    # recognizer reports, which is exactly what a field failure needs.
    configure_worker_logging(log_dir)

    parent = multiprocessing.parent_process()
    if parent is None:
        raise RuntimeError("Agent3 requires a spawning parent")

    def stop_with_parent():
        parent.join()
        os._exit(1)  # Interrupt blocking HTTP/native work; OS releases the lease.

    threading.Thread(target=stop_with_parent, name="agent3-parent-watch", daemon=True).start()
    global _worker_admission_guard
    try:
        if admission is not None:
            # Retain this process-local reference through Python shutdown.
            # Only actual process termination releases its OS file lock.
            _worker_admission_guard = RecognitionWorkerLease(admission)
        target(request, pdf_path, cached_images, connection)
    except BaseException as exc:
        try:
            connection.send(("error", type(exc).__name__, str(exc), traceback.format_exc()))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        connection.close()


def _agent3_process_main(
    request: ElementRecognitionRequest,
    pdf_path: str,
    cached_images: dict[int, bytes],
    connection: Connection,
) -> None:
    """Child entry point containing every blocking Agent3 operation."""

    # Import here so ONNX, HTTP providers, and their native worker threads are
    # all created strictly inside the disposable process.
    from .service import Agent3ElementRecognizer

    send_lock = threading.Lock()
    from ..timing import StageTimeline
    render_timeline = StageTimeline()

    def send(kind: str, *payload: Any) -> None:
        if kind == "step" and payload[0].step == "rendering":
            render_timeline.observe(payload[0])
        with send_lock:
            connection.send((kind, *payload))

    sent_pages = {}

    def send_partial(result):
        changed = tuple(page for page in result.pages if sent_pages.get(page.page_number) is not page)
        if not changed:
            return
        numbers = {page.page_number for page in changed}
        sent_pages.update((page.page_number, page) for page in changed)
        # Native region PNGs can be large. Send each changed page once instead
        # of retransmitting every previously completed page on each update.
        send("partial", replace(result, pages=changed,
            reviewed_tree=replace(result.reviewed_tree,
                invs=tuple(inv for inv in result.reviewed_tree.invs if inv.page in numbers),
                page_scales=tuple(scale for scale in result.reviewed_tree.page_scales if scale.page_number in numbers)),
            raw={"partial": True, "page_delta": True}))

    def rendered_pages():
        _render_config = RenderConfig.from_env()
        from concurrent.futures import ProcessPoolExecutor, as_completed
        from ...config import DrawingClassificationConfig
        from ..pdf_rendering import initialize_pdf_render_worker
        from ..preprocessing import read_preprocessed
        pages = {page.page_number: page for page in request.pages}
        workers = min(len(pages), DrawingClassificationConfig.from_env().render_processes)
        with ProcessPoolExecutor(max_workers=max(1, workers),
                mp_context=multiprocessing.get_context("spawn"),
                initializer=initialize_pdf_render_worker, initargs=(pdf_path,)) as pool:
            # Agent3 uses a 6000px maximum side. Supply its own render futures;
            # the shared mapping handles ready caches and image IPC.
            cached = dict(cached_images)
            for number in pages:
                target = Path(request.preprocess_dir) / f"{number}.png" if request.preprocess_dir else None
                if number not in cached and target and target.exists():
                    cached[number] = target.read_bytes()
            from ..pdf_rendering import render_high_resolution_page_worker
            pending = {}
            for number in pages:
                send("step", Agent3ProgressUpdate("rendering", "running", number,
                                                  worker_name=f"agent3-render-{number}"))
                if number not in cached:
                    future = pool.submit(render_high_resolution_page_worker, number - 1,
                                         _render_config.agent3_render_max_side, _render_config.agent3_render_max_side)
                    pending[future] = number
            def ready(number, image):
                display = encode_agent3_page_png(image, max_side=_render_config.agent3_render_max_side)
                send("image", number, display)
                send("step", Agent3ProgressUpdate("rendering", "completed", number,
                                                   worker_name=f"agent3-render-{number}"))
                return replace(pages[number], png_bytes=display, pdf_path=pdf_path,
                    preprocessed={**read_preprocessed(request.preprocess_dir, number, display),
                                  "_cache_dir": request.preprocess_dir})
            for number, image in cached.items():
                if number in pages:
                    yield ready(number, image)
            for future in as_completed(pending):
                yield ready(pending[future], future.result()[1])

    try:
        recognizer = Agent3ElementRecognizer()
        result = recognizer.recognize_stream(
            request,
            rendered_pages(),
            on_progress=lambda completed, total: send(
                "progress", completed, total
            ),
            on_step=lambda update: send("step", update),
            on_partial=send_partial,
        )
        result = replace(result, raw={**result.raw, "execution_timeline": sorted(
            [*render_timeline.snapshot(), *result.raw.get("execution_timeline", [])],
            key=lambda row: row["started_at"])})
        send("result", result)
    except BaseException as exc:  # noqa: BLE001 - serialize child failures
        try:
            send(
                "error",
                exc.__class__.__name__,
                str(exc),
                traceback.format_exc(),
            )
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        connection.close()


