"""Disposable processes for blocking recognition and speculative local work."""

from __future__ import annotations

import multiprocessing as mp
import os
import threading
import traceback

from ..config import ExecutionConfig


class TaskCancelled(RuntimeError):
    pass


class RemoteTaskError(RuntimeError):
    def __init__(self, kind, message, traceback_text):
        self.kind = kind
        self.message = message
        super().__init__(f"{kind}: {message}\n{traceback_text}")


def watch_parent() -> None:
    """Also used by render grandchildren: a crashed owner must leave no workers."""
    parent = mp.parent_process()
    if parent is not None:
        def stop():
            parent.join()
            os._exit(1)
        threading.Thread(target=stop, name="parent-watch", daemon=True).start()


def _entry(target, payload, connection):
    watch_parent()
    lock = threading.Lock()
    def send(kind, *values):
        with lock:
            connection.send((kind, *values))
    try:
        from .timing import timed
        with timed([], target.__name__):
            result = target(payload, send)
        send("result", result)
    except BaseException as exc:
        send("error", type(exc).__name__, str(exc), traceback.format_exc())
    finally:
        connection.close()


class ProcessTask:
    """Single-use task. Cancellation never waits for HTTP or native inference."""

    def __init__(self):
        self._execution = ExecutionConfig.from_env()
        self.cancelled = threading.Event()
        self._lock = threading.Lock()
        self._process = None

    def cancel(self):
        self.cancelled.set()
        with self._lock:
            process = self._process
            if process is not None and process.pid and process.is_alive():
                process.terminate()

    def run(self, target, payload, *, on_event=None, is_cancelled=None):
        def check_cancelled():
            if self.cancelled.is_set() or (is_cancelled and is_cancelled()):
                self.cancel()
                raise TaskCancelled()
        context = mp.get_context("spawn")
        receive, send = context.Pipe(duplex=False)
        process = context.Process(target=_entry, args=(target, payload, send))
        with self._lock:
            if self.cancelled.is_set():
                receive.close()
                send.close()
                raise TaskCancelled()
            self._process = process
        try:
            process.start()
            send.close()
            while True:
                check_cancelled()
                if receive.poll(self._execution.process_task_poll_interval_seconds):
                    try:
                        kind, *values = receive.recv()
                    except (EOFError, OSError):
                        break
                    if kind == "result":
                        check_cancelled()
                        return values[0]
                    if kind == "error":
                        raise RemoteTaskError(*values)
                    if on_event:
                        on_event(kind, *values)
                elif not process.is_alive():
                    break
            check_cancelled()
            raise RuntimeError(f"Recognition process exited ({process.exitcode}) without a result.")
        finally:
            receive.close()
            send.close()
            with self._lock:
                if process.pid:
                    if process.is_alive():
                        process.terminate()
                    process.join(self._execution.process_task_terminate_timeout_seconds)
                    if process.is_alive():
                        process.kill()
                        process.join(self._execution.process_task_kill_timeout_seconds)
                self._process = None
                process.close()
