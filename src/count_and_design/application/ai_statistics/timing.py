"""UTC wall times for correlation, monotonic clocks for elapsed durations."""

from __future__ import annotations

from count_and_design.application.config import (
    ExecutionConfig,
    PathConfig,
)


from contextlib import contextmanager
from datetime import datetime, timezone
import logging
import os
import json
from logging.handlers import RotatingFileHandler
from pathlib import Path
from threading import Lock, current_thread
from time import perf_counter

logger = logging.getLogger(__name__)
_journal_lock = Lock()
_journal_handler = None


def _persist(event, record):
    """One rolling JSONL file per process also survives forced cancellation."""
    _execution_config = ExecutionConfig.from_env()
    global _journal_handler
    try:
        with _journal_lock:
            if _journal_handler is None:
                from ..config import pipeline_log_directory
                parent_log = next((getattr(handler, "baseFilename", None)
                                   for handler in logging.getLogger().handlers
                                   if isinstance(handler, RotatingFileHandler)), None)
                directory = pipeline_log_directory(parent_log)
                Path(directory).mkdir(parents=True, exist_ok=True)
                _journal_handler = RotatingFileHandler(
                    Path(directory) / f"pipeline-{os.getpid()}.jsonl",
                    maxBytes=_execution_config.pipeline_log_max_bytes, backupCount=_execution_config.pipeline_log_backup_count, encoding="utf-8")
                _journal_handler.setFormatter(logging.Formatter("%(message)s"))
            message = json.dumps({"event": event, **{key: value for key, value in record.items()
                                                     if not key.startswith("_")}}, ensure_ascii=False)
            _journal_handler.emit(logging.LogRecord(__name__, logging.INFO, "", 0, message, (), None))
    except (OSError, ValueError):
        logger.warning("Could not persist pipeline timing", exc_info=True)


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def phase(record, detail):
    event = {"timestamp": utc_now(), "detail": detail}
    record.setdefault("events", []).append(event)
    _persist("progress", {"step": record["step"], "page_number": record.get("page_number"),
                          "region_index": record.get("region_index"), **event})


@contextmanager
def timed(target, step, **metadata):
    """Append before execution so interrupted operations retain a start record."""
    record = {"step": step, **metadata, "started_at": utc_now(),
              "status": "running", "process_id": os.getpid(),
              "thread_name": current_thread().name}
    target.append(record)
    started = perf_counter()
    logger.info("pipeline.start %s", record)
    _persist("start", record)
    try:
        yield record
    except BaseException as exc:
        record.update(status="failed", error_type=type(exc).__name__)
        raise
    else:
        record["status"] = "completed"
    finally:
        record.update(ended_at=utc_now(), duration_ms=round((perf_counter() - started) * 1000, 3))
        logger.info("pipeline.end %s", record)
        _persist("end", record)


class StageTimeline:
    """Thread-safe observer of logical stages and provider admission phases."""

    def __init__(self):
        self._lock = Lock()
        self._spans = []
        self._active = {}

    def observe(self, update):
        key = update.task_id or f"{update.step}:{update.page_number}"
        with self._lock:
            record = self._active.get(key)
            if update.status == "running":
                record = {"task_id": key, "step": update.step,
                          "page_number": update.page_number, "started_at": update.timestamp,
                          "status": "running", "process_id": update.process_id,
                          "thread_name": update.thread_name, "events": []}
                self._spans.append(record)
                self._active[key] = (record, update.monotonic_time)
                logger.info("pipeline.start %s", record)
                _persist("start", record)
            elif record is not None:
                record, started = record
                if update.status in {"completed", "failed", "cancelled"}:
                    record.update(status=update.status, ended_at=update.timestamp,
                                  duration_ms=round(max(0, update.monotonic_time - started) * 1000, 3))
                    del self._active[key]
                    logger.info("pipeline.end %s", record)
                    _persist("end", record)
            if isinstance(record, dict) and update.detail:
                record["events"].append({"timestamp": update.timestamp,
                                          "status": update.status, "detail": update.detail})
                _persist("progress", {"task_id": key, "step": update.step,
                                      "timestamp": update.timestamp, "detail": update.detail})

    def snapshot(self):
        with self._lock:
            return [{**record, "events": list(record["events"])} for record in self._spans]


def workflow_timeline(history, previous, following):
    """Track all four Agents, including failures, cancellation and retries."""
    if previous == following:
        return history
    records = [dict(record) for record in history]
    for index, (old, new) in enumerate(zip(previous, following), 1):
        if old == new:
            continue
        if new.name == "RUNNING":
            records.append({"step": f"agent{index}", "status": "running",
                            "started_at": utc_now(), "_monotonic": perf_counter(),
                            "process_id": os.getpid(), "thread_name": current_thread().name})
            _persist("start", records[-1])
        elif old.name == "RUNNING":
            record = next((row for row in reversed(records)
                           if row["step"] == f"agent{index}" and row["status"] == "running"), None)
            if record is not None:
                record.update(ended_at=utc_now(),
                    duration_ms=round((perf_counter() - record.pop("_monotonic")) * 1000, 3),
                    status="completed" if new.name in {"RESULT_READY", "CONFIRMED"}
                           else "failed" if new.name == "FAILED" else "cancelled")
                logger.info("pipeline.agent %s", record)
                _persist("end", record)
    return tuple(records)
