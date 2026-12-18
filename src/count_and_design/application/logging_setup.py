"""Log files for the GUI process and the Agent3 worker process.

The GUI process owns the application log. Agent3 runs in a spawned process so
a cancelled job can be terminated: it inherits no handlers, and a packaged
build has no console, so every retry or transport failure inside the
recognizer used to disappear. The runner passes its own log directory to that
process, which opens its own file there, next to the GUI log a support
engineer already knows.
"""

from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path

from .config import ConfigError, ExecutionConfig, pipeline_log_directory

# One log file per process; the pid keeps a restarted process separate.
LOG_FILE_PREFIX = "count-and-design"


def _formatter() -> logging.Formatter:
    return logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )


def configure_file_logging(
    directory: str | Path,
    *,
    max_bytes: int,
    backup_count: int,
) -> Path:
    """Attach one rotating file handler to the root logger.

    Returns the file this process writes to. Calling it twice in one process
    reuses the handler instead of duplicating every record, so a caller can
    invoke it unconditionally at startup. Rotation limits come from the
    owning process's typed configuration rather than from literals here.
    """

    log_dir = Path(directory)
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"{LOG_FILE_PREFIX}-{os.getpid()}.log"
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    if not any(
        isinstance(existing, RotatingFileHandler)
        for existing in root_logger.handlers
    ):
        handler = RotatingFileHandler(
            path,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        handler.setFormatter(_formatter())
        root_logger.addHandler(handler)
    return path


def worker_log_directory() -> Path:
    """The directory this process already writes its own log file to.

    A spawned Agent3 worker inherits no handlers, so the runner hands it this
    directory; its retry and failure records then sit next to the GUI log a
    support engineer is already reading. Without a file handler the pipeline
    log directory is the same place the worker's timing journal lands.
    """

    for handler in logging.getLogger().handlers:
        if isinstance(handler, RotatingFileHandler):
            return Path(handler.baseFilename).parent
    return pipeline_log_directory(None)


def configure_worker_logging(directory: str | Path | None) -> Path | None:
    """Attach the worker log file when the GUI supplied its directory.

    Returns None when no directory was supplied (a standalone script or a
    test), so an embedded run never guesses a location. An unwritable
    directory is tolerated: losing diagnostics must not fail the job.
    """

    if directory is None or not str(directory).strip():
        return None
    try:
        execution = ExecutionConfig.from_env()
        return configure_file_logging(
            directory,
            max_bytes=execution.log_max_bytes,
            backup_count=execution.log_backup_count,
        )
    except (OSError, ConfigError):
        # Diagnostics are best effort: a broken log path or rotation setting
        # must not turn into a recognition failure.
        return None
