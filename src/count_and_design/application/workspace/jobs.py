"""Thread-based job manager for long-running workspace operations.

The manager owns the generic lifecycle (queued -> running -> succeeded/failed/
cancelled), progress, cancellation and waiting.  It knows nothing about
recognition, Qt or workspace state: runners only receive a JobContext, and
finished callbacks are invoked outside the manager lock so their owner
(RecognitionSession / WorkspaceSession) can commit state under its own lock.

A job may be submitted as queued (auto_start=False); it stays queued until
JobManager.release() is called by the admission owner, which is how the
recognition FIFO ticket is mapped onto a job.  Cancelling a queued job
transitions it to cancelled immediately and never invokes its runner.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from threading import Condition, Event, Thread
from time import monotonic
from typing import Any, Callable, Literal
from uuid import uuid4

from .contracts import OperationStatus

logger = logging.getLogger(__name__)

JobState = Literal["queued", "running", "succeeded", "failed", "cancelled"]

TERMINAL_STATES: frozenset[str] = frozenset({"succeeded", "failed", "cancelled"})


class JobCancelled(RuntimeError):
    """Raised by a runner when cancellation must stop the work."""


class JobFailed(RuntimeError):
    """Failed work that produced a diagnostic result."""

    def __init__(self, message: str, result: Any):
        super().__init__(message)
        self.result = result


@dataclass(frozen=True)
class JobUpdate:
    """Immutable callback payload passed to progress/finished hooks."""

    job_id: str
    kind: str
    status: str
    completed: int = 0
    total: int = 0
    detail: str = ""
    error: str | None = None
    queue_position: int = 0
    review_required: bool = False
    result: Any = None

    def to_operation_status(self) -> OperationStatus:
        return OperationStatus(
            operation_id=self.job_id,
            kind=self.kind,
            status=self.status,  # type: ignore[arg-type]
            progress_completed=self.completed,
            progress_total=self.total,
            queue_position=self.queue_position,
            detail=self.detail,
            error=self.error,
            review_required=self.review_required,
        )


class JobContext:
    """Handle given to a runner; safe to call from the worker thread."""

    __slots__ = ("_manager", "_job_id", "_kind", "_cancel_event")

    def __init__(
        self,
        manager: "JobManager",
        job_id: str,
        kind: str,
        cancel_event: Event,
    ) -> None:
        self._manager = manager
        self._job_id = job_id
        self._kind = kind
        self._cancel_event = cancel_event

    @property
    def job_id(self) -> str:
        return self._job_id

    @property
    def kind(self) -> str:
        return self._kind

    def progress(self, completed: int, total: int = 0, detail: str = "") -> None:
        self._manager.report_progress(self._job_id, completed, total, detail)

    def set_detail(self, detail: str) -> None:
        self._manager.set_detail(self._job_id, detail)

    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set() or self._manager.is_cancelled(self._job_id)

    def raise_if_cancelled(self) -> None:
        if self.is_cancelled():
            raise JobCancelled("Job was cancelled")


class _JobRecord:
    __slots__ = (
        "job_id",
        "kind",
        "runner",
        "cancel",
        "status",
        "completed",
        "total",
        "detail",
        "error",
        "queue_position",
        "review_required",
        "cancel_event",
        "cancel_notified",
        "result",
        "started_at",
        "finished_at",
        "on_progress",
        "on_finished",
        "finished_callback_pending",
    )

    def __init__(
        self,
        job_id: str,
        kind: str,
        runner: Callable[[JobContext], Any],
        *,
        cancel: Callable[[], None] | None,
        queue_position: int,
        review_required: bool,
        detail: str,
        on_progress: Callable[[JobUpdate], None] | None,
        on_finished: Callable[[JobUpdate], None] | None,
    ) -> None:
        self.job_id = job_id
        self.kind = kind
        self.runner: Callable[[JobContext], Any] | None = runner
        self.cancel = cancel
        self.status = "queued"
        self.completed = 0
        self.total = 0
        self.detail = detail
        self.error: str | None = None
        self.queue_position = max(0, queue_position)
        self.review_required = review_required
        self.cancel_event = Event()
        self.cancel_notified = False
        self.result: Any = None
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self.on_progress = on_progress
        self.on_finished = on_finished
        self.finished_callback_pending = False

    def release_execution(self) -> None:
        """Release callbacks and the work they captured after termination."""
        self.runner = None
        self.cancel = None
        self.on_progress = None
        self.on_finished = None


class JobManager:
    """Thread-safe registry of background jobs.

    Hooks are configurable per manager and per job.  They are always invoked
    without the manager lock and never change manager state, so their owner is
    free to take its own lock.
    """

    def __init__(
        self,
        *,
        on_progress: Callable[[JobUpdate], None] | None = None,
        on_finished: Callable[[JobUpdate], None] | None = None,
        name: str = "job",
    ) -> None:
        self._condition = Condition()
        self._jobs: dict[str, _JobRecord] = {}
        self._order: list[str] = []
        self._on_progress = on_progress
        self._on_finished = on_finished
        self._name = name
        self._closed = False

    # -- submission -----------------------------------------------------

    def submit(
        self,
        kind: str,
        runner: Callable[[JobContext], Any],
        *,
        cancel: Callable[[], None] | None = None,
        queue_position: int = 0,
        review_required: bool = False,
        auto_start: bool = True,
        detail: str = "",
        on_progress: Callable[[JobUpdate], None] | None = None,
        on_finished: Callable[[JobUpdate], None] | None = None,
    ) -> OperationStatus:
        """Create a job and start its worker thread.

        auto_start=False keeps the job queued until release() is called.
        """

        with self._condition:
            if self._closed:
                raise RuntimeError("JobManager is closed")
            job_id = uuid4().hex
            record = _JobRecord(
                job_id,
                kind,
                runner,
                cancel=cancel,
                queue_position=queue_position,
                review_required=review_required,
                detail=detail,
                on_progress=on_progress,
                on_finished=on_finished,
            )
            if auto_start:
                record.status = "running"
                record.started_at = monotonic()
            self._jobs[job_id] = record
            self._order.append(job_id)
            status = self._status_locked(record)
            Thread(
                target=self._execute,
                args=(job_id,),
                name=f"{self._name}-{kind}-{job_id[:8]}",
                daemon=True,
            ).start()
            return status

    def release(self, job_id: str) -> OperationStatus:
        """Admit a queued job so its worker thread can run the runner."""

        with self._condition:
            record = self._require_locked(job_id)
            if record.status == "queued":
                record.status = "running"
                record.started_at = monotonic()
                record.queue_position = 0
                self._condition.notify_all()
            return self._status_locked(record)

    # -- progress / metadata --------------------------------------------

    def report_progress(
        self,
        job_id: str,
        completed: int,
        total: int = 0,
        detail: str = "",
    ) -> None:
        with self._condition:
            record = self._jobs.get(job_id)
            if record is None or record.status in TERMINAL_STATES:
                return
            total = max(0, int(total))
            completed = max(0, int(completed))
            if total:
                completed = min(completed, total)
            record.completed = completed
            if total or record.total == 0:
                record.total = total
            if detail:
                record.detail = detail
            update = self._update_locked(record)
            callback = record.on_progress or self._on_progress
        self._invoke(callback, update)

    def set_detail(self, job_id: str, detail: str) -> None:
        with self._condition:
            record = self._jobs.get(job_id)
            if record is None or record.status in TERMINAL_STATES:
                return
            record.detail = detail
            update = self._update_locked(record)
            callback = record.on_progress or self._on_progress
        self._invoke(callback, update)

    def set_queue_position(self, job_id: str, position: int) -> OperationStatus:
        with self._condition:
            record = self._require_locked(job_id)
            if record.status == "queued":
                record.queue_position = max(0, int(position))
            return self._status_locked(record)

    # -- cancellation / failures ----------------------------------------

    def cancel(self, job_id: str) -> bool:
        """Request cancellation.

        Queued jobs become cancelled immediately; running jobs keep their
        status until the runner returns.  The cancel callback is called once.
        """

        with self._condition:
            record = self._jobs.get(job_id)
            if record is None or record.status in TERMINAL_STATES:
                return False
            record.cancel_event.set()
            callback = None
            if record.cancel is not None and not record.cancel_notified:
                record.cancel_notified = True
                callback = record.cancel
            finished: JobUpdate | None = None
            on_finished = None
            if record.status == "queued":
                record.status = "cancelled"
                record.finished_at = monotonic()
                finished = self._update_locked(record)
                on_finished = record.on_finished or self._on_finished
                record.release_execution()
                self._condition.notify_all()
        if callback is not None:
            self._invoke_cancel(callback)
        if finished is not None:
            self._invoke(on_finished, finished)
        return True

    def fail(self, job_id: str, error: str) -> bool:
        """Fail a job externally (for example a queued admission failure)."""

        with self._condition:
            record = self._jobs.get(job_id)
            if record is None or record.status in TERMINAL_STATES:
                return False
            record.cancel_event.set()
            record.status = "failed"
            record.error = error
            record.finished_at = monotonic()
            update = self._update_locked(record)
            on_finished = record.on_finished or self._on_finished
            record.release_execution()
            self._condition.notify_all()
        self._invoke(on_finished, update)
        return True

    def cancel_all(self, *, kind: str | None = None) -> tuple[str, ...]:
        """Cancel every active job (optionally of one kind); return their ids."""

        with self._condition:
            job_ids = [
                record.job_id
                for record in self._jobs.values()
                if record.status not in TERMINAL_STATES
                and (kind is None or record.kind == kind)
            ]
        for job_id in job_ids:
            self.cancel(job_id)
        return tuple(job_ids)

    # -- observation ----------------------------------------------------

    def status(self, job_id: str) -> OperationStatus:
        with self._condition:
            return self._status_locked(self._require_locked(job_id))

    def status_or_none(self, job_id: str) -> OperationStatus | None:
        with self._condition:
            record = self._jobs.get(job_id)
            return None if record is None else self._status_locked(record)

    def wait(self, job_id: str, timeout: float | None = None) -> OperationStatus | None:
        """Block until the job is terminal; return None on timeout."""

        with self._condition:
            record = self._require_locked(job_id)
            reached = self._condition.wait_for(
                lambda: record.status in TERMINAL_STATES and not record.finished_callback_pending,
                timeout,
            )
            if not reached:
                return None
            return self._status_locked(record)

    def result(self, job_id: str) -> Any:
        with self._condition:
            return self._require_locked(job_id).result

    def snapshot(self) -> tuple[OperationStatus, ...]:
        with self._condition:
            return tuple(self._status_locked(self._jobs[job_id]) for job_id in self._order)

    def active_job_ids(self) -> tuple[str, ...]:
        with self._condition:
            return tuple(
                job_id
                for job_id in self._order
                if self._jobs[job_id].status not in TERMINAL_STATES
            )

    def is_cancelled(self, job_id: str) -> bool:
        with self._condition:
            record = self._jobs.get(job_id)
            if record is None:
                return True
            return record.cancel_event.is_set() or self._closed

    # -- shutdown -------------------------------------------------------

    def shutdown(self, timeout: float | None = None, *, wait: bool = True) -> bool:
        """Stop every active job, then optionally join their threads."""

        with self._condition:
            self._closed = True
            job_ids = [
                record.job_id
                for record in self._jobs.values()
                if record.status not in TERMINAL_STATES
            ]
        for job_id in job_ids:
            self.cancel(job_id)
        if not wait:
            return not job_ids
        stopped = True
        for job_id in job_ids:
            if self.wait(job_id, timeout) is None:
                stopped = False
        return stopped

    @property
    def closed(self) -> bool:
        with self._condition:
            return self._closed

    # -- internals ------------------------------------------------------

    def _require_locked(self, job_id: str) -> _JobRecord:
        record = self._jobs.get(job_id)
        if record is None:
            raise KeyError(job_id)
        return record

    def _status_locked(self, record: _JobRecord) -> OperationStatus:
        status = record.status
        return OperationStatus(
            operation_id=record.job_id,
            kind=record.kind,
            status=status,  # type: ignore[arg-type]
            progress_completed=record.completed,
            progress_total=record.total,
            queue_position=record.queue_position if status == "queued" else 0,
            detail=record.detail,
            error=record.error,
            review_required=bool(record.review_required and status == "succeeded"),
        )

    def _update_locked(self, record: _JobRecord) -> JobUpdate:
        status = record.status
        return JobUpdate(
            job_id=record.job_id,
            kind=record.kind,
            status=status,
            completed=record.completed,
            total=record.total,
            detail=record.detail,
            error=record.error,
            queue_position=record.queue_position if status == "queued" else 0,
            review_required=bool(record.review_required and status == "succeeded"),
            result=record.result,
        )

    def _execute(self, job_id: str) -> None:
        try:
            with self._condition:
                record = self._jobs.get(job_id)
                if record is None:
                    return
                while record.status == "queued":
                    self._condition.wait()
                if record.status in TERMINAL_STATES:
                    return
                context = JobContext(self, job_id, record.kind, record.cancel_event)
                runner = record.runner
                assert runner is not None
            try:
                result = runner(context)
            except JobCancelled:
                self._finish(job_id, "cancelled")
            except JobFailed as exc:
                if self.is_cancelled(job_id):
                    self._finish(job_id, "cancelled")
                else:
                    self._finish(job_id, "failed", error=str(exc), result=exc.result)
            except Exception as exc:  # noqa: BLE001 - surfaced as job failure
                if self.is_cancelled(job_id):
                    self._finish(job_id, "cancelled")
                else:
                    logger.exception("job.failed id=%s kind=%s", job_id, kind_of(self, job_id))
                    self._finish(job_id, "failed", error=str(exc))
            else:
                if self.is_cancelled(job_id):
                    self._finish(job_id, "cancelled")
                else:
                    self._finish(job_id, "succeeded", result=result)
        except Exception:  # pragma: no cover - defensive
            logger.exception("job.worker-crashed id=%s", job_id)
            self._finish(job_id, "failed", error="Job worker crashed")

    def _finish(
        self,
        job_id: str,
        status: JobState,
        *,
        error: str | None = None,
        result: Any = None,
    ) -> None:
        with self._condition:
            record = self._jobs.get(job_id)
            if record is None or record.status in TERMINAL_STATES:
                return
            record.status = status
            record.error = error
            record.result = result
            record.finished_at = monotonic()
            update = self._update_locked(record)
            on_finished = record.on_finished or self._on_finished
            record.release_execution()
            record.finished_callback_pending = on_finished is not None
            self._condition.notify_all()
        self._invoke(on_finished, update)
        if on_finished is not None:
            with self._condition:
                record.finished_callback_pending = False
                self._condition.notify_all()

    @staticmethod
    def _invoke(callback: Callable[[JobUpdate], None] | None, update: JobUpdate) -> None:
        if callback is None:
            return
        try:
            callback(update)
        except Exception:  # noqa: BLE001 - a bad hook must not kill the worker
            logger.exception("job.callback-failed id=%s status=%s", update.job_id, update.status)

    @staticmethod
    def _invoke_cancel(callback: Callable[[], None]) -> None:
        try:
            callback()
        except Exception:  # noqa: BLE001
            logger.exception("job.cancel-callback-failed")


def kind_of(manager: JobManager, job_id: str) -> str:
    """Best-effort kind lookup for logging without exposing records."""

    try:
        return manager.status(job_id).kind
    except KeyError:
        return ""
