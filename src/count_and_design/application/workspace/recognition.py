"""Qt-free owner of the Agent1-4 recognition lifecycle.

This module reproduces the lifecycle semantics of
gui/viewmodels/ai_statistics.py without importing PySide6:

* FIFO admission through recognition_queue.RecognitionTicket (window-local
  lanes for Agent1/Agent2, the shared agent3 lane for Agent3), including the
  sqlite-busy retry behaviour;
* Agent1/Agent2/Agent3 execution on background threads owned by JobManager;
* progress/step/partial updates committed under one RLock that also protects
  every other workflow read/write;
* cancellation for queued jobs, Agent1/Agent2, Agent3 (through the JobManager
  cancel callback, which terminates the Agent3 process) and Agent4;
* stage confirmation with the deferred Agent4 validation task.

Callbacks (on_change) are always invoked while holding the recognition lock, as
required by the workspace composition contract.  They must therefore be cheap
and must not block; the GUI adapter marshals them onto its own thread.
"""

from __future__ import annotations

from functools import partial
import logging
from pathlib import Path
import sqlite3
from threading import Event, RLock, Thread
from time import monotonic
from typing import Any, Callable
from uuid import uuid4

from ...models.drawing_scale import ScalePpiUnavailable
from ..ai_statistics import (
    Agent1Cancelled,
    Agent2Cancelled,
    Agent3Cancelled,
    AIStatisticsStage,
    AIStatisticsWorkflow,
    AIStatisticsWorkflowError,
    PanelOrientation,
)
from ..ai_statistics.process_task import TaskCancelled
from ..config import ExecutionConfig
from ..recognition_queue import RecognitionTicket, is_queue_busy, queue_directory
from .contracts import OperationStatus
from .errors import InvalidArgument, WorkspaceBusy
from .jobs import TERMINAL_STATES, JobCancelled, JobManager, JobUpdate

logger = logging.getLogger(__name__)

# TODO(migration): the view model polled its QTimer every 250 ms.  Promote this
# cadence to ExecutionConfig when the Phase 1 file freeze allows config.py
# changes; the value is intentionally kept identical to the old GUI timer.
_QUEUE_POLL_SECONDS = 0.25

_JOB_KIND: dict[AIStatisticsStage, str] = {
    AIStatisticsStage.PAGE_CLASSIFICATION: "agent1",
    AIStatisticsStage.INFO_RECOGNITION: "agent2",
    AIStatisticsStage.ELEMENT_RECOGNITION: "agent3",
}

_VALIDATION_JOB_KIND = "agent4"


class RecognitionSession:
    """Authoritative recognition state and the only Agent1-4 entry point."""

    def __init__(
        self,
        workflow: AIStatisticsWorkflow | None = None,
        *,
        jobs: JobManager | None = None,
        on_change: Callable[[frozenset[str]], None] | None = None,
    ) -> None:
        self._lock = RLock()
        # Recognition lifecycle: the workflow isolates Agent1/Agent2 and
        # Agent3 in killable processes and warms the element runtime.
        self._workflow = workflow or AIStatisticsWorkflow(
            auto_warm_element_runtime=True
        )
        self._jobs = jobs or JobManager(name="recognition")
        self._on_change = on_change
        self._recognition_directory: Path | None = None
        self._ticket: RecognitionTicket | None = None
        self._ticket_job_id: str | None = None
        self._pending_stage: AIStatisticsStage | None = None
        self._recognition_stage: AIStatisticsStage | None = None
        self._queue_position = 0
        self._queue_inputs: tuple[Any, ...] = ()
        self._job_stages: dict[str, AIStatisticsStage] = {}
        self._begun_jobs: set[str] = set()
        self._validation_jobs: set[str] = set()
        self._last_validation_job_id: str | None = None
        self._admission_threads: dict[str, Thread] = {}
        self._admission_wakeups: dict[str, Event] = {}
        self._active_job_id: str | None = None
        self._last_job_id: str | None = None
        self._shutdown = False
        self.recognition_cancelled = False
        self.input_revision = 0

    # -- public read-only surface (RecognitionPort and gateway helpers) --

    @property
    def workflow(self) -> AIStatisticsWorkflow:
        return self._workflow

    @property
    def jobs(self) -> JobManager:
        return self._jobs

    @property
    def snapshot(self) -> Any:
        with self._lock:
            return self._workflow.snapshot

    def try_view(self, read):
        """Return a projection if the recognition owner is ready to be read."""
        if not self._lock.acquire(blocking=False):
            return None
        try:
            return read()
        finally:
            self._lock.release()

    @property
    def is_running(self) -> bool:
        with self._lock:
            if self._ticket is not None:
                return True
            for job_id in (*tuple(self._job_stages), *tuple(self._validation_jobs)):
                status = self._jobs.status_or_none(job_id)
                if status is not None and status.status not in TERMINAL_STATES:
                    return True
            return False

    @property
    def recognition_queued(self) -> bool:
        with self._lock:
            return self._pending_stage is not None

    @property
    def queue_position(self) -> int:
        with self._lock:
            return self._queue_position

    @property
    def active_job_id(self) -> str | None:
        with self._lock:
            return self._active_job_id

    @property
    def last_validation_job_id(self) -> str | None:
        with self._lock:
            return self._last_validation_job_id

    def current_job_status(self) -> OperationStatus | None:
        """Status of the active or most recent recognition job, if any."""

        with self._lock:
            job_id = self._active_job_id or self._last_job_id
        if job_id is None:
            return None
        return self._jobs.status_or_none(job_id)

    @property
    def recognition_ticket(self) -> RecognitionTicket | None:
        with self._lock:
            return self._ticket

    @property
    def recognition_directory(self) -> Path:
        with self._lock:
            if self._recognition_directory is None:
                self._recognition_directory = (
                    queue_directory() / "windows" / uuid4().hex
                )
            return self._recognition_directory

    @property
    def on_change(self) -> Callable[[frozenset[str]], None] | None:
        return self._on_change

    @on_change.setter
    def on_change(self, callback: Callable[[frozenset[str]], None] | None) -> None:
        self._on_change = callback

    def job_status(self, job_id: str) -> OperationStatus | None:
        return self._jobs.status_or_none(job_id)

    def admission_directory(self, stage: Any = None) -> Path:
        """FIFO lane for a stage: window-local for Agent1/2, shared for Agent3."""

        target: AIStatisticsStage | None
        if isinstance(stage, AIStatisticsStage):
            target = stage
        elif type(stage) is int:
            target = AIStatisticsStage.from_index(stage)
        else:
            with self._lock:
                target = self._workflow.snapshot.selected_stage
        directory = self.recognition_directory
        if target is AIStatisticsStage.ELEMENT_RECOGNITION:
            # queue_directory()/windows/<window> -> queue_directory()/agent3
            return directory.parent.parent / "agent3"
        return directory

    def require_idle(self) -> None:
        if self.is_running:
            raise WorkspaceBusy("A recognition task is already queued or running")

    # -- input lifecycle -------------------------------------------------

    def load_pdf(
        self,
        path: str | Path,
        page_count: int,
        *,
        project_type: str = "",
        eor: str = "",
    ) -> None:
        with self._lock:
            self._require_not_running_locked("load PDF")
            snapshot = self._workflow.snapshot
            settings = {key: getattr(self._workflow, key) for key in self._workflow._HISTORY_SETTINGS}
            try:
                self._workflow.load_pdf(
                    path,
                    page_count,
                    project_type=project_type,
                    eor=eor,
                )
            except Exception:
                self._workflow._snapshot = snapshot
                for key, value in settings.items():
                    setattr(self._workflow, key, value)
                raise
            self.input_revision += 1
            self._last_job_id = None
            self.recognition_cancelled = False
            self._notify_locked()

    def restore_drawing(self, candidate: AIStatisticsWorkflow) -> None:
        """Adopt a decoded archive and reopen recognition for this window."""
        with self._lock:
            for key in self._workflow._HISTORY_SETTINGS:
                setattr(self._workflow, key, getattr(candidate, key))
            self._workflow._snapshot = candidate.snapshot
            self.input_revision += 1
            self._last_job_id = None
            self.recognition_cancelled = False
            self._shutdown = False
            self._notify_locked()

    def clear_pdf(self) -> None:
        with self._lock:
            self._require_not_running_locked("clear PDF")
            self._workflow.clear_pdf()
            self._shutdown = False
            self.input_revision += 1
            self._last_job_id = None
            self.recognition_cancelled = False
            self._notify_locked()

    def update_drawing_context(self, *, project_type, eor):
        with self._lock:
            self._require_not_running_locked("update drawing context")
            self._mutate("update_drawing_context", project_type=project_type, eor=eor)

    # -- recognition start / cancel --------------------------------------

    def start(
        self,
        stage: Any = "all",
        panel_orientation: str | None = None,
    ) -> OperationStatus:
        """Submit one recognition stage; the job starts queued and is admitted
        through the FIFO ticket."""

        with self._lock:
            if self._shutdown:
                raise WorkspaceBusy("Recognition session is shut down")
            if self.is_running:
                raise WorkspaceBusy("A recognition task is already queued or running")
            target = self._resolve_stage_locked(stage)
            if target is not self._workflow.snapshot.selected_stage:
                if stage != "all":
                    raise InvalidArgument("Select the requested recognition stage first")
                try:
                    self._workflow.set_current_stage(target.index)
                except AIStatisticsWorkflowError as exc:
                    raise InvalidArgument(str(exc)) from exc
            if panel_orientation is not None:
                self._apply_orientation_locked(target, panel_orientation)
            if not (
                self._workflow.is_run_enabled()
                or self._workflow.is_overall_site_run_enabled()
            ):
                raise InvalidArgument("The selected recognition stage is not ready to run")
            if target is AIStatisticsStage.ELEMENT_RECOGNITION:
                try:
                    self._workflow.require_panel_orientation()
                except AIStatisticsWorkflowError as exc:
                    raise InvalidArgument(str(exc)) from exc
            queue_inputs = self._recognition_inputs_locked()
            try:
                ticket = RecognitionTicket(self.admission_directory(target))
            except sqlite3.OperationalError as exc:
                raise self._queue_error(exc) from exc
            try:
                acquired, position = ticket.poll()
            except sqlite3.OperationalError as exc:
                ticket.close()
                raise self._queue_error(exc) from exc
            except BaseException:
                ticket.close()
                raise
            self.recognition_cancelled = False
            self._ticket = ticket
            self._recognition_stage = target
            self._queue_inputs = queue_inputs
            self._queue_position = position
            self._pending_stage = target
            try:
                job = self._jobs.submit(
                    _JOB_KIND[target],
                    partial(self._run_stage, target, ticket),
                    cancel=self._cancel_callback(target),
                    queue_position=position,
                    review_required=True,
                    auto_start=False,
                    on_progress=self._on_job_progress,
                    on_finished=self._on_job_finished,
                )
            except BaseException:
                self._ticket = None
                self._ticket_job_id = None
                self._recognition_stage = None
                self._pending_stage = None
                self._queue_position = 0
                ticket.close()
                raise
            self._job_stages[job.operation_id] = target
            self._ticket_job_id = job.operation_id
            self._active_job_id = job.operation_id
            self._last_job_id = job.operation_id
            if acquired:
                self._pending_stage = None
                self._queue_position = 0
                self._jobs.release(job.operation_id)
            else:
                self._start_admission_thread_locked(job.operation_id, target, ticket)
            self._notify_locked()
            return self._jobs.status(job.operation_id)

    def run_ai_model(self) -> Any:
        """Synchronous recognition entry point for tests and embedded callers."""

        with self._lock:
            if self._shutdown:
                raise WorkspaceBusy("Recognition session is shut down")
            if self.is_running:
                raise WorkspaceBusy("A recognition task is already queued or running")
            stage = AIStatisticsStage.PAGE_CLASSIFICATION
            try:
                ticket = RecognitionTicket(self.admission_directory(stage))
            except sqlite3.OperationalError as exc:
                raise self._queue_error(exc) from exc
            try:
                acquired = ticket.poll()[0]
                if not acquired:
                    raise WorkspaceBusy(
                        "Recognition is busy; use start() to queue without blocking"
                    )
                self._ticket = ticket
                self._recognition_stage = stage
                self._ticket_job_id = None
                self._pending_stage = None
                self._queue_position = 0
                try:
                    result = self._workflow.run_page_classification()
                except AIStatisticsWorkflowError as exc:
                    raise InvalidArgument(str(exc)) from exc
                self._notify_locked()
                return result
            finally:
                if self._ticket is ticket:
                    self._ticket = None
                    self._ticket_job_id = None
                    self._recognition_stage = None
                    self._pending_stage = None
                    self._queue_position = 0
                ticket.close()

    def cancel(self, job_id: str | None = None) -> None:
        """Cancel a queued job, Agent1/Agent2, Agent3 or the Agent4 task."""

        with self._lock:
            if job_id is not None and job_id not in (*self._job_stages, *self._validation_jobs):
                self._jobs.cancel(job_id)
                return
            self.recognition_cancelled = True
            self._workflow.cancel_provider_execution()
            stage_jobs = dict(self._job_stages)
            job_ids = [job_id] if job_id is not None else [*stage_jobs, *self._validation_jobs]
            wakeups = [self._admission_wakeups.get(job_id) for job_id in job_ids]
            # Reflect cancellation immediately for stages that already began;
            # a still-queued job never changed the stage status.  Late progress
            # events are ignored because the stage is no longer RUNNING.
            running_stages = {
                stage
                for job_id, stage in stage_jobs.items()
                if job_id in self._begun_jobs and job_id in job_ids
            }
            if AIStatisticsStage.ELEMENT_RECOGNITION in running_stages:
                self._workflow.cancel_element_recognition()
            if AIStatisticsStage.INFO_RECOGNITION in running_stages:
                self._workflow.cancel_overall_site_recognition()
            if self._validation_jobs.intersection(job_ids):
                self._workflow.cancel_validation()
            if self._pending_stage is not None and self._ticket_job_id in job_ids:
                pending_job = self._ticket_job_id
                self._pending_stage = None
                self._queue_position = 0
                self._release_ticket_locked(pending_job)
            self._notify_locked()
        for wakeup in wakeups:
            if wakeup is not None:
                wakeup.set()
        for job_id in job_ids:
            self._jobs.cancel(job_id)

    def shutdown(self, timeout_ms: int | None = None) -> bool:
        """Stop every recognition worker and release the FIFO lane if it stops."""

        return self._stop_workers(timeout_ms, close=True)

    def stop_for_project_switch(self, timeout_ms: int | None = None) -> bool:
        """Drain old workers while keeping this window's session reusable."""

        return self._stop_workers(timeout_ms, close=False)

    def _stop_workers(self, timeout_ms: int | None, *, close: bool) -> bool:
        if timeout_ms is None:
            timeout_ms = ExecutionConfig.from_env().ai_shutdown_timeout_ms
        deadline = monotonic() + max(0.0, timeout_ms / 1000.0)
        with self._lock:
            self._shutdown = True
            self.recognition_cancelled = True
            job_ids = list(self._jobs.active_job_ids())
            wakeups = [self._admission_wakeups.get(job_id) for job_id in job_ids]
            self._workflow.cancel_provider_execution()
            self._workflow.stop_background_work(clear=True)
            if self._validation_jobs:
                self._workflow.cancel_validation()
            if self._pending_stage is not None and self._ticket_job_id is not None:
                pending_job = self._ticket_job_id
                self._pending_stage = None
                self._queue_position = 0
                self._release_ticket_locked(pending_job)
            self._notify_locked()
        for wakeup in wakeups:
            if wakeup is not None:
                wakeup.set()
        for job_id in job_ids:
            self._jobs.cancel(job_id)
        stopped = True
        for job_id in job_ids:
            remaining = max(0.0, deadline - monotonic())
            if self._jobs.wait(job_id, remaining) is None:
                stopped = False
        with self._lock:
            if stopped:
                if self._ticket_job_id is not None:
                    self._release_ticket_locked(self._ticket_job_id)
                self._pending_stage = None
                self._queue_position = 0
            if not close:
                self._shutdown = False
            if stopped or not close:
                self._notify_locked()
        return stopped

    # -- recognition state edits (RecognitionPort) -----------------------

    def set_current_stage(self, index: int) -> None:
        self._mutate("set_current_stage", index)

    def confirm_current_stage(self) -> int:
        """Confirm the selected stage and start Agent4 validation when required."""

        with self._lock:
            if self._shutdown:
                raise WorkspaceBusy("Recognition session is shut down")
            selected = self._workflow.snapshot.selected_stage
            validating = self._workflow.requires_validation_on_confirm()
            if (
                self.is_running
                and selected
                not in (
                    AIStatisticsStage.ELEMENT_RECOGNITION,
                    AIStatisticsStage.VALIDATION,
                )
            ):
                raise WorkspaceBusy("A recognition task is already queued or running")
            payload = None
            if validating:
                try:
                    # Build the Agent4 payload before advancing: a page without
                    # a PDF size has no PPI, so the stage must stay reviewable.
                    payload = self._workflow.validation_payload()
                except ScalePpiUnavailable as exc:
                    raise InvalidArgument(
                        str(exc), code="scale_unavailable"
                    ) from exc
                except AIStatisticsWorkflowError as exc:
                    raise InvalidArgument(str(exc)) from exc
            try:
                snapshot = self._workflow.confirm_current_stage(
                    defer_validation=validating
                )
            except AIStatisticsWorkflowError as exc:
                raise InvalidArgument(str(exc)) from exc
            if validating:
                self._start_validation_locked(payload)
            self._notify_locked()
            return snapshot.selected_stage.index

    def retry_validation(self) -> OperationStatus:
        with self._lock:
            self._require_not_running_locked("retry validation")
            if self._shutdown:
                raise WorkspaceBusy("Recognition session is shut down")
            try:
                payload = self._workflow.retry_validation()
            except AIStatisticsWorkflowError as exc:
                raise InvalidArgument(str(exc)) from exc
            status = self._start_validation_locked(payload)
            self._notify_locked()
            return status

    def configure_element_recognition(
        self,
        tracker_definitions: tuple[Any, ...],
        default_panel_orientation: Any = None,
        inv_settings: tuple[Any, ...] = (),
        default_offset_snap_step_strings: float = 1.0,
        expected_inv_names: tuple[str, ...] = (),
    ) -> None:
        orientation = (
            PanelOrientation.UNKNOWN
            if default_panel_orientation is None
            else default_panel_orientation
        )
        self._mutate(
            "configure_element_recognition",
            tuple(tracker_definitions),
            orientation,
            tuple(inv_settings),
            default_offset_snap_step_strings,
            tuple(expected_inv_names),
        )

    def update_project_recognition_settings(
        self, orientation: Any, snap_step: float
    ) -> None:
        self._mutate("update_project_recognition_settings", orientation, snap_step)

    def update_inv_recognition_settings(
        self, inv_name: str, orientation: Any | None, snap_step: float
    ) -> None:
        self._mutate(
            "update_inv_recognition_settings",
            inv_name,
            panel_orientation=orientation,
            offset_snap_step_strings=snap_step,
        )

    def update_page_classification(self, page_number: int, page_type: str) -> None:
        self._mutate("update_page_classification", page_number, page_type)

    def update_overall_site_orientation(self, orientation: str | None) -> None:
        self._mutate("update_overall_site_orientation", orientation)

    def update_overall_site_review(
        self, results: tuple[Any, ...], orientation: str | None
    ) -> None:
        self._mutate("update_overall_site_review", tuple(results), orientation)

    def replace_overall_site_extractions(self, results: tuple[Any, ...]) -> None:
        self._mutate("complete_overall_site_recognition", tuple(results))

    def replace_element_result(self, result: Any) -> None:
        self._mutate("replace_element_result", result)

    def publish_prepared_repair(self, result: Any) -> None:
        """Workspace repair runner only: candidate was prepared under its write lock."""
        self._mutate("_publish_prepared_element_result", result)

    def publish_prepared_inv_names(self, prepared: Any) -> None:
        self._mutate("_publish_prepared_inv_names", prepared)

    def recover_element_result(self, result: Any) -> None:
        with self._lock:
            if self._workflow.snapshot.element_recognition_result is not None:
                raise InvalidArgument("Use replace_element_result for an existing result")
            self._mutate("complete_element_recognition", result)

    def replace_element_review(self, tree: Any, *, expected_tree: Any = None) -> None:
        self._mutate("replace_element_review", tree, expected_tree=expected_tree)

    def validate_element_result(self, result: Any) -> Any:
        with self._lock:
            try:
                return self._workflow.validate_element_result(result)
            except AIStatisticsWorkflowError as exc:
                raise InvalidArgument(str(exc)) from exc

    # -- job runners -----------------------------------------------------

    def _run_stage(
        self,
        stage: AIStatisticsStage,
        ticket: RecognitionTicket,
        context: Any,
    ) -> None:
        with self._lock:
            if self._shutdown or context.is_cancelled():
                raise JobCancelled("Recognition was cancelled")
            try:
                self._begin_stage_locked(stage)
            except AIStatisticsWorkflowError as exc:
                raise InvalidArgument(str(exc)) from exc
            self._begun_jobs.add(context.job_id)
            self._notify_locked()
        try:
            if stage is AIStatisticsStage.PAGE_CLASSIFICATION:
                result = self._workflow.classify_page_document(
                    on_progress=context.progress,
                    is_cancelled=context.is_cancelled,
                )
                self._raise_if_cancelled(context)
                with self._lock:
                    self._workflow.complete_page_classification(result)
                    self._notify_locked()
                # The workflow owns the result and its mutable page cache.
                return
            if stage is AIStatisticsStage.INFO_RECOGNITION:
                result = self._workflow.recognize_overall_site_pages(
                    on_progress=context.progress,
                    is_cancelled=context.is_cancelled,
                    on_partial=self._on_overall_partial,
                    on_image=self._on_overall_image,
                )
                self._raise_if_cancelled(context)
                with self._lock:
                    self._workflow.complete_overall_site_recognition(result)
                    self._notify_locked()
                return
            if stage is AIStatisticsStage.ELEMENT_RECOGNITION:
                result = self._workflow.recognize_element_pages(
                    on_progress=context.progress,
                    on_step=self._on_element_step,
                    is_cancelled=context.is_cancelled,
                    admission=ticket.worker_admission,
                    on_partial=self._on_element_partial,
                )
                self._raise_if_cancelled(context)
                with self._lock:
                    self._workflow.complete_element_recognition(result)
                    self._notify_locked()
                return
            raise InvalidArgument(f"Stage cannot be recognized in the background: {stage.name}")
        except (Agent1Cancelled, Agent2Cancelled, Agent3Cancelled) as exc:
            raise JobCancelled(str(exc)) from exc

    @staticmethod
    def _raise_if_cancelled(context: Any) -> None:
        # A late successful result must not overwrite a cancellation, exactly
        # like the view-model thread that checked isInterruptionRequested()
        # before emitting succeeded.
        if context.is_cancelled():
            raise JobCancelled("Recognition was cancelled")

    def _run_validation(self, task: Any, payload: Any, context: Any) -> Any:
        try:
            return task.run(
                _validate_entry(),
                payload,
                is_cancelled=context.is_cancelled,
            )
        except TaskCancelled as exc:
            raise JobCancelled(str(exc)) from exc

    # -- JobManager callbacks (invoked on worker threads) ----------------

    def _on_job_progress(self, update: JobUpdate) -> None:
        with self._lock:
            stage = self._job_stages.get(update.job_id)
            if stage is not None:
                try:
                    if stage is AIStatisticsStage.PAGE_CLASSIFICATION:
                        self._workflow.update_page_classification_progress(
                            update.completed, update.total
                        )
                    elif stage is AIStatisticsStage.INFO_RECOGNITION:
                        self._workflow.update_information_recognition_progress(
                            update.completed, update.total
                        )
                    elif stage is AIStatisticsStage.ELEMENT_RECOGNITION:
                        self._workflow.update_element_recognition_progress(
                            update.completed, update.total
                        )
                except Exception:  # pragma: no cover - defensive
                    logger.exception("recognition.progress failed")
            self._notify_locked()

    def _on_job_finished(self, update: JobUpdate) -> None:
        with self._lock:
            if update.kind == _VALIDATION_JOB_KIND or update.job_id in self._validation_jobs:
                self._validation_jobs.discard(update.job_id)
                try:
                    if update.status == "succeeded":
                        self._workflow.complete_validation(update.result)
                    elif update.status == "failed":
                        self._workflow.fail_validation(
                            update.error or "Agent4 validation failed."
                        )
                    elif update.status == "cancelled":
                        self._workflow.cancel_validation()
                except Exception:  # pragma: no cover - defensive
                    logger.exception("recognition.validation commit failed")
                    self._workflow.fail_validation(
                        update.error or "Agent4 validation failed."
                    )
            stage = self._job_stages.pop(update.job_id, None)
            if stage is not None:
                if update.status == "failed":
                    self._fail_stage_locked(
                        stage, update.error or "Recognition failed."
                    )
                elif update.status == "cancelled" and update.job_id in self._begun_jobs:
                    self._cancel_stage_locked(stage)
                self._begun_jobs.discard(update.job_id)
                self._release_ticket_locked(update.job_id)
                if self._active_job_id == update.job_id:
                    self._active_job_id = None
            self._notify_locked()

    def _on_element_step(self, update: Any) -> None:
        with self._lock:
            try:
                self._workflow.update_element_recognition_step(update)
            except Exception:  # pragma: no cover - defensive
                logger.exception("recognition.element step failed")
            self._notify_locked()

    def _on_element_partial(self, result: Any) -> None:
        with self._lock:
            self._workflow.update_element_partial(result)
            self._notify_locked()

    def _on_overall_partial(self, results: Any) -> None:
        with self._lock:
            self._workflow.update_overall_partial(results)
            self._notify_locked()

    def _on_overall_image(self) -> None:
        with self._lock:
            self._notify_locked()

    # -- admission -------------------------------------------------------

    def _start_admission_thread_locked(
        self,
        job_id: str,
        stage: AIStatisticsStage,
        ticket: RecognitionTicket,
    ) -> None:
        wakeup = Event()
        self._admission_wakeups[job_id] = wakeup
        thread = Thread(
            target=self._admit,
            args=(job_id, stage, ticket, wakeup),
            name=f"recognition-admission-{job_id[:8]}",
            daemon=True,
        )
        self._admission_threads[job_id] = thread
        thread.start()

    def _admit(
        self,
        job_id: str,
        stage: AIStatisticsStage,
        ticket: RecognitionTicket,
        wakeup: Event,
    ) -> None:
        try:
            while True:
                with self._lock:
                    if self._ticket is not ticket or self._pending_stage is None:
                        return
                if ticket.closed:
                    return
                try:
                    acquired, position = ticket.poll()
                except sqlite3.OperationalError as exc:
                    if is_queue_busy(exc):
                        # Retain the FIFO ticket and retry when the short-lived
                        # DB lock clears; never release a still-pending job.
                        wakeup.wait(_QUEUE_POLL_SECONDS)
                        continue
                    self._admission_failed(job_id, stage, exc)
                    return
                except RuntimeError:
                    # The ticket was closed by a concurrent cancellation or by
                    # the job completion callback; nothing left to admit.
                    if ticket.closed:
                        return
                    self._admission_failed(job_id, stage, RuntimeError("Queue poll failed"))
                    return
                except Exception as exc:
                    self._admission_failed(job_id, stage, exc)
                    return
                with self._lock:
                    if self._ticket is not ticket or self._pending_stage is None:
                        return
                    if acquired:
                        try:
                            if self._recognition_inputs_locked() != self._queue_inputs:
                                raise InvalidArgument(
                                    "Recognition inputs changed while queued; "
                                    "submit the stage again"
                                )
                            if self._workflow.snapshot.selected_stage is not stage:
                                self._workflow.set_current_stage(stage.index)
                        except Exception as exc:
                            self._admission_failed_locked(job_id, stage, exc)
                            return
                        self._pending_stage = None
                        self._recognition_stage = stage
                        self._queue_position = 0
                        self._jobs.set_queue_position(job_id, 0)
                        self._jobs.release(job_id)
                        self._notify_locked()
                        return
                    if position != self._queue_position:
                        self._queue_position = position
                        self._jobs.set_queue_position(job_id, position)
                        self._notify_locked()
                wakeup.wait(_QUEUE_POLL_SECONDS)
        finally:
            with self._lock:
                self._admission_threads.pop(job_id, None)
                self._admission_wakeups.pop(job_id, None)

    def _admission_failed(
        self,
        job_id: str,
        stage: AIStatisticsStage,
        exc: BaseException,
    ) -> None:
        with self._lock:
            self._admission_failed_locked(job_id, stage, exc)

    def _admission_failed_locked(
        self,
        job_id: str,
        stage: AIStatisticsStage,
        exc: BaseException,
    ) -> None:
        if job_id not in self._job_stages:
            # Cancelled or already finished; only keep observers in sync.
            self._notify_locked()
            return
        message = str(exc)
        self._pending_stage = None
        self._queue_position = 0
        self._job_stages.pop(job_id, None)
        self._begun_jobs.discard(job_id)
        if self._active_job_id == job_id:
            self._active_job_id = None
        self._release_ticket_locked(job_id)
        self._fail_stage_locked(stage, message)
        self._jobs.fail(job_id, message)
        self._notify_locked()

    # -- validation ------------------------------------------------------

    def _start_validation_locked(self, payload: Any) -> OperationStatus:
        from ..ai_statistics.process_task import ProcessTask

        task = ProcessTask()
        try:
            job = self._jobs.submit(
                _VALIDATION_JOB_KIND,
                partial(self._run_validation, task, payload),
                cancel=task.cancel,
                on_progress=self._on_job_progress,
                on_finished=self._on_job_finished,
            )
        except Exception as exc:
            # The stage already moved to Validation/RUNNING; never leave it
            # running without a worker.
            self._workflow.fail_validation(str(exc))
            raise
        self._validation_jobs.add(job.operation_id)
        self._last_validation_job_id = job.operation_id
        return job

    # -- internal helpers -------------------------------------------------

    def _mutate(self, method_name: str, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            try:
                result = getattr(self._workflow, method_name)(*args, **kwargs)
            except AIStatisticsWorkflowError as exc:
                raise InvalidArgument(str(exc)) from exc
            self._notify_locked()
            return result

    def _require_not_running_locked(self, action: str) -> None:
        if self.is_running:
            raise WorkspaceBusy(f"Cannot {action} while AI is running.")

    def _resolve_stage_locked(self, stage: Any) -> AIStatisticsStage:
        if stage is None or stage == "all":
            snapshot = self._workflow.snapshot
            if snapshot.page_classification is None:
                return AIStatisticsStage.PAGE_CLASSIFICATION
            if snapshot.overall_site_retry_pending or not snapshot.overall_site_extractions:
                return AIStatisticsStage.INFO_RECOGNITION
            return AIStatisticsStage.ELEMENT_RECOGNITION
        if isinstance(stage, AIStatisticsStage):
            return stage
        if type(stage) is int and stage in (0, 1, 2):
            return AIStatisticsStage.from_index(stage)
        raise InvalidArgument("stage must be 'all', 0, 1 or 2")

    def _apply_orientation_locked(
        self, stage: AIStatisticsStage, orientation: str
    ) -> None:
        try:
            if stage is AIStatisticsStage.INFO_RECOGNITION:
                self._workflow.update_overall_site_orientation(orientation)
            elif stage is AIStatisticsStage.ELEMENT_RECOGNITION:
                extractions = self._workflow.snapshot.overall_site_extractions
                if extractions:
                    self._workflow.update_overall_site_review(
                        tuple(extractions), orientation
                    )
                else:
                    self._workflow.update_overall_site_orientation(orientation)
        except AIStatisticsWorkflowError as exc:
            raise InvalidArgument(str(exc)) from exc

    def _recognition_inputs_locked(self) -> tuple[Any, ...]:
        snapshot = self._workflow.snapshot
        return (
            snapshot.pdf_path,
            id(snapshot.page_classification),
            id(snapshot.overall_site_extractions),
            id(snapshot.element_recognition_result),
            repr(self._workflow.element_recognition_request_metadata),
        )

    def _begin_stage_locked(self, stage: AIStatisticsStage) -> None:
        if stage is AIStatisticsStage.PAGE_CLASSIFICATION:
            self._workflow.begin_page_classification()
        elif stage is AIStatisticsStage.INFO_RECOGNITION:
            self._workflow.begin_overall_site_recognition()
        elif stage is AIStatisticsStage.ELEMENT_RECOGNITION:
            self._workflow.begin_element_recognition()
        else:
            raise InvalidArgument(
                f"Stage cannot be recognized in the background: {stage.name}"
            )

    def _fail_stage_locked(self, stage: AIStatisticsStage, message: str) -> None:
        try:
            if stage is AIStatisticsStage.PAGE_CLASSIFICATION:
                self._workflow.fail_page_classification(message)
            elif stage is AIStatisticsStage.INFO_RECOGNITION:
                self._workflow.fail_overall_site_recognition(message)
            elif stage is AIStatisticsStage.ELEMENT_RECOGNITION:
                self._workflow.fail_element_recognition(message)
        except Exception:  # pragma: no cover - defensive
            logger.exception("recognition.fail stage=%s", stage)

    def _cancel_stage_locked(self, stage: AIStatisticsStage) -> None:
        try:
            if stage is AIStatisticsStage.PAGE_CLASSIFICATION:
                self._workflow.cancel_page_classification()
            elif stage is AIStatisticsStage.INFO_RECOGNITION:
                self._workflow.cancel_overall_site_recognition()
            elif stage is AIStatisticsStage.ELEMENT_RECOGNITION:
                self._workflow.cancel_element_recognition()
        except Exception:  # pragma: no cover - defensive
            logger.exception("recognition.cancel stage=%s", stage)

    def _release_ticket_locked(self, job_id: str) -> None:
        if self._ticket_job_id != job_id:
            return
        ticket = self._ticket
        self._ticket = None
        self._ticket_job_id = None
        self._recognition_stage = None
        self._pending_stage = None
        self._queue_position = 0
        if ticket is not None:
            ticket.close()

    def _cancel_callback(self, stage: AIStatisticsStage) -> Callable[[], None]:
        if stage is AIStatisticsStage.ELEMENT_RECOGNITION:
            return self._workflow.cancel_element_execution
        return self._workflow.cancel_provider_execution

    @staticmethod
    def _queue_error(exc: sqlite3.OperationalError) -> BaseException:
        if is_queue_busy(exc):
            return WorkspaceBusy(f"Recognition queue is busy: {exc}")
        return exc

    def _notify_locked(self) -> None:
        callback = self._on_change
        if callback is None:
            return
        try:
            callback(frozenset({"recognition"}))
        except Exception:  # pragma: no cover - defensive
            logger.exception("recognition.on_change failed")


def _validate_entry() -> Callable[..., Any]:
    """Return the Agent4 process entry, imported lazily like the view model."""

    from ..ai_statistics.provider_processes import validate

    return validate
