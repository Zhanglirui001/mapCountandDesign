"""Bind persistent project records to both the AI and Count workspaces."""
from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import QObject, Qt, Signal

from ...application.ai_statistics.models import AIStatisticsStage, AIStatisticsStageStatus
from ...application.project_history import ProjectHistoryStore, serialize_history_payload
from ...application.version_manager import VersionManager
from ...models import Project
from ...i18n import tr
from ..window_tasks import WindowTasks


class ProjectHistoryController(QObject):
    saved = Signal(str)
    failed = Signal(str)
    close_ready = Signal()
    agent3_draft_changed = Signal(bool)
    _save_ready = Signal()
    _save_finished = Signal(object, object, bool)

    def __init__(self, app, ai_tab, parent=None, store=None):
        super().__init__(parent)
        self.app = app
        self.tab = ai_tab
        self.ai = ai_tab._view_model
        self.store = store or ProjectHistoryStore()
        from ...application.workspace.history import WorkspaceHistory
        self._history = WorkspaceHistory(app._session, self.ai.workflow, self.store, tr)
        self.ai._workspace.history = self._history
        self.ai._workspace.review.save_history = lambda: self._history.flush(self.ai._workspace.call_on_owner)
        self._suspended = False
        self._tasks = WindowTasks(self)
        self._autosave_requested = False
        self._manual_save = None
        self._saving = None
        self._saving_draft = None
        self._flushing = False
        self._agent3_draft = None
        self._draft_result = None
        self._agent3_status = self.ai.workflow.status_for(AIStatisticsStage.ELEMENT_RECOGNITION)
        self._close_checkpoint = None
        self._save_ready.connect(self._start_save, Qt.ConnectionType.QueuedConnection)
        self._save_finished.connect(self._finish_save, Qt.ConnectionType.QueuedConnection)
        self._tasks.idle.connect(self._start_save, Qt.ConnectionType.QueuedConnection)
        self.ai.history_imported = self._imported
        self.ai.save_history = self.flush
        self.ai.state_changed.connect(self._workflow_changed)
        self.ai.agent3_edited.connect(self._mark_agent3_draft)
        self.ai.agent3_confirmed.connect(self.request_save)
        self.app.state_changed.connect(self.autosave)
        self.app.before_project_replaced = self._leaving_project

    def _leaving_project(self):
        if not self._suspended:
            checkpoint = self.flush()
            self.ensure_current(checkpoint)
            self._history.bind(None, None)

    @property
    def project_id(self):
        return self._history.project_id

    @property
    def _last_payload(self):
        return self._history.last_payload

    def _payload(self):
        return self._history.payload()

    def _imported(self, path):
        # The gateway already committed the durable PDF before acknowledging import.
        self.tab._restore_project_pdf_document()
        self.app.synchronize_project()
        self.saved.emit(self.project_id)

    def autosave(self, *_):
        if self._suspended or self.project_id is None or self._autosave_requested or self.has_agent3_draft:
            return
        self._autosave_requested = True
        if self._saving is None:
            self._save_ready.emit()

    @property
    def has_agent3_draft(self):
        return self._agent3_draft is not None and self._history.is_bound(self._agent3_draft)

    def _mark_agent3_draft(self):
        if self.project_id is None or self._suspended:
            return
        self._agent3_draft = self._history.checkpoint()
        self._draft_result = self.ai.workflow.snapshot.element_recognition_result
        self._autosave_requested = False
        self.agent3_draft_changed.emit(True)

    def _clear_agent3_draft(self, captured):
        if captured is not None and captured is self._agent3_draft:
            self._agent3_draft = None
            self._draft_result = None
            self.agent3_draft_changed.emit(False)

    def _workflow_changed(self, _state):
        snapshot = self.ai.workflow.snapshot
        status = snapshot.stage_statuses[AIStatisticsStage.ELEMENT_RECOGNITION.index]
        previous_status, self._agent3_status = self._agent3_status, status
        if self._agent3_draft is not None and (
            not self.has_agent3_draft or (
                snapshot.element_recognition_result is not self._draft_result
                and status == AIStatisticsStageStatus.RESULT_READY
            )
        ):
            self._clear_agent3_draft(self._agent3_draft)
        if self.has_agent3_draft and status == AIStatisticsStageStatus.CONFIRMED and previous_status != status:
            self.request_save()
        self.autosave()

    def request_save(self):
        if self._suspended or self.project_id is None:
            return
        checkpoint = self._history.checkpoint()
        if self._saving is not None and checkpoint.matches(self._saving):
            return
        self._manual_save = checkpoint
        if self._saving is None:
            self._save_ready.emit()

    @property
    def save_pending(self):
        return self._saving is not None or self._manual_save is not None or self._autosave_requested

    def defer_close(self):
        if not self._flushing and self._saving is None and self._manual_save is None:
            return False
        self._close_checkpoint = self._history.checkpoint()
        if not self._flushing:
            self.request_save()
        return True

    def _start_save(self):
        workspace = self.ai._workspace
        if self._suspended or workspace.closed or self.busy or self._saving is not None or not self.save_pending:
            return
        if not workspace.write_lock.acquire_or_notify(self._wake_save):
            return
        try:
            manual = self._manual_save is not None and self._history.is_bound(self._manual_save)
            requested = manual or (self._autosave_requested and not self.has_agent3_draft)
            self._manual_save = None
            self._autosave_requested = False
            checkpoint = self._history.checkpoint()
            draft = self._agent3_draft if manual else None
            future = self._history.enqueue_save(checkpoint) if requested else None
        except Exception as exc:
            self._close_checkpoint = None
            self.failed.emit(str(exc))
            return
        finally:
            workspace.write_lock.release()

        if future is not None:
            self._saving = checkpoint
            self._saving_draft = draft
            future.add_done_callback(lambda result: self._wake_save(checkpoint, result, manual))
        else:
            if manual:
                self._clear_agent3_draft(draft)
                self.saved.emit(self.project_id)
            self._finish_pending_close()

    def _wake_save(self, *args):
        try:
            if args:
                self._save_finished.emit(*args)
            else:
                self._save_ready.emit()
        except RuntimeError:
            # The window may have closed before the worker posted its result.
            pass

    def _finish_save(self, checkpoint, future, manual):
        self._saving = None
        captured_draft, self._saving_draft = self._saving_draft, None
        if self._history.is_bound(checkpoint) and not self.ai._workspace.closed:
            try:
                changed = future.result()
                self._clear_agent3_draft(captured_draft)
                if changed or manual:
                    self.saved.emit(self.project_id)
            except Exception as exc:
                self._close_checkpoint = None
                self.failed.emit(str(exc))
        if self.save_pending:
            self._save_ready.emit()
        elif not self._flushing:
            self._finish_pending_close()

    def _finish_pending_close(self):
        checkpoint, self._close_checkpoint = self._close_checkpoint, None
        if checkpoint is not None and self._history.is_bound(checkpoint):
            self.close_ready.emit()

    @property
    def busy(self):
        return self._tasks.running

    def flush(self):
        if self._suspended or self.project_id is None:
            return None
        workspace = self.ai._workspace
        if self.busy or not workspace.write_lock.acquire(blocking=False):
            raise RuntimeError("Another project operation is running")
        try:
            checkpoint = self._history.checkpoint()
            draft = self._agent3_draft
            future = self._history.enqueue_save(checkpoint)
            self._manual_save = None
            self._autosave_requested = False
        finally:
            workspace.write_lock.release()
        self._flushing = future is not None
        try:
            changed = future is not None and self._tasks.run(future.result)
        except Exception:
            self._close_checkpoint = None
            raise
        finally:
            self._flushing = False
        if self._history.is_bound(checkpoint):
            self._clear_agent3_draft(draft)
            if changed:
                self.saved.emit(self.project_id)
        if not self.save_pending:
            self._finish_pending_close()
        return checkpoint

    def ensure_current(self, checkpoint):
        if checkpoint is not None and not checkpoint.matches(self._history.checkpoint()):
            raise RuntimeError("The current project changed while it was being saved")

    def resume(self, project_id):
        workspace = self.ai._workspace
        recognition = self.ai._recognition
        before = (workspace.project_revision, recognition.input_revision)

        def load():
            payload, path = self.store.load(project_id)
            if payload.get("format") != 1:
                raise ValueError("Unsupported history format")
            project = Project.from_dict(payload["project"])
            version = VersionManager.from_dict(payload["project"]["version_tree"], tr)
            from ...application.ai_statistics import AIStatisticsWorkflow
            from ...application.core.persistence import ProjectPersistenceService

            snapshot, settings = AIStatisticsWorkflow.decode_history(payload["workflow"], path)
            # Resume at the latest saved result, regardless of the last tab browsed.
            latest = AIStatisticsStage.PAGE_CLASSIFICATION
            if snapshot.validation_report is not None:
                latest = AIStatisticsStage.VALIDATION
            elif snapshot.element_recognition_result is not None:
                latest = AIStatisticsStage.ELEMENT_RECOGNITION
            elif snapshot.overall_site_extractions or snapshot.overall_site_retry_pending:
                latest = AIStatisticsStage.INFO_RECOGNITION
            candidate = AIStatisticsWorkflow()
            candidate.apply_history(replace(snapshot, selected_stage=latest, active_stage=latest), settings)
            fingerprint = serialize_history_payload({
                "format": 1,
                "project": ProjectPersistenceService().build_payload(project, version),
                "workflow": candidate.history_payload(),
                "export_path": None,
            })
            return path, project, version, candidate, fingerprint

        path, project, version, candidate, fingerprint = self._tasks.run(load)
        from ..views.ai_statistics.helpers.pdf_upload import load_pdf_document
        from PySide6.QtPdf import QPdfDocument
        document = QPdfDocument(self.tab)

        def adopt():
            if (workspace.project_revision, recognition.input_revision) != before:
                raise RuntimeError("The current project changed while the history was read")
            self._suspended = True
            try:
                self.app._session.install_document(project, version)
                recognition.restore_drawing(candidate)
                self._history.bind(project_id, fingerprint)
                workspace._scale_preview_job_id = None
                self.tab._adopt_history_pdf(document, path)
                self.app.synchronize_project()
                self.ai._publish()
            finally:
                self._suspended = False

        def switch():
            if not workspace.write_lock.acquire(blocking=False):
                raise RuntimeError("Another project operation is running")
            try:
                if (workspace.project_revision, recognition.input_revision) != before:
                    raise RuntimeError("The current project changed while the history was read")
                workspace.call_on_owner(lambda: self.ensure_current(checkpoint))
                if not recognition.stop_for_project_switch():
                    raise RuntimeError("The current recognition task has not stopped yet")
                workspace.call_on_owner(adopt)
            finally:
                workspace.write_lock.release()

        try:
            error, count = load_pdf_document(document, path)
            if error is not None or count != candidate.snapshot.page_count:
                raise ValueError("Saved drawing is unreadable or page count differs")
            checkpoint = self.flush()
            self._tasks.run(switch)
        finally:
            if document is not self.tab._pdf_document:
                document.close()
                document.deleteLater()

    def delete(self, project_id):
        if project_id == self.project_id:
            self._suspended = True
            try:
                if not self._tasks.run(self.ai._recognition.stop_for_project_switch):
                    raise RuntimeError("The current recognition task has not stopped yet")
                self.tab._pdf_document.close()
                self._tasks.run(lambda: self._history.delete(project_id))
                self._history.bind(None, None)
                self.ai.clear_pdf()
                self.app.new_project()
            finally:
                self._suspended = False
                self._save_ready.emit()
        else:
            self._tasks.run(lambda: self._history.delete(project_id))
