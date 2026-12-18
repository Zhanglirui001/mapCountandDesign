"""Durable project history shared by desktop and bridge imports (no Qt)."""

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from weakref import ReferenceType, ref

from ..ai_statistics import AIStatisticsWorkflow
from ..ai_statistics.models import AIStatisticsStageStatus
from ..core.persistence import ProjectPersistenceService
from ..project_history import serialize_history_payload
from ..version_manager import VersionManager
from ...file_integrity import attach_file_integrity
from ...models import Project


@dataclass(frozen=True)
class ArchivedDrawing:
    project_id: str
    path: Path
    fingerprint: bytes
    project: Project
    version: VersionManager


@dataclass(frozen=True)
class HistoryCheckpoint:
    binding: object
    project: tuple
    workflow_refs: tuple[object, ...]

    def matches(self, other: "HistoryCheckpoint") -> bool:
        return self.binding is other.binding and self.project == other.project and all(
            current is saved for current, saved in zip(self.workflow_refs, other.workflow_refs, strict=True)
        )


@dataclass
class _HistoryBinding:
    project_id: str | None
    fingerprint: bytes | None
    token: object = field(default_factory=object)
    saved_checkpoint: HistoryCheckpoint | None = None
    last_submission: tuple[HistoryCheckpoint, ReferenceType[Future[bool]]] | None = None


class WorkspaceHistory:
    def __init__(self, project, workflow, store, translate: Callable[[str, str], str]):
        self.project = project
        self.workflow = workflow
        self.store = store
        self._translate = translate
        self._binding = _HistoryBinding(None, None)
        self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="project-history")

    @property
    def project_id(self):
        return self._binding.project_id

    @property
    def last_payload(self):
        return self._binding.fingerprint

    def payload(self):
        return {"format": 1, "project": self.project.build_recovery_payload(),
                "workflow": self.workflow.history_payload(),
                "export_path": str(self.project.current_file) if self.project.current_file is not None else None}

    def prepare_import(self, path, pages, project_type, eor):
        """Persist a candidate drawing without changing the live workflow."""
        persistence = ProjectPersistenceService()
        draft = AIStatisticsWorkflow()
        draft.load_pdf(path, pages, project_type=project_type, eor=eor)
        project = persistence.new_project()
        version = VersionManager(self._translate)
        payload = {
            "format": 1,
            "project": persistence.build_payload(project, version),
            "workflow": draft.history_payload(),
            "export_path": None,
        }
        project_id = self.store.create(path, payload)
        try:
            _, local_pdf = self.store.load(project_id)
        except Exception:
            self.store.delete(project_id)
            raise
        return ArchivedDrawing(
            project_id, local_pdf, serialize_history_payload(payload), project, version
        )

    def accept_import(self, drawing: ArchivedDrawing):
        """Bind the prepared archive to the current window on its owner thread."""
        self.project.install_document(drawing.project, drawing.version)
        self.bind(drawing.project_id, drawing.fingerprint)

    def bind(self, project_id, fingerprint):
        self._binding = _HistoryBinding(project_id, fingerprint)
        if fingerprint is not None:
            self._binding.saved_checkpoint = self.checkpoint()

    def checkpoint(self) -> HistoryCheckpoint:
        version = self.project.version_manager
        return HistoryCheckpoint(
            self._binding.token, (self.project.revision, self.project.current_file, version.current_id),
            self.workflow.history_content_refs(),
        )

    def is_bound(self, checkpoint: HistoryCheckpoint) -> bool:
        return checkpoint.binding is self._binding.token

    def enqueue_save(self, checkpoint: HistoryCheckpoint) -> Future[bool] | None:
        """Capture under the caller's write guard and persist in submission order."""
        binding = self._binding
        project_id = binding.project_id
        if project_id is None or self.workflow.snapshot.pdf_path is None:
            return None
        submission = binding.last_submission
        pending = submission[1]() if submission is not None else None
        if pending is not None and not pending.done():
            if checkpoint.matches(submission[0]):
                return pending
        else:
            saved = binding.saved_checkpoint
            if saved is not None and checkpoint.matches(saved):
                return None
        project = self.project.capture_recovery_document()
        workflow = self.workflow.capture_history()
        export_path = self.project.current_file
        snapshot = workflow[0]
        if (all(status is AIStatisticsStageStatus.CONFIRMED for status in snapshot.stage_statuses[:3])
                and snapshot.validation_report is not None):
            status = "Completed"
        else:
            stage = snapshot.furthest_stage or snapshot.active_stage or snapshot.selected_stage
            status = f"Agent{stage.index + 1}"

        def write() -> bool:
            payload = {
                "format": 1, "project": attach_file_integrity(project),
                "workflow": AIStatisticsWorkflow.encode_history(workflow),
                "export_path": str(export_path) if export_path is not None else None,
            }
            fingerprint = serialize_history_payload(payload)
            changed = fingerprint != binding.fingerprint
            if changed:
                self.store.save(project_id, fingerprint, status)
                binding.fingerprint = fingerprint
            binding.saved_checkpoint = checkpoint
            return changed

        future = self._writer.submit(write)
        binding.last_submission = (checkpoint, ref(future))
        return future

    def flush(self, on_owner=lambda action: action()) -> bool:
        """Wait for a durable checkpoint from a serialized workspace command."""
        future = on_owner(lambda: self.enqueue_save(self.checkpoint()))
        return future is not None and future.result()

    def delete(self, project_id):
        self._writer.submit(self.store.delete, project_id).result()
