"""Typed commands, queries and results for the workspace boundary.

These objects are intentionally free of Qt, HTTP and MCP imports.  Adapters
translate their protocol into these types; handlers translate them into domain
calls.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Any, Literal, Mapping

from .errors import WorkspaceErrorInfo


@dataclass(frozen=True, kw_only=True)
class Principal:
    """Source label for operation notifications."""

    kind: Literal["user", "agent", "automation"] = "user"
    id: str = "local"


@dataclass(frozen=True, kw_only=True)
class CommandContext:
    """Per-call context supplied by an adapter."""

    principal: Principal = field(default_factory=Principal)
    deadline_s: float | None = None
    correlation_id: str = ""
    cancelled: Callable[[], bool] | None = None


@dataclass(frozen=True, kw_only=True)
class Command:
    """Base class for state-changing operations."""

    request_id: str = ""
    expected_revision: int | None = None
    expected_project_revision: int | None = None
    expected_review_revision: int | None = None
    expected_workspace_revision: int | None = None


@dataclass(frozen=True, kw_only=True)
class Query:
    """Base class for read-only operations."""


# ---------------------------------------------------------------------------
# Input / recognition lifecycle
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class ImportPdf(Command):
    path: str
    replace_existing: bool = False
    project_type: str = ""
    eor: str = ""


@dataclass(frozen=True, kw_only=True)
class ClearPdf(Command):
    pass


@dataclass(frozen=True, kw_only=True)
class StartRecognition(Command):
    stage: str | int = "all"
    panel_orientation: str | None = None


@dataclass(frozen=True, kw_only=True)
class CancelRecognition(Command):
    job_id: str | None = None


@dataclass(frozen=True, kw_only=True)
class RetryValidation(Command):
    pass


Region = tuple[float, float, float, float]


@dataclass(frozen=True, kw_only=True)
class ProbeYolo(Command):
    model_type: Literal["tracker", "box"]
    page_number: int | None = None
    image_path: str | None = None
    bbox: Region | None = None


@dataclass(frozen=True, kw_only=True)
class ProbeBlockTable(Command):
    page_number: int | None = None
    image_path: str | None = None
    regions: tuple[Region, ...] = ()


@dataclass(frozen=True, kw_only=True)
class ProbeNodeName(Command):
    page_number: int
    entity_id: str | None = None
    bbox: Region | None = None


@dataclass(frozen=True, kw_only=True)
class ProbeOverallPage(Command):
    page_number: int


@dataclass(frozen=True, kw_only=True)
class SelectStage(Command):
    index: int


@dataclass(frozen=True, kw_only=True)
class ConfirmCurrentStage(Command):
    pass


# ---------------------------------------------------------------------------
# Recognition state edits
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class UpdatePageClassification(Command):
    page_number: int
    page_type: str


@dataclass(frozen=True, kw_only=True)
class UpdateOverallSiteOrientation(Command):
    orientation: str | None


@dataclass(frozen=True, kw_only=True)
class UpdateOverallSiteReview(Command):
    results: tuple[Any, ...]
    orientation: str | None


@dataclass(frozen=True, kw_only=True)
class ReplaceOverallSiteExtractions(Command):
    results: tuple[Any, ...]


@dataclass(frozen=True, kw_only=True)
class ReplaceElementResult(Command):
    result: Any


@dataclass(frozen=True, kw_only=True)
class ReplaceElementReview(Command):
    tree: Any
    expected_tree: Any = None


@dataclass(frozen=True, kw_only=True)
class ConfigElementRecognition(Command):
    tracker_definitions: tuple[Any, ...] = ()
    default_panel_orientation: Any = None
    inv_settings: tuple[Any, ...] = ()
    default_offset_snap_step_strings: float = 1.0
    expected_inv_names: tuple[str, ...] = ()


@dataclass(frozen=True, kw_only=True)
class UpdateProjectRecognitionSettings(Command):
    orientation: Any
    snap_step: float


@dataclass(frozen=True, kw_only=True)
class UpdateInvRecognitionSettings(Command):
    inv_name: str
    orientation: Any | None
    snap_step: float


# ---------------------------------------------------------------------------
# Review / corrections
# ---------------------------------------------------------------------------

CORRECTION_BATCH_MAX = 300


@dataclass(frozen=True, kw_only=True)
class PreviewCorrections(Command):
    project_id: str
    operations: tuple[dict[str, Any], ...]
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class PreviewInvNames(Command):
    project_id: str
    renames: dict[str, str]
    evidence_ids: tuple[str, ...]
    reason: str


@dataclass(frozen=True, kw_only=True)
class ApplyCorrections(Command):
    project_id: str
    preview_id: str


@dataclass(frozen=True, kw_only=True)
class StartRepairPlan(Command):
    project_id: str
    operations: tuple[dict[str, Any], ...]
    evidence_ids: tuple[str, ...]
    batch_size: int = CORRECTION_BATCH_MAX


@dataclass(frozen=True, kw_only=True)
class ResumeRepairPlan(Command):
    project_id: str
    plan_id: str | None = None
    plan_path: str | None = None
    evidence_ids: tuple[str, ...] = ()


@dataclass(frozen=True, kw_only=True)
class GetRepairPlan(Query):
    project_id: str
    plan_id: str


@dataclass(frozen=True, kw_only=True)
class PreviewStageCorrections(Command):
    project_id: str
    stage: int
    changes: tuple[dict[str, Any], ...]
    evidence_ids: tuple[str, ...]
    reason: str
    partial: bool = False


@dataclass(frozen=True, kw_only=True)
class PreviewProjectContext(Command):
    project_id: str
    project_type: str
    eor: str
    reason: str


@dataclass(frozen=True, kw_only=True)
class ConfirmStageReview(Command):
    project_id: str
    stage: int
    evidence_ids: tuple[str, ...] = ()
    notes: str = ""
    panel_orientation: str | None = None
    gap_resolutions: list[dict[str, Any]] | None = None
    threshold_review_decision: str | None = None
    accept_layout_gaps: bool = False


@dataclass(frozen=True, kw_only=True)
class ImportToProject(Command):
    payload: dict[str, Any]


@dataclass(frozen=True, kw_only=True)
class ImportReviewedToCount(Command):
    project_id: str
    replace_existing: bool = False


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class GetStatus(Query):
    pass


@dataclass(frozen=True, kw_only=True)
class GetSnapshot(Query):
    pass


@dataclass(frozen=True, kw_only=True)
class GetProjectContext(Query):
    detail: Literal["compact", "full"] = "compact"
    stage: int | None = None
    page_number: int | None = None


REVIEW_PAGE_LIMIT_MAX = 100
EVIDENCE_SIZE_MIN = 256
EVIDENCE_SIZE_MAX = 2400


@dataclass(frozen=True, kw_only=True)
class ListReviewIssues(Query):
    page_number: int | None = None
    level: str | None = None
    stage: str | None = None
    view: str = "groups"
    offset: int = 0
    limit: int = 50


@dataclass(frozen=True, kw_only=True)
class GetEvidence(Query):
    page_number: int
    bbox: tuple[float, ...] | None = None
    max_size: int | None = None
    native: bool = False


@dataclass(frozen=True, kw_only=True)
class GetReviewSummary(Query):
    pass


@dataclass(frozen=True, kw_only=True)
class GetArtifact(Query):
    kind: Literal["source_pdf", "page_png", "stage_json"]
    page_number: int | None = None
    stage: Literal[0, 1, 2, 3] | None = None
    resolution: Literal["page", "recognition"] = "page"


@dataclass(frozen=True, kw_only=True)
class GetValidationDiff(Query):
    page_number: int | None = None
    inv: str | None = None
    node: str | None = None
    offset: int = 0
    limit: int = 50


@dataclass(frozen=True, kw_only=True)
class GetJobStatus(Query):
    job_id: str | None = None


@dataclass(frozen=True, kw_only=True)
class WaitForJob(Query):
    job_id: str
    timeout_s: float = 30.0


# ---------------------------------------------------------------------------
# DTOs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OperationStatus:
    operation_id: str
    kind: str = ""
    status: Literal["queued", "running", "succeeded", "failed", "cancelled"] = "queued"
    progress_completed: int = 0
    progress_total: int = 0
    queue_position: int = 0
    detail: str = ""
    error: str | None = None
    review_required: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "kind": self.kind,
            "status": self.status,
            "progress_completed": self.progress_completed,
            "progress_total": self.progress_total,
            "queue_position": self.queue_position,
            "detail": self.detail,
            "error": self.error,
            "review_required": self.review_required,
        }


@dataclass(frozen=True)
class Result:
    ok: bool
    value: dict[str, Any] | None = None
    error: WorkspaceErrorInfo | None = None
    revision: int | None = None
    operation_id: str | None = None

    @classmethod
    def success(
        cls,
        value: Mapping[str, Any] | None = None,
        *,
        revision: int | None = None,
        operation_id: str | None = None,
    ) -> "Result":
        return cls(
            ok=True,
            value=dict(value) if value is not None else None,
            revision=revision,
            operation_id=operation_id,
        )

    @classmethod
    def failure(
        cls,
        error: WorkspaceErrorInfo,
        *,
        revision: int | None = None,
    ) -> "Result":
        return cls(ok=False, error=error, revision=revision)


@dataclass(frozen=True)
class WorkspaceSnapshot:
    workspace_id: str
    revision: int
    project_revision: int
    review_revision: int
    recognition: Any
    pdf_path: Path | None
    page_count: int
    selected_stage: int
    stage_statuses: tuple[str, ...]
    panel_orientation: str
    jobs: tuple[OperationStatus, ...] = ()
    review_complete: bool = False
    project_type: str = ""
    eor: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "workspace_id": self.workspace_id,
            "revision": self.revision,
            "project_revision": self.project_revision,
            "review_revision": self.review_revision,
            "pdf_path": str(self.pdf_path) if self.pdf_path else None,
            "page_count": self.page_count,
            "selected_stage": self.selected_stage,
            "stage_statuses": list(self.stage_statuses),
            "panel_orientation": self.panel_orientation,
            "jobs": [job.to_dict() for job in self.jobs],
            "review_complete": self.review_complete,
            "project_type": self.project_type,
            "eor": self.eor,
        }
