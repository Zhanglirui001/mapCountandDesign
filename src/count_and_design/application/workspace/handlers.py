"""Command and query handlers behind the workspace gateway.

Each handler is a small translation from a typed Command/Query to the
authoritative session object.  Handlers never import Qt, HTTP or MCP, never
take a lock of their own (the gateway serializes writers) and never swallow
errors they cannot classify: validation problems raise WorkspaceError or
ValueError so the gateway can map them onto a Result.

Compatibility notes live next to the handler they affect.  Wire-shape concerns
(window_id, JSON envelopes, MCP content blocks) stay in the transport layer.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from ..ai_statistics import (
    AIStatisticsStage,
    AIStatisticsStageStatus,
    AIStatisticsWorkflowError,
    EOR_OPTIONS,
    PROJECT_TYPE_OPTIONS,
    import_agent4_payload_to_project,
    pdf_page_count,
)
from . import agent_operations
from .contracts import (
    ApplyCorrections,
    StartRepairPlan,
    ResumeRepairPlan,
    GetRepairPlan,
    CancelRecognition,
    ClearPdf,
    Command,
    CommandContext,
    ConfirmCurrentStage,
    ConfirmStageReview,
    ConfigElementRecognition,
    GetEvidence,
    GetArtifact,
    GetJobStatus,
    GetProjectContext,
    GetReviewSummary,
    GetSnapshot,
    GetStatus,
    GetValidationDiff,
    ImportPdf,
    ImportToProject,
    ImportReviewedToCount,
    ListReviewIssues,
    PreviewCorrections,
    PreviewInvNames,
    PreviewStageCorrections,
    PreviewProjectContext,
    Query,
    ReplaceElementResult,
    ReplaceElementReview,
    ReplaceOverallSiteExtractions,
    Result,
    RetryValidation,
    SelectStage,
    StartRecognition,
    UpdateInvRecognitionSettings,
    UpdateOverallSiteOrientation,
    UpdateOverallSiteReview,
    UpdatePageClassification,
    UpdateProjectRecognitionSettings,
    WaitForJob,
)
from .errors import (
    InvalidArgument,
    NotFound,
    WorkspaceBusy,
    WorkspaceErrorInfo,
)

if TYPE_CHECKING:
    from ..count.commands import (
        AddRackingEntry,
        CreateChild,
        CreateLynxPreset,
        DeleteItem,
        MoveItems,
        PasteItem,
        RemoveRackingEntry,
        RenumberItems,
        SetLynxPreset,
        SortItems,
        UpdateItemField,
        UpdateProjectField,
    )

PANEL_ORIENTATIONS: frozenset[str] = frozenset({"P-N", "P-S", "P-E", "P-W", "P-B", "N-B"})

# Verbatim legacy GuiBridge wording: callers match on "new_window=True".
EXISTING_PDF_MESSAGE = (
    "This window already contains a PDF, even if recognition has not started. "
    "Use start_session(new_window=True) to import another project. "
    "Use replace_existing=True only when the user explicitly requests replacement."
)

IMPORT_COMMIT_DESCRIPTION = "version.import_ai_statistics"

_PDF_EXTENSION = ".pdf"

# Count item type -> the version description the CountTabViewModel used for the
# same edit, so history labels do not change when the command path is used.
_COUNT_ITEM_FIELD_DESCRIPTIONS = {
    "inv": "version.edit_inv_properties",
    "node": "version.edit_node_properties",
    "row": "version.edit_row_properties",
}


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def execute_command(workspace: Any, command: Command, ctx: CommandContext) -> Result:
    """Run one typed command against the workspace and return a Result."""

    handler = _COMMAND_HANDLERS.get(type(command))
    if handler is None:
        handler = _count_command_handlers().get(type(command))
    if handler is None:
        raise NotFound(f"Unsupported command: {type(command).__name__}")
    return handler(workspace, command, ctx)


def execute_query(workspace: Any, query: Query, ctx: CommandContext) -> Result:
    """Run one typed query against the workspace and return a Result."""

    handler = _QUERY_HANDLERS.get(type(query))
    if handler is None:
        raise NotFound(f"Unsupported query: {type(query).__name__}")
    return handler(workspace, query, ctx)


def wait_for_job_status(workspace: Any, job_id: str, timeout_s: float, *, cli: bool = False) -> Result:
    """Block until the job is terminal; never touches review state.

    Shared by the WaitForJob query and WorkspaceGateway.wait so a long wait
    does not have to hold the gateway write lock or force a review sync.
    """

    try:
        timeout = float(timeout_s)
    except (TypeError, ValueError) as exc:
        raise InvalidArgument("timeout_s must be a number of seconds") from exc
    if not math.isfinite(timeout) or timeout < 0:
        raise InvalidArgument("timeout_s must be a finite non-negative number")
    status = _wait_job(workspace, job_id, timeout)
    if status is None:
        return Result.failure(
            WorkspaceErrorInfo(
                code="timeout",
                message=f"Job {job_id} did not finish within {timeout:g} s",
                details={"job_id": job_id, "timeout_s": timeout,
                         "recovery": {"kind": "query_job", "op": "get_job_status", "args": {"job_id": job_id}}},
                retryable=True,
            ),
            revision=workspace.revision,
        )
    return Result.success(
        {"job": _public_job(workspace, status, cli=cli)},
        revision=workspace.revision,
        operation_id=status.operation_id,
    )


# ---------------------------------------------------------------------------
# Input / recognition lifecycle
# ---------------------------------------------------------------------------


def _handle_import_pdf(workspace: Any, command: ImportPdf, ctx: CommandContext) -> Result:
    from .review.drawing_context import drawing_context_input, import_input_response

    if any(s.kind == "repair_plan" and s.status in {"queued", "running"} for s in workspace.jobs.snapshot()):
        raise WorkspaceBusy("Cancel the repair plan before replacing its drawing")
    snapshot = workspace.recognition.snapshot
    if snapshot.pdf_path is not None and command.replace_existing is not True:
        raise InvalidArgument(EXISTING_PDF_MESSAGE)
    required = drawing_context_input(command.project_type, command.eor)
    if required:
        if ctx.principal.id == "CLI":
            raise InvalidArgument(required["message"], code="input_required",
                                  details={"fields": required["fields"], "next_action": "import_pdf"})
        return Result.success({**workspace.review.status(), **import_input_response(required)}, revision=workspace.revision)
    path, page_count = _validate_pdf(command.path)
    if (command.project_type or command.eor) and (
        command.project_type not in PROJECT_TYPE_OPTIONS
        or command.eor not in EOR_OPTIONS
    ):
        raise InvalidArgument("Supply both a valid project_type and EOR when importing a PDF.")
    def check_cancelled() -> None:
        if ctx.cancelled is not None and ctx.cancelled():
            raise InvalidArgument("Drawing import cancelled", code="cancelled")

    check_cancelled()
    history = getattr(workspace, "history", None)
    if history is not None:
        workspace.recognition.require_idle()
        before = workspace.project_revision
        history.flush(workspace.call_on_owner)
        prepared = history.prepare_import(path, page_count, command.project_type, command.eor)

        def adopt() -> None:
            check_cancelled()
            if workspace.project_revision != before:
                raise WorkspaceBusy("The current project changed while the drawing was read")
            workspace.recognition.load_pdf(
                prepared.path, page_count,
                project_type=command.project_type, eor=command.eor,
            )
            history.accept_import(prepared)

        try:
            _, archived_pages = _validate_pdf(prepared.path)
            if archived_pages != page_count:
                raise InvalidArgument("The drawing changed while it was being copied")
            workspace.call_on_owner(adopt)
        except Exception:
            history.store.delete(prepared.project_id)
            raise
    else:
        workspace.recognition.load_pdf(
            path, page_count, project_type=command.project_type, eor=command.eor,
        )
    workspace._scale_preview_job_id = None
    return _status_result(workspace)


def _handle_clear_pdf(workspace: Any, command: ClearPdf, ctx: CommandContext) -> Result:
    if any(s.kind == "repair_plan" and s.status in {"queued", "running"} for s in workspace.jobs.snapshot()):
        raise WorkspaceBusy("Cancel the repair plan before clearing its drawing")
    history = getattr(workspace, "history", None)
    if history is not None:
        history.flush(workspace.call_on_owner)

    def clear() -> None:
        workspace.recognition.clear_pdf()
        if history is not None:
            history.bind(None, None)

    workspace.call_on_owner(clear)
    workspace._scale_preview_job_id = None
    return _status_result(workspace)


def _handle_start_recognition(
    workspace: Any, command: StartRecognition, ctx: CommandContext
) -> Result:
    recognition = workspace.recognition
    from .review.drawing_context import drawing_context_input, import_input_response
    drawing = recognition.snapshot.drawing_context
    required = drawing_context_input(drawing.project_type, drawing.eor)
    if required:
        return Result.success({**workspace.review.status(), **import_input_response(required)}, revision=workspace.revision)
    if _is_running(workspace):
        # Same wording as ReviewService.require_idle in the legacy bridge.
        raise WorkspaceBusy("Wait for the active recognition task to finish")
    orientation = command.panel_orientation
    if orientation is not None and orientation not in PANEL_ORIENTATIONS:
        raise InvalidArgument("Invalid panel_orientation")
    # The legacy bridge synced review state before the prior-stage review gate.
    workspace.review.sync()
    snapshot = recognition.snapshot
    index = _resolve_stage_index(snapshot, command.stage)
    if index == 2 and snapshot.overall_site_retry_pending:
        raise InvalidArgument("Finish Agent2 recognition before continuing to Agent3",
                              code="review_required", details={"stage": 1, "next_action": "start_recognition"})
    stage_reviews = workspace.review.stage_reviews
    for prior in range(index):
        if str(prior) not in stage_reviews:
            raise InvalidArgument(
                f"Agent{prior + 1} requires confirm_stage_review before continuing",
                code="review_required", details={
                    "stage": prior, "next_action": "get_project_context",
                    "recovery": {"kind": "review_stage", "op": "get_project_context", "args": {"stage": prior}},
                },
            )
        if prior == 0:
            workspace.review.require_classification_review()
        if snapshot.stage_statuses[prior] != AIStatisticsStageStatus.CONFIRMED:
            raise InvalidArgument("Previous workflow stage is not confirmed")
    if snapshot.selected_stage.index != index:
        recognition.set_current_stage(index)
    status = recognition.start(index, orientation)
    review_status = workspace.review.status()
    job = {
        "job_id": status.operation_id,
        "operation_id": status.operation_id,
        "kind": status.kind,
        "stage": index,
        "status": status.status,
        "queue_position": status.queue_position,
        "review_required": status.review_required,
        "panel_orientation": review_status.get("panel_orientation"),
    }
    payload = {
        **review_status,
        "job_id": status.operation_id,
        "job": job,
        # Kept for the legacy bridge status shape (MCP clients read them).
        "recognition_queued": _queue_state(workspace)[0],
        "queue_position": status.queue_position,
    }
    return Result.success(
        payload, revision=workspace.revision, operation_id=status.operation_id
    )


def _handle_cancel_recognition(
    workspace: Any, command: CancelRecognition, ctx: CommandContext
) -> Result:
    recognition = workspace.recognition
    if command.job_id is not None:
        status = _job_status_or_none(workspace, command.job_id)
        if status is None:
            raise NotFound("Unknown job_id", details=_unknown_job_details(command.job_id))
        if status.status in {"queued", "running"}:
            if status.kind in agent_operations.PROBE_KINDS or status.kind in {"scale_preview", "repair_plan"}:
                workspace.jobs.cancel(command.job_id)
            else:
                recognition.cancel(command.job_id)
        return Result.success({"job": _public_job(workspace, _job_status_or_none(workspace, command.job_id),
                                                  cli=ctx.principal.id == "CLI")},
                              operation_id=command.job_id)
    # Capture before cancelling: the finished callback may clear the active id.
    job_id = _active_job_id(workspace)
    if job_id and _job_status_or_none(workspace, job_id).kind in {"scale_preview", "repair_plan"}:
        workspace.jobs.cancel(job_id)
    else:
        recognition.cancel()
    status = _job_status_or_none(workspace, job_id) if job_id else None
    payload = {
        **workspace.review.status(),
        "job": _public_job(workspace, status, cli=ctx.principal.id == "CLI"),
    }
    return Result.success(
        payload,
        revision=workspace.revision,
        operation_id=status.operation_id if status is not None else None,
    )


def _handle_confirm_current_stage(
    workspace: Any, command: ConfirmCurrentStage, ctx: CommandContext
) -> Result:
    workspace.recognition.confirm_current_stage()
    return _status_result(workspace)


def _handle_select_stage(workspace: Any, command: SelectStage, ctx: CommandContext) -> Result:
    workspace.recognition.set_current_stage(command.index)
    return _status_result(workspace)


# ---------------------------------------------------------------------------
# Recognition state edits
# ---------------------------------------------------------------------------


def _handle_update_page_classification(
    workspace: Any, command: UpdatePageClassification, ctx: CommandContext
) -> Result:
    workspace.recognition.update_page_classification(command.page_number, command.page_type)
    return _status_result(workspace)


def _handle_update_overall_site_orientation(
    workspace: Any, command: UpdateOverallSiteOrientation, ctx: CommandContext
) -> Result:
    workspace.recognition.update_overall_site_orientation(command.orientation)
    return _status_result(workspace)


def _handle_update_overall_site_review(
    workspace: Any, command: UpdateOverallSiteReview, ctx: CommandContext
) -> Result:
    workspace.recognition.update_overall_site_review(
        tuple(command.results or ()), command.orientation
    )
    return _status_result(workspace)


def _handle_replace_overall_site_extractions(
    workspace: Any, command: ReplaceOverallSiteExtractions, ctx: CommandContext
) -> Result:
    workspace.recognition.replace_overall_site_extractions(tuple(command.results or ()))
    return _status_result(workspace)


def _handle_replace_element_result(
    workspace: Any, command: ReplaceElementResult, ctx: CommandContext
) -> Result:
    workspace.recognition.replace_element_result(command.result)
    return _status_result(workspace)


def _handle_replace_element_review(
    workspace: Any, command: ReplaceElementReview, ctx: CommandContext
) -> Result:
    if command.expected_tree is None:
        workspace.recognition.replace_element_review(command.tree)
    else:
        workspace.recognition.replace_element_review(command.tree, expected_tree=command.expected_tree)
    return _status_result(workspace)


def _handle_configure_element_recognition(
    workspace: Any, command: ConfigElementRecognition, ctx: CommandContext
) -> Result:
    workspace.recognition.configure_element_recognition(
        tuple(command.tracker_definitions or ()),
        command.default_panel_orientation,
        tuple(command.inv_settings or ()),
        command.default_offset_snap_step_strings,
        tuple(command.expected_inv_names or ()),
    )
    return _status_result(workspace)


def _handle_update_project_recognition_settings(
    workspace: Any, command: UpdateProjectRecognitionSettings, ctx: CommandContext
) -> Result:
    workspace.recognition.update_project_recognition_settings(
        command.orientation, command.snap_step
    )
    return _status_result(workspace)


def _handle_update_inv_recognition_settings(
    workspace: Any, command: UpdateInvRecognitionSettings, ctx: CommandContext
) -> Result:
    workspace.recognition.update_inv_recognition_settings(
        command.inv_name, command.orientation, command.snap_step
    )
    return _status_result(workspace)


# ---------------------------------------------------------------------------
# Review / corrections
# ---------------------------------------------------------------------------


def _submit_repair_plan(workspace, plans, plan):
    status = workspace.jobs.submit("repair_plan", lambda job: plans.run(workspace, plan["plan_id"], job),
                                   auto_start=False)
    plan.update(status="running", job_id=status.operation_id, error=None)
    plans.save(plan)
    workspace.jobs.release(status.operation_id)
    return Result.success({**plans.summary(plan), "job_id": status.operation_id, "job": status.to_dict()},
                          revision=workspace.revision, operation_id=status.operation_id)


def _handle_start_repair_plan(workspace, command, ctx):
    from .review.repair_plans import RepairPlans
    if _is_running(workspace) or workspace.jobs.active_job_ids():
        raise WorkspaceBusy("Wait for the active job before starting a repair plan")
    plans = RepairPlans(workspace.review)
    plan = plans.create(command.project_id, _review_base_revision(workspace, command),
                        list(command.operations), list(command.evidence_ids), command.batch_size)
    return _submit_repair_plan(workspace, plans, plan)


def _handle_resume_repair_plan(workspace, command, ctx):
    from .review.repair_plans import RepairPlans
    if _is_running(workspace) or workspace.jobs.active_job_ids():
        raise WorkspaceBusy("Wait for the active job before resuming a repair plan")
    workspace.review.sync()
    if command.project_id != workspace.review.project_id:
        raise InvalidArgument("Project mismatch")
    if bool(command.plan_id) == bool(command.plan_path):
        raise InvalidArgument("Supply exactly one of plan_id or plan_path")
    plans = RepairPlans(workspace.review)
    plan = plans.adopt(command.plan_path) if command.plan_path else plans.load(command.plan_id)
    plans.check_source(plan)
    plans.recover_pending(plan)
    if command.evidence_ids:
        plans.refresh(plan, list(command.evidence_ids))
    if plan["status"] in {"completed", "completed_needs_review"}:
        return Result.success(plans.summary(plan), revision=workspace.revision)
    return _submit_repair_plan(workspace, plans, plan)


def _handle_get_repair_plan(workspace, query, ctx):
    from .review.repair_plans import RepairPlans
    workspace.review.sync()
    if query.project_id != workspace.review.project_id:
        raise InvalidArgument("Project mismatch")
    plans = RepairPlans(workspace.review)
    plan = plans.load(query.plan_id)
    value = plans.summary(plan)
    status = workspace.jobs.status_or_none(plan.get("job_id", ""))
    value["can_resume"] = plan["status"] not in {"completed", "completed_needs_review"} and (
        status is None or status.status in {"succeeded", "failed", "cancelled"})
    if status is not None:
        value["job"] = status.to_dict()
    return Result.success(value, revision=workspace.revision)


def _handle_preview_inv_names(workspace, command, ctx):
    value = workspace.review.preview_inv_names(command.project_id, _review_base_revision(workspace,command),
        command.renames, list(command.evidence_ids), command.reason)
    return Result.success(value,revision=workspace.revision)


def _handle_preview_corrections(
    workspace: Any, command: PreviewCorrections, ctx: CommandContext
) -> Result:
    base_revision = _review_base_revision(workspace, command)
    operations = list(command.operations or ())
    evidence = list(command.evidence_ids or ())
    if any(op.get("op") == "recognize_scale_region" for op in operations):
        if _is_running(workspace) or workspace.jobs.active_job_ids():
            raise WorkspaceBusy("Wait for the active recognition task to finish")
        tasks = _call_review(workspace.review.scale_tasks, command.project_id, base_revision, operations, evidence)
        def runner(job):
            from .review.scale_edits import recognize_regions
            measured = recognize_regions(tasks)
            job.raise_if_cancelled()
            with workspace.write_lock:
                job.raise_if_cancelled()
                return workspace.review.preview(command.project_id, base_revision, operations, evidence, scale_results=measured)
        status = workspace.jobs.submit("scale_preview", runner)
        workspace._scale_preview_job_id = status.operation_id
        return Result.success({"job_id": status.operation_id, "job": status.to_dict()}, revision=workspace.revision, operation_id=status.operation_id)
    value = _call_review(workspace.review.preview, command.project_id, base_revision, operations, evidence)
    return Result.success(value, revision=workspace.revision)


def _handle_apply_corrections(
    workspace: Any, command: ApplyCorrections, ctx: CommandContext
) -> Result:
    base_revision = _review_base_revision(workspace, command)
    value = _call_review(
        workspace.review.apply,
        command.project_id,
        base_revision,
        command.preview_id,
        command.request_id,
    )
    return Result.success(value, revision=workspace.revision)


def _handle_preview_stage_corrections(
    workspace: Any, command: PreviewStageCorrections, ctx: CommandContext
) -> Result:
    base_revision = _review_base_revision(workspace, command)
    value = _call_review(
        workspace.review.preview_stage_corrections,
        command.project_id,
        base_revision,
        command.stage,
        list(command.changes or ()),
        list(command.evidence_ids or ()),
        command.reason,
        **({"partial": command.partial} if command.partial else {}),
    )
    if ctx.principal.id == "CLI":
        value = {**value, "review_revision": workspace.review.revision}
    return Result.success(value, revision=workspace.revision)


def _handle_confirm_stage_review(
    workspace: Any, command: ConfirmStageReview, ctx: CommandContext
) -> Result:
    base_revision = _review_base_revision(workspace, command)
    if type(command.accept_layout_gaps) is not bool:
        raise InvalidArgument("accept_layout_gaps must be a boolean")
    if command.accept_layout_gaps and (ctx.principal.kind != "user" or ctx.principal.id != "gui"):
        raise InvalidArgument("Only an explicit GUI user confirmation can accept uninspected layout gaps")
    if ctx.principal.id == "CLI" and command.stage == 0 and not command.gap_resolutions:
        gaps = workspace.review.classification_review()["layout_gaps"]
        if gaps:
            raise InvalidArgument("Inspect the Layout gaps or correct their classification before confirming",
                                  code="input_required", details={
                                      "page_numbers": gaps, "fields": ["gap_resolutions", "evidence_ids"],
                                      "options": ["correct_classification", "resolve_non_layout_gap"],
                                      "next_action": "get_review_evidence",
                                  })
    if ctx.principal.id == "CLI" and command.stage == 1 and command.panel_orientation is None:
        required = workspace.review.status().get("required_user_input")
        if required and required.get("field") == "panel_orientation":
            raise InvalidArgument(required["message"], code="input_required", details={
                "field": required["field"], "options": required["options"], "next_action": "confirm_stage_review",
            })
    value = _call_review(
        workspace.review.confirm_stage_review,
        command.project_id,
        base_revision,
        command.stage,
        list(command.evidence_ids or ()),
        command.notes,
        command.panel_orientation,
        gap_resolutions=command.gap_resolutions,
        threshold_review_decision=command.threshold_review_decision,
        **({"accept_layout_gaps": True} if command.accept_layout_gaps else {}),
    )
    if command.stage == 2 and ctx.principal.id == "CLI":
        job = _job_status_or_none(workspace, workspace.recognition.last_validation_job_id)
        if job is not None and job.kind == "agent4":
            value = {**value, "job_id": job.operation_id, "job": _public_job(workspace, job, cli=True)}
    return Result.success(value, revision=workspace.revision)


def _handle_preview_project_context(workspace, command, ctx):
    value = _call_review(workspace.review.preview_project_context, command.project_id,
        _review_base_revision(workspace, command), command.project_type, command.eor, command.reason)
    return Result.success(value, revision=workspace.revision)


def _handle_import_to_project(
    workspace: Any, command: ImportToProject, ctx: CommandContext
) -> Result:
    payload = command.payload
    if not isinstance(payload, Mapping):
        raise InvalidArgument("payload must be an Agent4 JSON object")
    session = workspace.project
    project = getattr(session, "project", session)
    to_dict = getattr(project, "to_dict", None)
    if not callable(to_dict):
        raise InvalidArgument("The workspace has no project to import into")
    pre = to_dict()
    try:
        import_agent4_payload_to_project(project, payload)
    except (KeyError, TypeError, AttributeError) as exc:
        raise InvalidArgument(f"Invalid Agent4 payload: {exc}") from exc
    commit = getattr(session, "commit", None)
    if callable(commit):
        # ProjectSession.commit() marks the project revision itself, which
        # publishes the single "project" change event through on_change.
        commit(pre, IMPORT_COMMIT_DESCRIPTION)
    if not _publishes_project_change(session, commit):
        # Compatibility fallback for a session that does not own a revision.
        workspace.bump_project()
    return _status_result(workspace)


# ---------------------------------------------------------------------------
# Count project edits
# ---------------------------------------------------------------------------


def _count_editor() -> Any:
    from ..count import CountEditor

    return CountEditor()


def _workspace_project(workspace: Any) -> tuple[Any, Any]:
    """Return the project session and the editable Project it owns."""

    session = getattr(workspace, "project", None)
    project = getattr(session, "project", session)
    if project is None or not callable(getattr(project, "to_dict", None)):
        raise InvalidArgument("The workspace has no editable project")
    return session, project


def _count_result(result: Any, workspace: Any) -> Result:
    payload: dict[str, Any] = {
        "changed": bool(getattr(result, "changed", False))
    }
    for name in ("created", "fallback"):
        value = getattr(result, name, None)
        if value is not None:
            payload[name] = value
    names = tuple(getattr(result, "names", ()) or ())
    if names:
        payload["names"] = list(names)
    for name in ("error_title", "error_message"):
        value = str(getattr(result, name, "") or "")
        if value:
            payload[name] = value
    return Result.success(payload, revision=workspace.revision)


def _run_count_edit(
    workspace: Any,
    description: str,
    mutate: Callable[[Any, Any], Any],
) -> Result:
    """Run one CountEditor mutation and commit exactly one project version.

    ProjectSession.commit records the version and bumps the project revision
    only when the serialised project really changed.  A session without that
    bookkeeping keeps the explicit workspace bump used by import_to_project.
    """

    from ..count import CountEditError

    session, project = _workspace_project(workspace)
    pre = project.to_dict()
    editor = _count_editor()
    try:
        result = mutate(editor, project)
    except CountEditError as exc:
        details: dict[str, Any] = {"title": exc.title}
        if exc.title_key:
            details["title_key"] = exc.title_key
        if exc.message_key:
            details["message_key"] = exc.message_key
        raise InvalidArgument(exc.message, details=details) from exc

    commit = getattr(session, "commit", None)
    if callable(commit):
        commit(pre, description)
    if not _publishes_project_change(session, commit):
        bump = getattr(workspace, "bump_project", None)
        if callable(bump) and pre != project.to_dict():
            bump()
    return _count_result(result, workspace)


def _handle_count_update_project_field(
    workspace: Any, command: "UpdateProjectField", ctx: CommandContext
) -> Result:
    return _run_count_edit(
        workspace,
        "version.edit_project_properties",
        lambda editor, project: editor.update_project_field(
            project, command.field_name, command.value
        ),
    )


def _handle_count_update_item_field(
    workspace: Any, command: "UpdateItemField", ctx: CommandContext
) -> Result:
    item_type = str(getattr(command, "item_type", "") or "")
    description = _COUNT_ITEM_FIELD_DESCRIPTIONS.get(item_type)
    if description is None:
        raise InvalidArgument("item_type must be inv, node or row")
    item = command.item
    if item is None:
        raise InvalidArgument("item is required")

    def mutate(editor: Any, project: Any) -> Any:
        if item_type == "inv":
            return editor.update_inv_field(
                item,
                command.field_name,
                command.value,
                project=project,
            )
        if item_type == "node":
            return editor.update_node_field(
                item,
                command.field_name,
                command.value,
                project=project,
            )
        return editor.update_row_field(
            project, item, command.field_name, command.value
        )

    return _run_count_edit(workspace, description, mutate)


def _handle_count_set_lynx_preset(
    workspace: Any, command: "SetLynxPreset", ctx: CommandContext
) -> Result:
    return _run_count_edit(
        workspace,
        "version.edit_lynx_preset",
        lambda editor, project: editor.set_lynx_preset(
            project, command.target, command.value
        ),
    )


def _handle_count_create_lynx_preset(
    workspace: Any, command: "CreateLynxPreset", ctx: CommandContext
) -> Result:
    return _run_count_edit(
        workspace,
        "version.create_lynx_preset",
        lambda editor, project: editor.create_lynx_preset(
            project, command.target
        ),
    )


def _handle_count_add_racking_entry(
    workspace: Any, command: "AddRackingEntry", ctx: CommandContext
) -> Result:
    if command.row is None:
        raise InvalidArgument("row is required")
    return _run_count_edit(
        workspace,
        "version.add_racking_entry",
        lambda editor, project: editor.add_racking_entry(command.row),
    )


def _handle_count_remove_racking_entry(
    workspace: Any, command: "RemoveRackingEntry", ctx: CommandContext
) -> Result:
    if command.row is None:
        raise InvalidArgument("row is required")
    return _run_count_edit(
        workspace,
        "version.remove_racking_entry",
        lambda editor, project: editor.remove_racking_entry(
            command.row, command.index
        ),
    )


def _handle_count_create_child(
    workspace: Any, command: "CreateChild", ctx: CommandContext
) -> Result:
    def mutate(editor: Any, project: Any) -> Any:
        item = command.item
        if item is None:
            if command.item_type != "project":
                raise InvalidArgument("item is required for this item_type")
            item = project
        return editor.create_child(project, command.item_type, item)

    return _run_count_edit(workspace, "version.add_item", mutate)


def _handle_count_paste_item(
    workspace: Any, command: "PasteItem", ctx: CommandContext
) -> Result:
    def mutate(editor: Any, project: Any) -> Any:
        item = command.item
        if item is None:
            if command.item_type != "project":
                raise InvalidArgument("item is required for this item_type")
            item = project
        return editor.paste_item(
            project, command.item_type, item, command.clipboard
        )

    return _run_count_edit(workspace, "version.paste_item", mutate)


def _handle_count_delete_item(
    workspace: Any, command: "DeleteItem", ctx: CommandContext
) -> Result:
    def mutate(editor: Any, project: Any) -> Any:
        item = command.item
        if item is None:
            if command.item_type != "project":
                raise InvalidArgument("item is required for this item_type")
            item = project
        return editor.delete_item(project, command.item_type, item)

    return _run_count_edit(workspace, "version.delete_item", mutate)


def _handle_count_move_items(
    workspace: Any, command: "MoveItems", ctx: CommandContext
) -> Result:
    collection = command.collection
    if collection is None:
        raise InvalidArgument("collection is required")
    return _run_count_edit(
        workspace,
        "version.reorder_count_items",
        lambda editor, project: editor.move_items(
            collection,
            tuple(command.selected or ()),
            command.target,
            command.after,
        ),
    )


def _handle_count_sort_items(
    workspace: Any, command: "SortItems", ctx: CommandContext
) -> Result:
    collection = command.collection
    if collection is None:
        raise InvalidArgument("collection is required")
    return _run_count_edit(
        workspace,
        "version.sort_count_items",
        lambda editor, project: editor.sort_items(
            collection,
            tuple(command.selected or ()),
            command.field,
            command.descending,
            project,
            command.voltage_report,
        ),
    )


def _handle_count_renumber_items(
    workspace: Any, command: "RenumberItems", ctx: CommandContext
) -> Result:
    collection = command.collection
    if collection is None:
        raise InvalidArgument("collection is required")
    return _run_count_edit(
        workspace,
        "version.renumber_count_items",
        lambda editor, project: editor.renumber_items(
            collection, tuple(command.selected or ())
        ),
    )


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------


def _handle_get_status(workspace: Any, query: GetStatus, ctx: CommandContext) -> Result:
    status = dict(workspace.review.status())
    workspace_revision = workspace.revision
    status.update(
        {
            "workspace_id": workspace.workspace_id,
            # Gateway revision (all authoritative commits), replacing the review
            # revision that review.status() reports under the same key.
            "revision": workspace_revision,
            "project_revision": workspace.project_revision,
            "review_revision": workspace.review.revision,
        }
    )
    if ctx.principal.id == "CLI":
        status.update(agent_operations.agent4_status(workspace))
    return Result.success(status, revision=workspace_revision)


def _handle_get_snapshot(workspace: Any, query: GetSnapshot, ctx: CommandContext) -> Result:
    snapshot = workspace.snapshot()
    return Result.success(snapshot.to_dict(), revision=snapshot.revision)


def _handle_get_job_status(
    workspace: Any, query: GetJobStatus, ctx: CommandContext
) -> Result:
    job_id = query.job_id
    if job_id is not None:
        status = _job_status_or_none(workspace, job_id)
        if status is None:
            # Verbatim legacy message.
            raise InvalidArgument("Unknown job_id", details=_unknown_job_details(job_id))
    else:
        status = _current_job_status(workspace)
    recognition_queued, queue_position = _queue_state(workspace)
    payload = {
        **workspace.review.status(),
        "job": _public_job(workspace, status, cli=ctx.principal.id == "CLI"),
        "recognition_queued": recognition_queued,
        "queue_position": queue_position,
    }
    return Result.success(
        payload,
        revision=workspace.revision,
        operation_id=status.operation_id if status is not None else None,
    )


def _handle_get_project_context(
    workspace: Any, query: GetProjectContext, ctx: CommandContext
) -> Result:
    value = _call_review(workspace.review.context, query.detail, query.stage)
    if query.page_number is not None:
        page = query.page_number
        if type(page) is not int or not 1 <= page <= value["page_count"]:
            raise InvalidArgument("page_number must identify a page of the current PDF")
        value["page_classification"] = [item for item in value["page_classification"] if item["page_number"] == page]
        for key, lists in {"agent1_review": ("pages", "suspicious_pages"),
                           "agent2_review": ("extractions", "findings")}.items():
            if key in value:
                for field in lists:
                    value[key][field] = [item for item in value[key][field] if item["page_number"] == page]
    elif ctx.principal.id == "CLI" and query.detail == "compact" and "agent1_review" in value:
        classification = value["agent1_review"]
        needs_review = set(classification["review_pages"])
        classification["pages"] = [item for item in classification["pages"] if item["page_number"] in needs_review]
        value.pop("page_classification", None)
    return Result.success(value, revision=workspace.revision)


def _handle_list_review_issues(
    workspace: Any, query: ListReviewIssues, ctx: CommandContext
) -> Result:
    value = _call_review(
        workspace.review.issues,
        query.page_number,
        query.level,
        query.stage,
        query.view,
        query.offset,
        query.limit,
        **({"include_state": True} if ctx.principal.id == "CLI" else {}),
    )
    return Result.success(value, revision=workspace.revision)


def _handle_get_review_evidence(
    workspace: Any, query: GetEvidence, ctx: CommandContext
) -> Result:
    # The review core requires normalized xyxy as a list; a JSON list already
    # is one, but a typed tuple must be converted at the boundary.
    bbox = list(query.bbox) if query.bbox is not None else None
    value = _call_review(
        workspace.review.evidence, query.page_number, bbox, query.max_size,
        **({"native": True} if query.native else {}),
    )
    return Result.success(value, revision=workspace.revision)


def _handle_get_review_summary(
    workspace: Any, query: GetReviewSummary, ctx: CommandContext
) -> Result:
    value = _call_review(workspace.review.summary)
    return Result.success(value, revision=workspace.revision)


def _handle_wait_for_job(workspace: Any, query: WaitForJob, ctx: CommandContext) -> Result:
    return wait_for_job_status(workspace, query.job_id, query.timeout_s, cli=ctx.principal.id == "CLI")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _publishes_project_change(session: Any, commit: Any) -> bool:
    """Whether the session reports a committed project change by itself.

    ProjectSession keeps a revision and calls mark_changed() from commit(),
    whose on_change binding publishes the workspace event.  Only a session
    without that bookkeeping needs the explicit bump_project() fallback.
    """

    return (
        callable(commit)
        and getattr(session, "revision", None) is not None
        and callable(getattr(session, "mark_changed", None))
    )


def _validate_pdf(value: Any) -> tuple[Path, int]:
    """Validate an import candidate; return the resolved path and page count."""

    if not isinstance(value, (str, Path)) or not str(value):
        raise InvalidArgument("Use an absolute local PDF path")
    path = Path(value)
    if not path.is_absolute():
        raise InvalidArgument("Use an absolute local PDF path")
    if path.suffix.lower() != _PDF_EXTENSION:
        raise InvalidArgument("Unsupported file type; a PDF file is required")
    if not path.is_file():
        raise InvalidArgument(f"PDF not found: {path}")
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise InvalidArgument(f"Cannot read the PDF: {exc}") from exc
    if size <= 0:
        raise InvalidArgument("The PDF has no readable pages")
    try:
        page_count = pdf_page_count(path)
    except RuntimeError as exc:
        raise InvalidArgument(str(exc)) from exc
    if page_count <= 0:
        raise InvalidArgument("The PDF has no readable pages")
    return path, page_count


def _resolve_stage_index(snapshot: Any, stage: Any) -> int:
    """Reproduce the legacy bridge stage selection exactly."""

    if stage is None or stage == "all":
        if snapshot.page_classification is None:
            return 0
        if snapshot.overall_site_retry_pending or not snapshot.overall_site_extractions:
            return 1
        return 2
    if isinstance(stage, AIStatisticsStage):
        if stage.index in (0, 1, 2):
            return stage.index
    elif type(stage) is int and stage in (0, 1, 2):
        return stage
    raise InvalidArgument("stage must be all, 0, 1 or 2")


def _review_base_revision(workspace: Any, command: Command) -> int:
    """Interpret expected_revision for a review write.

    Review artefacts are bound to the review revision, not to the workspace
    counter, so the legacy MCP base_revision (a review revision) must keep
    working: pass it through and let ReviewService.apply/preview compare it
    with its own revision (that is also what makes a repeated apply_corrections
    match its receipt).  A caller that read get_status sends the workspace
    revision instead; that value is translated to the current review revision.
    An unknown value is passed through so the review service reports its exact
    conflict message.
    """

    if command.expected_review_revision is not None:
        return command.expected_review_revision
    expected = command.expected_revision
    review_revision = int(workspace.review.revision)
    if expected is None:
        return review_revision
    if isinstance(expected, bool) or not isinstance(expected, int):
        raise InvalidArgument("expected_revision must be an integer")
    if expected == review_revision:
        return expected
    if expected == int(getattr(workspace, "revision", 0) or 0):
        return review_revision
    return expected


def _call_review(method: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Translate workflow failures into client errors instead of internal ones."""

    try:
        return method(*args, **kwargs)
    except AIStatisticsWorkflowError as exc:
        raise InvalidArgument(str(exc)) from exc


def _status_result(workspace: Any) -> Result:
    return Result.success(workspace.review.status(), revision=workspace.revision)


def _is_running(workspace: Any) -> bool:
    return bool(getattr(workspace.recognition, "is_running", False)) or any(
        status.kind == "repair_plan" and status.status in {"queued", "running"}
        for status in workspace.jobs.snapshot())


def _queue_state(workspace: Any) -> tuple[bool, int]:
    recognition = workspace.recognition
    queued = bool(getattr(recognition, "recognition_queued", False))
    position = int(getattr(recognition, "queue_position", 0) or 0)
    return queued, position


def _active_job_id(workspace: Any) -> str | None:
    for status in workspace.jobs.snapshot():
        if status.kind == "repair_plan" and status.status in {"queued", "running"}:
            return status.operation_id
    scale_id = getattr(workspace, "_scale_preview_job_id", None)
    scale = _job_status_or_none(workspace, scale_id)
    if scale is not None and scale.status not in {"succeeded", "failed", "cancelled"}:
        return scale_id
    value = getattr(workspace.recognition, "active_job_id", None)
    if callable(value):
        value = value()
    return value if isinstance(value, str) and value else None


def _job_managers(workspace: Any) -> tuple[Any, ...]:
    """Job managers that may own a recognition/validation job.

    The composition root normally passes the recognition JobManager as
    workspace.jobs; looking at recognition.jobs as well keeps explicit job ids
    working if a workspace is assembled with a separate manager.
    """

    managers = []
    for manager in (
        getattr(workspace, "jobs", None),
        getattr(getattr(workspace, "recognition", None), "jobs", None),
    ):
        if manager is not None and all(manager is not known for known in managers):
            managers.append(manager)
    return tuple(managers)


def _job_status_or_none(workspace: Any, job_id: str | None) -> Any:
    if not job_id:
        return None
    for manager in _job_managers(workspace):
        status_or_none = getattr(manager, "status_or_none", None)
        if callable(status_or_none):
            status = status_or_none(job_id)
            if status is not None:
                return status
    return None


def _unknown_job_details(job_id: str) -> dict[str, Any]:
    return {"job_id": job_id, "field": "job_id", "next_action": "get_snapshot",
            "recovery": {"kind": "locate_job", "op": "get_snapshot"}}


def _wait_job(workspace: Any, job_id: str, timeout: float) -> Any:
    for manager in _job_managers(workspace):
        wait = getattr(manager, "wait", None)
        if not callable(wait):
            continue
        try:
            return wait(job_id, timeout)
        except KeyError:
            continue
    raise NotFound(f"Unknown job_id: {job_id}", details=_unknown_job_details(job_id))


def _current_job_status(workspace: Any) -> Any:
    for status in workspace.jobs.snapshot():
        if status.kind == "repair_plan" and status.status in {"queued", "running"}:
            return status
    scale = _job_status_or_none(workspace, getattr(workspace, "_scale_preview_job_id", None))
    if scale is not None and scale.status not in {"succeeded", "failed", "cancelled"}:
        return scale
    current = getattr(workspace.recognition, "current_job_status", None)
    if callable(current):
        status = current()
        if status is not None:
            return status
    if scale is not None:
        return scale
    for manager in _job_managers(workspace):
        active_job_ids = getattr(manager, "active_job_ids", None)
        if not callable(active_job_ids):
            continue
        job_id = next(iter(active_job_ids() or ()), None)
        if job_id:
            return _job_status_or_none(workspace, job_id)
    return None


# ---------------------------------------------------------------------------
# Handler tables
# ---------------------------------------------------------------------------

_COMMAND_HANDLERS: dict[type, Callable[[Any, Any, CommandContext], Result]] = {
    **dict.fromkeys(agent_operations.PROBES, agent_operations.submit_probe),
    RetryValidation: agent_operations.retry_validation,
    ImportReviewedToCount: agent_operations.import_reviewed_to_count,
    ImportPdf: _handle_import_pdf,
    ClearPdf: _handle_clear_pdf,
    StartRecognition: _handle_start_recognition,
    CancelRecognition: _handle_cancel_recognition,
    ConfirmCurrentStage: _handle_confirm_current_stage,
    SelectStage: _handle_select_stage,
    UpdatePageClassification: _handle_update_page_classification,
    UpdateOverallSiteOrientation: _handle_update_overall_site_orientation,
    UpdateOverallSiteReview: _handle_update_overall_site_review,
    ReplaceOverallSiteExtractions: _handle_replace_overall_site_extractions,
    ReplaceElementResult: _handle_replace_element_result,
    ReplaceElementReview: _handle_replace_element_review,
    ConfigElementRecognition: _handle_configure_element_recognition,
    UpdateProjectRecognitionSettings: _handle_update_project_recognition_settings,
    UpdateInvRecognitionSettings: _handle_update_inv_recognition_settings,
    PreviewCorrections: _handle_preview_corrections,
    PreviewInvNames: _handle_preview_inv_names,
    ApplyCorrections: _handle_apply_corrections,
    StartRepairPlan: _handle_start_repair_plan,
    ResumeRepairPlan: _handle_resume_repair_plan,
    PreviewStageCorrections: _handle_preview_stage_corrections,
    ConfirmStageReview: _handle_confirm_stage_review,
    PreviewProjectContext: _handle_preview_project_context,
    ImportToProject: _handle_import_to_project,
}


@lru_cache(maxsize=1)
def _count_command_handlers() -> dict[type, Callable[[Any, Any, CommandContext], Result]]:
    """Build the Count command table on first use.

    application.count.commands imports application.workspace.contracts, which
    initialises the workspace package.  Importing it at module load would make
    that initialisation recurse into this module; the first command execution
    happens after every package is loaded, so the lazy import is safe.
    """

    from ..count.commands import (
        AddRackingEntry,
        CreateChild,
        CreateLynxPreset,
        DeleteItem,
        MoveItems,
        PasteItem,
        RemoveRackingEntry,
        RenumberItems,
        SetLynxPreset,
        SortItems,
        UpdateItemField,
        UpdateProjectField,
    )

    return {
        AddRackingEntry: _handle_count_add_racking_entry,
        CreateChild: _handle_count_create_child,
        CreateLynxPreset: _handle_count_create_lynx_preset,
        DeleteItem: _handle_count_delete_item,
        MoveItems: _handle_count_move_items,
        PasteItem: _handle_count_paste_item,
        RemoveRackingEntry: _handle_count_remove_racking_entry,
        RenumberItems: _handle_count_renumber_items,
        SetLynxPreset: _handle_count_set_lynx_preset,
        SortItems: _handle_count_sort_items,
        UpdateItemField: _handle_count_update_item_field,
        UpdateProjectField: _handle_count_update_project_field,
    }


_QUERY_HANDLERS: dict[type, Callable[[Any, Any, CommandContext], Result]] = {
    GetArtifact: agent_operations.get_artifact,
    GetValidationDiff: agent_operations.get_validation_diff,
    GetStatus: _handle_get_status,
    GetSnapshot: _handle_get_snapshot,
    GetJobStatus: _handle_get_job_status,
    WaitForJob: _handle_wait_for_job,
    GetProjectContext: _handle_get_project_context,
    ListReviewIssues: _handle_list_review_issues,
    GetEvidence: _handle_get_review_evidence,
    GetReviewSummary: _handle_get_review_summary,
    GetRepairPlan: _handle_get_repair_plan,
}


__all__ = [
    "EXISTING_PDF_MESSAGE",
    "IMPORT_COMMIT_DESCRIPTION",
    "PANEL_ORIENTATIONS",
    "execute_command",
    "execute_query",
    "wait_for_job_status",
]


def _public_job(workspace, status, *, cli=False):
    if status is None:
        return None
    value = status.to_dict()
    if cli and status.kind == "agent4":
        value.update(agent_operations.agent4_status(workspace, job=status))
    if status.kind == "scale_preview" and status.status == "succeeded":
        value["preview"] = workspace.jobs.result(status.operation_id)
    if status.kind == "repair_plan":
        value["repair_plan"] = workspace.jobs.result(status.operation_id)
    if status.kind in agent_operations.PROBE_KINDS and status.status in {"succeeded", "failed"}:
        artifact = workspace.jobs.result(status.operation_id)
        if artifact is not None:
            value["artifact"] = artifact
    return value
