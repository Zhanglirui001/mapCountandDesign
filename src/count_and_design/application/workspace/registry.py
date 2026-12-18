"""Declarative registry of workspace operations.

The registry is the single table that names every operation, maps it to the
typed :mod:`contracts` Command/Query and groups operations for discovery.
Transports translate their wire format into this table.

Building an operation from untrusted envelope arguments happens here as well,
so the gateway only has to add revision/idempotency policy.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import MISSING, dataclass, fields
from typing import Any, Literal

from . import contracts
from .errors import InvalidArgument

OperationKind = Literal["command", "query"]

# Argument names used by the pre-migration MCP tools that map onto the typed
# boundary.  "base_revision" was the review revision; the command now carries
# it as "expected_revision" (the handlers decide which revision it refers to).
ARGUMENT_ALIASES: dict[str, str] = {"base_revision": "expected_revision"}

READ_WORKSPACE = "workspace.read"
WRITE_INPUT = "workspace.input.write"
WRITE_RECOGNITION = "workspace.recognition.write"
READ_REVIEW = "workspace.review.read"
WRITE_REVIEW = "workspace.review.write"
WRITE_PROJECT = "workspace.project.write"


@dataclass(frozen=True, kw_only=True)
class OperationSpec:
    """One addressable operation: its type and discovery capability."""

    name: str
    kind: OperationKind
    command_type: type[contracts.Command] | None = None
    query_type: type[contracts.Query] | None = None
    capability: str = ""
    cli: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("OperationSpec.name is required")
        if self.kind == "command":
            if self.command_type is None or self.query_type is not None:
                raise ValueError(f"{self.name}: a command needs only command_type")
        elif self.kind == "query":
            if self.query_type is None or self.command_type is not None:
                raise ValueError(f"{self.name}: a query needs only query_type")
        else:  # pragma: no cover - defensive; Literal is not enforced at runtime
            raise ValueError(f"{self.name}: unknown kind {self.kind!r}")

    @property
    def operation_type(self) -> type[contracts.Command] | type[contracts.Query]:
        """The concrete Command/Query class this operation instantiates."""

        operation_type = self.command_type if self.kind == "command" else self.query_type
        assert operation_type is not None
        return operation_type

    def build(self, args: Mapping[str, Any]) -> contracts.Command | contracts.Query:
        """Instantiate the typed operation from envelope arguments.

        Unknown arguments are rejected instead of silently dropped: a typo in a
        transport adapter must fail loudly at the boundary.  Missing required
        arguments are reported by name so a client can fix its request.
        """

        if not isinstance(args, Mapping):
            raise InvalidArgument(f"{self.name}: arguments must be an object")
        operation_type = self.operation_type
        declared = {field.name: field for field in fields(operation_type)}
        values: dict[str, Any] = {}
        unexpected: list[str] = []
        for key, value in args.items():
            name = ARGUMENT_ALIASES.get(str(key), str(key))
            if name not in declared:
                unexpected.append(str(key))
                continue
            values[name] = value
        if unexpected:
            raise InvalidArgument(
                f"{self.name}: unexpected argument(s): {', '.join(sorted(unexpected))}"
            )
        missing = [
            name
            for name, field in declared.items()
            if name not in values
            and field.default is MISSING
            and field.default_factory is MISSING
        ]
        if missing:
            raise InvalidArgument(
                f"{self.name}: missing argument(s): {', '.join(sorted(missing))}"
            )
        try:
            return operation_type(**values)
        except TypeError as exc:
            raise InvalidArgument(f"{self.name}: {exc}") from exc


def build_registry() -> dict[str, OperationSpec]:
    """Return a fresh op -> spec table covering the public workspace surface."""

    # Imported lazily: application.count.commands imports
    # application.workspace.contracts, so a module-level import would re-enter
    # the workspace package during its own initialisation.
    from ..count import commands as count_commands

    specs = (
        # -- input ---------------------------------------------------------
        OperationSpec(name="import_pdf", kind="command",
                      command_type=contracts.ImportPdf, capability=WRITE_INPUT),
        OperationSpec(name="clear_pdf", kind="command",
                      command_type=contracts.ClearPdf, capability=WRITE_INPUT),
        # -- recognition lifecycle ----------------------------------------
        OperationSpec(name="start_recognition", kind="command",
                      command_type=contracts.StartRecognition,
                      capability=WRITE_RECOGNITION),
        OperationSpec(name="cancel_recognition", kind="command",
                      command_type=contracts.CancelRecognition,
                      capability=WRITE_RECOGNITION),
        # -- recognition state edits --------------------------------------
        OperationSpec(name="confirm_current_stage", kind="command",
                      command_type=contracts.ConfirmCurrentStage,
                      capability=WRITE_RECOGNITION),
        OperationSpec(name="select_stage", kind="command",
                      command_type=contracts.SelectStage,
                      capability=WRITE_RECOGNITION),
        OperationSpec(name="update_page_classification", kind="command",
                      command_type=contracts.UpdatePageClassification,
                      capability=WRITE_RECOGNITION),
        OperationSpec(name="update_overall_site_orientation", kind="command",
                      command_type=contracts.UpdateOverallSiteOrientation,
                      capability=WRITE_RECOGNITION),
        OperationSpec(name="update_overall_site_review", kind="command",
                      command_type=contracts.UpdateOverallSiteReview,
                      capability=WRITE_RECOGNITION),
        OperationSpec(name="replace_overall_site_extractions", kind="command",
                      command_type=contracts.ReplaceOverallSiteExtractions,
                      capability=WRITE_RECOGNITION),
        OperationSpec(name="replace_element_result", kind="command",
                      command_type=contracts.ReplaceElementResult,
                      capability=WRITE_RECOGNITION),
        OperationSpec(name="replace_element_review", kind="command",
                      command_type=contracts.ReplaceElementReview,
                      capability=WRITE_RECOGNITION),
        OperationSpec(name="configure_element_recognition", kind="command",
                      command_type=contracts.ConfigElementRecognition,
                      capability=WRITE_RECOGNITION),
        OperationSpec(name="update_project_recognition_settings", kind="command",
                      command_type=contracts.UpdateProjectRecognitionSettings,
                      capability=WRITE_RECOGNITION),
        OperationSpec(name="update_inv_recognition_settings", kind="command",
                      command_type=contracts.UpdateInvRecognitionSettings,
                      capability=WRITE_RECOGNITION),
        # -- review / corrections -----------------------------------------
        OperationSpec(name="start_repair_plan", kind="command",
                      command_type=contracts.StartRepairPlan, capability=WRITE_REVIEW, cli=True),
        OperationSpec(name="resume_repair_plan", kind="command",
                      command_type=contracts.ResumeRepairPlan, capability=WRITE_REVIEW, cli=True),
        OperationSpec(name="get_repair_plan", kind="query",
                      query_type=contracts.GetRepairPlan, capability=READ_REVIEW, cli=True),
        OperationSpec(name="preview_inv_names", kind="command",
                      command_type=contracts.PreviewInvNames, capability=WRITE_REVIEW, cli=True),
        OperationSpec(name="preview_corrections", kind="command",
                      command_type=contracts.PreviewCorrections,
                      capability=WRITE_REVIEW),
        OperationSpec(name="apply_corrections", kind="command",
                      command_type=contracts.ApplyCorrections,
                      capability=WRITE_REVIEW),
        OperationSpec(name="preview_stage_corrections", kind="command",
                      command_type=contracts.PreviewStageCorrections,
                      capability=WRITE_REVIEW),
        OperationSpec(name="confirm_stage_review", kind="command",
                      command_type=contracts.ConfirmStageReview,
                      capability=WRITE_REVIEW),
        OperationSpec(name="preview_project_context", kind="command",
                      command_type=contracts.PreviewProjectContext, capability=WRITE_REVIEW),
        # -- project import -----------------------------------------------
        OperationSpec(name="import_to_project", kind="command",
                      command_type=contracts.ImportToProject,
                      capability=WRITE_PROJECT),
        # -- count project edits --------------------------------------------
        OperationSpec(name="count_update_project_field", kind="command",
                      command_type=count_commands.UpdateProjectField,
                      capability=WRITE_PROJECT),
        OperationSpec(name="count_update_item_field", kind="command",
                      command_type=count_commands.UpdateItemField,
                      capability=WRITE_PROJECT),
        OperationSpec(name="count_set_lynx_preset", kind="command",
                      command_type=count_commands.SetLynxPreset,
                      capability=WRITE_PROJECT),
        OperationSpec(name="count_create_lynx_preset", kind="command",
                      command_type=count_commands.CreateLynxPreset,
                      capability=WRITE_PROJECT),
        OperationSpec(name="count_add_racking_entry", kind="command",
                      command_type=count_commands.AddRackingEntry,
                      capability=WRITE_PROJECT),
        OperationSpec(name="count_remove_racking_entry", kind="command",
                      command_type=count_commands.RemoveRackingEntry,
                      capability=WRITE_PROJECT),
        OperationSpec(name="count_create_child", kind="command",
                      command_type=count_commands.CreateChild,
                      capability=WRITE_PROJECT),
        OperationSpec(name="count_paste_item", kind="command",
                      command_type=count_commands.PasteItem,
                      capability=WRITE_PROJECT),
        OperationSpec(name="count_delete_item", kind="command",
                      command_type=count_commands.DeleteItem,
                      capability=WRITE_PROJECT),
        OperationSpec(name="count_move_items", kind="command",
                      command_type=count_commands.MoveItems,
                      capability=WRITE_PROJECT),
        OperationSpec(name="count_sort_items", kind="command",
                      command_type=count_commands.SortItems,
                      capability=WRITE_PROJECT),
        OperationSpec(name="count_renumber_items", kind="command",
                      command_type=count_commands.RenumberItems,
                      capability=WRITE_PROJECT),
        # -- queries -------------------------------------------------------
        OperationSpec(name="get_status", kind="query",
                      query_type=contracts.GetStatus, capability=READ_WORKSPACE),
        OperationSpec(name="get_snapshot", kind="query",
                      query_type=contracts.GetSnapshot, capability=READ_WORKSPACE),
        OperationSpec(name="get_job_status", kind="query",
                      query_type=contracts.GetJobStatus, capability=READ_WORKSPACE),
        OperationSpec(name="wait_for_job", kind="query",
                      query_type=contracts.WaitForJob, capability=READ_WORKSPACE),
        OperationSpec(name="get_project_context", kind="query",
                      query_type=contracts.GetProjectContext, capability=READ_REVIEW),
        OperationSpec(name="list_review_issues", kind="query",
                      query_type=contracts.ListReviewIssues, capability=READ_REVIEW),
        OperationSpec(name="get_review_evidence", kind="query",
                      query_type=contracts.GetEvidence, capability=READ_REVIEW),
        OperationSpec(name="get_review_summary", kind="query",
                      query_type=contracts.GetReviewSummary, capability=READ_REVIEW),
    )
    from dataclasses import replace

    cli_operations = {
        "import_pdf", "clear_pdf", "start_recognition", "cancel_recognition",
        "update_project_recognition_settings", "update_inv_recognition_settings",
        "get_status", "get_snapshot", "get_job_status", "wait_for_job",
        "get_project_context", "list_review_issues", "get_review_evidence", "get_review_summary",
        "preview_project_context", "preview_stage_corrections", "confirm_stage_review",
        "preview_corrections", "apply_corrections",
    }
    extra = (
        OperationSpec(name="retry_validation", kind="command", command_type=contracts.RetryValidation, capability=WRITE_RECOGNITION, cli=True),
        OperationSpec(name="probe_overall_page", kind="command", command_type=contracts.ProbeOverallPage, capability=WRITE_RECOGNITION, cli=True),
        OperationSpec(name="probe_yolo", kind="command", command_type=contracts.ProbeYolo, capability=WRITE_RECOGNITION, cli=True),
        OperationSpec(name="probe_block_table", kind="command", command_type=contracts.ProbeBlockTable, capability=WRITE_RECOGNITION, cli=True),
        OperationSpec(name="probe_node_name", kind="command", command_type=contracts.ProbeNodeName, capability=WRITE_RECOGNITION, cli=True),
        OperationSpec(name="get_artifact", kind="query", query_type=contracts.GetArtifact, capability=READ_REVIEW, cli=True),
        OperationSpec(name="get_validation_diff", kind="query", query_type=contracts.GetValidationDiff, capability=READ_REVIEW, cli=True),
        OperationSpec(name="import_reviewed_to_count", kind="command", command_type=contracts.ImportReviewedToCount, capability=WRITE_PROJECT, cli=True),
    )
    return {spec.name: replace(spec, cli=True) if spec.name in cli_operations else spec for spec in (*specs, *extra)}


__all__ = [
    "ARGUMENT_ALIASES",
    "OperationKind",
    "OperationSpec",
    "READ_REVIEW",
    "READ_WORKSPACE",
    "WRITE_INPUT",
    "WRITE_PROJECT",
    "WRITE_RECOGNITION",
    "WRITE_REVIEW",
    "build_registry",
]
