"""Machine-readable schemas for the public CLI operations."""

from dataclasses import MISSING, fields
from functools import lru_cache
import json
from typing import Annotated, Literal, get_type_hints

from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model

from ..application.ai_statistics import EOR_OPTIONS, PROJECT_TYPE_OPTIONS
from ..application.ai_statistics.info_recognition.overall_site import OverallSiteExtraction
from ..application.workspace import contracts
from ..application.workspace.registry import build_registry
from ..application.workspace.review.correction_schema import CorrectionOperation, Orientation


class ClassificationChange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    page_number: int = Field(ge=1)
    page_type: Literal["Array Layout", "Overall Layout", "Typical DC Wiring", "Other"]


class GapResolution(BaseModel):
    model_config = ConfigDict(extra="forbid")
    page_number: int = Field(ge=1)
    reason: str = Field(min_length=1)


REVIEW_WRITES = frozenset({
    "preview_corrections", "preview_stage_corrections", "preview_project_context",
    "apply_corrections", "confirm_stage_review", "import_reviewed_to_count",
    "start_repair_plan",
})

VERSION_FIELDS = {
    "expected_workspace_revision": "Exact workspace revision from the response envelope or get_status.result.workspace_revision.",
    "expected_project_revision": "Exact Count project revision from get_status.result.project_revision. Required to replace an existing Count tree.",
    "expected_review_revision": "Exact review revision from get_status.result.review_revision. Evidence and previews must belong to this revision.",
    "expected_revision": "Legacy compatibility guard. Matches either the workspace or the review revision.",
}

PAGE_NUMBER = Annotated[int, Field(ge=1)]
PAGE_OFFSET = Annotated[int, Field(ge=0)]
PAGE_LIMIT = Annotated[int, Field(ge=1, le=contracts.REVIEW_PAGE_LIMIT_MAX)]
EVIDENCE_SIZE = Annotated[int, Field(ge=contracts.EVIDENCE_SIZE_MIN, le=contracts.EVIDENCE_SIZE_MAX)]
PAGED_FIELDS = {"page_number": PAGE_NUMBER | None, "offset": PAGE_OFFSET, "limit": PAGE_LIMIT}
PANEL_DIRECTION = (
    "P-N, P-S, P-E and P-W point the positive end north, south, east and west. "
    "P-B points the positive end and N-B points the negative end toward the Box."
)

OVERRIDES = {
    contracts.StartRecognition: {"stage": Literal["all", 0, 1, 2], "panel_orientation": Orientation | None},
    contracts.GetProjectContext: {"stage": Literal[0, 1, 2] | None, "page_number": PAGE_NUMBER | None},
    contracts.GetEvidence: {"page_number": PAGE_NUMBER, "bbox": contracts.Region | None, "max_size": EVIDENCE_SIZE | None},
    contracts.ListReviewIssues: {
        **PAGED_FIELDS,
        "level": Literal["root_cause", "derived_impact", "review_finding"] | None,
        "stage": Literal[
            "detection", "table", "node_name", "geometry", "lynx_input",
            "lynx_relation", "cab_geometry", "scale", "project", "manual",
        ] | None,
        "view": Literal["groups", "flat"],
    },
    contracts.GetValidationDiff: PAGED_FIELDS,
    contracts.PreviewCorrections: {"operations": Annotated[list[CorrectionOperation],
                                                           Field(min_length=1, max_length=contracts.CORRECTION_BATCH_MAX)]},
    contracts.StartRepairPlan: {"operations": Annotated[list[CorrectionOperation], Field(min_length=1)],
                               "batch_size": Annotated[int, Field(ge=1, le=contracts.CORRECTION_BATCH_MAX)]},
    contracts.PreviewStageCorrections: {"stage": Literal[0, 1], "changes": list[ClassificationChange | OverallSiteExtraction]},
    contracts.ConfirmStageReview: {
        "stage": Literal[0, 1, 2],
        "panel_orientation": Annotated[Orientation | None, Field(description=
            "Required when confirming stage 1 if the current direction is unknown. " + PANEL_DIRECTION)],
        "gap_resolutions": list[GapResolution] | None,
        "threshold_review_decision": Literal["reviewed", "declined"] | None,
    },
    contracts.UpdateProjectRecognitionSettings: {"orientation": Orientation},
    contracts.UpdateInvRecognitionSettings: {"orientation": Orientation | None},
    contracts.ImportPdf: {"project_type": Literal[(*PROJECT_TYPE_OPTIONS, "")], "eor": Literal[(*EOR_OPTIONS, "")]},
    contracts.PreviewProjectContext: {"project_type": Literal[PROJECT_TYPE_OPTIONS], "eor": Literal[EOR_OPTIONS]},
}


@lru_cache(maxsize=1)
def registry():
    return {name: spec for name, spec in build_registry().items() if spec.cli}


@lru_cache(maxsize=None)
def operation_model(name):
    operation = registry()[name].operation_type
    hints = get_type_hints(operation) | OVERRIDES.get(operation, {})
    parameters = {}
    for field in fields(operation):
        annotation = hints[field.name]
        default = field.default if field.default is not MISSING else ...
        if field.name == "expected_review_revision" and name in REVIEW_WRITES:
            annotation, default = int, ...
        if field.name in VERSION_FIELDS:
            description = VERSION_FIELDS[field.name]
            if field.name == "expected_revision":
                default = Field(default, description=description, deprecated=True)
            else:
                default = Field(default, description=description)
        if field.name == "notes" and name == "confirm_stage_review":
            default = Field(min_length=1)
        parameters[field.name] = annotation, default
    return create_model(name, __config__=ConfigDict(strict=True, extra="forbid", allow_inf_nan=False), **parameters)


def validate_arguments(name, args):
    return operation_model(name).model_validate_json(
        json.dumps(args, ensure_ascii=False, allow_nan=False),
    ).model_dump(mode="json", exclude_unset=True)


def argument_errors(exc: ValidationError, arguments):
    issues = []
    for error in exc.errors(include_input=False, include_url=False):
        path = list(error["loc"])
        issue = {"path": path, "field": next((key for key in reversed(path) if isinstance(key, str)), None),
                 "code": error["type"], "message": error["msg"]}
        if len(path) >= 2 and path[0] == "operations" and type(path[1]) is int:
            operation = arguments["operations"][path[1]]
            issue["operation_index"] = path[1]
            if isinstance(operation, dict):
                issue.update({key: operation[key] for key in ("page_number", "entity_id") if key in operation})
        issues.append(issue)
    return issues


ALWAYS_STARTS_JOB = frozenset({
    "start_recognition", "retry_validation", "probe_overall_page", "probe_yolo", "probe_block_table", "probe_node_name",
    "start_repair_plan",
})
CONDITIONALLY_STARTS_JOB = {
    "resume_repair_plan": "When the persisted plan is unfinished and its source/target guards match.",
    "preview_corrections": "When any operation is recognize_scale_region.",
    "confirm_stage_review": "When confirming Agent3 while its stage is not already confirmed.",
}
PRECONDITIONS = {
    "start_repair_plan": [{"kind": "inspected_evidence_for_unchanged_targets", "op": "get_review_evidence"}],
    "resume_repair_plan": [{"kind": "persisted_plan_source_parameters_and_target_guards", "op": "get_repair_plan"}],
    "start_recognition": [{"kind": "prior_stages_confirmed_and_reviewed", "op": "get_status"}],
    "confirm_stage_review": [{"kind": "orientation_required_if_unknown", "when": {"stage": 1}, "op": "get_status"}],
    "preview_corrections": [{"kind": "current_evidence_for_all_affected_pages", "op": "get_review_evidence",
                             "includes": "Related pages in existing or proposed cross-page continuations."}],
    "preview_stage_corrections": [{"kind": "current_evidence_for_all_affected_pages", "op": "get_review_evidence",
                                   "includes": "Every source page of the edited Overall group."}],
    "import_reviewed_to_count": [{"kind": "count_import_ready", "op": "get_status"},
                                 {"kind": "replacement_parameters_if_count_exists",
                                  "fields": ["replace_existing", "expected_project_revision"], "op": "get_status"}],
}


def job_start_mode(name):
    if name in ALWAYS_STARTS_JOB:
        return "always"
    if name in CONDITIONALLY_STARTS_JOB:
        return "conditional"
    return "never"


def operation_metadata(name):
    metadata = {"starts_job": job_start_mode(name)}
    if name in CONDITIONALLY_STARTS_JOB:
        metadata["starts_job_when"] = CONDITIONALLY_STARTS_JOB[name]
    if name in PRECONDITIONS:
        metadata["preconditions"] = PRECONDITIONS[name]
    if name in REVIEW_WRITES:
        metadata["argument_aliases"] = {"base_revision": "expected_review_revision"}
    if name == "list_review_issues":
        metadata.update(scope="agent3_elements", stage=2)
    return metadata


def operation_schema(name):
    schema = operation_model(name).model_json_schema()
    if name in {"probe_yolo", "probe_block_table"}:
        schema["oneOf"] = [
            {"required": [field], "properties": {field: {"type": kind}, other: {"type": "null"}}}
            for field, kind, other in (("page_number", "integer", "image_path"), ("image_path", "string", "page_number"))
        ]
    if name == "probe_node_name":
        schema["oneOf"] = [
            {"required": [field], "properties": {field: {"type": kind}, other: {"type": "null"}}}
            for field, kind, other in (("entity_id", "string", "bbox"), ("bbox", "array", "entity_id"))
        ]
    if name == "get_artifact":
        schema["allOf"] = [
            {"if": {"properties": {"kind": {"const": kind}}},
             "then": {"required": [field], "properties": {field: {"type": "integer"}}}}
            for kind, field in (("page_png", "page_number"), ("stage_json", "stage"))
        ]
    return schema


EXIT_CODES = {
    "success": 0, "arguments": 2, "business": 3, "connection": 4, "internal": 5, "interrupted": 130,
}


def response_schema():
    error = {"type": "object", "required": ["code", "message", "details", "retryable"], "properties": {
        "code": {"type": "string"}, "message": {"type": "string"},
        "details": {"type": "object"}, "retryable": {"type": "boolean"},
    }}
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "required": ["api_version", "ok"],
        "properties": {
            "api_version": {"const": 1}, "ok": {"type": "boolean"},
            "result": {"type": "object"}, "error": error, "request_id": {"type": "string"},
            "workspace_id": {"type": "string"}, "window_id": {"type": "string"},
            "workspace_revision": {"type": "integer"},
        },
        "oneOf": [
            {"properties": {"ok": {"const": True}}, "required": ["result"], "not": {"required": ["error"]}},
            {"properties": {"ok": {"const": False}}, "required": ["error"], "not": {"required": ["result"]}},
        ],
    }
