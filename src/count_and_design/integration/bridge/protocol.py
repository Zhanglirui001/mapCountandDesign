"""Wire protocol of the workspace bridge.

Two request shapes share one loopback endpoint:

* legacy (pre-migration MCP and CLI clients):
  {"tool": str, "arguments": {...}}
* workspace envelope (api_version 1):
  {"api_version": 1, "workspace_id": str, "op": str,
  "request_id": str, "args": {...}}

Legacy requests are normalised into envelopes here so the server has exactly
one dispatch path.  The pre-migration response shape is kept on purpose: a
success is {"result": <mapping>} and a failure is
{"error": message, "code": <code>, "details": {...}}, so an existing
BridgeClient keeps working without changes.

start_session is a transport operation, not a workspace business operation: it
is handled by the bridge itself (focus the window and read the gateway status)
and never reaches the operation registry.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from ...application.workspace.contracts import Result
from ...application.workspace.errors import WorkspaceErrorInfo

API_VERSION = 1
TOOLS_PATH = "/tools"

#: Transport operation, deliberately outside the workspace registry.
START_SESSION = "start_session"

#: Capability advertised for the transport operation above.
TRANSPORT_CAPABILITY = "bridge.start_session"
CLI_CAPABILITY = "bridge.cli.v1"
CLI_ATTACH = "attach_cli"

#: Envelope keys that carry command policy instead of handler arguments.
POLICY_KEYS = ("request_id", "expected_revision", "expected_project_revision")

#: The pre-migration wire vocabulary called a terminal job "completed" while
#: the workspace OperationStatus says "succeeded".  Only the serialised payload
#: is translated, never the authoritative status.
LEGACY_JOB_STATUS = {"succeeded": "completed"}


class ProtocolError(Exception):
    """A malformed request or transport failure with a stable error code."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "invalid_request",
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.details = dict(details or {})

    def to_payload(self) -> dict[str, Any]:
        return {"error": self.message, "code": self.code, "details": self.details}


@dataclass(frozen=True, kw_only=True)
class BridgeRequest:
    """One parsed request, independent of the wire shape it arrived in."""

    op: str
    envelope: dict[str, Any]
    legacy: bool = False

    @property
    def request_id(self) -> str:
        value = self.envelope.get("request_id")
        return str(value) if value else ""

    @property
    def is_start_session(self) -> bool:
        return self.op == START_SESSION


def parse_request(
    payload: Any,
    *,
    is_command: Callable[[str], bool],
    workspace_id: str = "",
) -> BridgeRequest:
    """Validate one request body and normalise it to an envelope.

    is_command tells the parser whether an operation is a write; only commands
    carry revision/idempotency policy and only they get a generated
    request_id.  Queries must stay free of those keys because the typed
    registry rejects undeclared arguments.
    """

    if not isinstance(payload, Mapping):
        raise ProtocolError("Request must be an object")
    has_legacy = "tool" in payload
    has_envelope = "op" in payload or "api_version" in payload
    if has_legacy and has_envelope:
        raise ProtocolError(
            'Use either the legacy "tool"/"arguments" request or an "op" envelope'
        )
    if has_legacy:
        return _legacy_request(payload, is_command)
    if has_envelope:
        return _envelope_request(payload, workspace_id)
    raise ProtocolError(
        'Request needs "tool" (legacy) or "api_version"/"op" (envelope)'
    )


def success_payload(result: Result, *, window_id: str = "") -> dict[str, Any]:
    """Wrap a successful Result in the legacy {"result": ...} shape.

    The job dictionary keeps the pre-migration terminal status name; the
    authoritative OperationStatus keeps its own vocabulary.
    """

    value = result.value
    if value is None:
        payload: dict[str, Any] = {}
    elif isinstance(value, Mapping):
        payload = dict(value)
    else:  # pragma: no cover - Result.value is documented as a mapping
        payload = {"value": value}
    if "job" in payload:
        # Copy instead of mutating: Result.value may be the gateway's cached
        # idempotent response and must stay authoritative for later retries.
        payload["job"] = _legacy_job(payload["job"])
    if window_id:
        # Window identity is transport state; the old bridge added it to every
        # mapping result and MCP clients still read it from start_session.
        payload.setdefault("window_id", window_id)
    return {"result": payload}


def _legacy_job(job: Any) -> Any:
    """Translate a job payload to the pre-migration status vocabulary."""

    if not isinstance(job, Mapping):
        return job
    status = job.get("status")
    mapped = LEGACY_JOB_STATUS.get(status) if isinstance(status, str) else None
    if mapped is None:
        return job
    return {**job, "status": mapped}


def error_payload(error: WorkspaceErrorInfo) -> dict[str, Any]:
    """Render a workspace error in the legacy error shape plus code/details."""

    return {
        "error": error.message,
        "code": error.code,
        "details": dict(error.details or {}),
    }


def cli_error(code: str, message: str, details=None, *, retryable: bool = False) -> dict[str, Any]:
    return {"api_version": API_VERSION, "ok": False,
            "error": {"code": code, "message": message, "details": details or {}, "retryable": retryable}}


WORKSPACE_REVISION_OPS = frozenset({"get_status", "get_snapshot", START_SESSION})
REVIEW_REVISION_OPS = frozenset({
    "import_pdf", "clear_pdf", "start_recognition", "cancel_recognition", "get_job_status",
    "update_project_recognition_settings", "update_inv_recognition_settings",
    "get_project_context", "get_review_summary", "list_review_issues", "preview_corrections",
    "apply_corrections", "confirm_stage_review", "preview_project_context",
    "start_repair_plan", "resume_repair_plan", "get_repair_plan",
})


def cli_response(result: Result, op: str, *, workspace_id: str, window_id: str, full: bool) -> dict[str, Any]:
    if not result.ok:
        error = result.error or WorkspaceErrorInfo("internal_error", "Workspace operation failed")
        details = dict(error.details)
        if op in {"preview_corrections", "preview_stage_corrections", "preview_project_context"}:
            details.update(preview_created=False, changes_applied=False)
        if error.code == "revision_conflict":
            details.setdefault("next_action", "get_status")
            details.setdefault("recovery", {"kind": "refresh_state", "op": "get_status"})
        response = cli_error(error.code, error.message, details, retryable=error.retryable)
        if result.revision is not None:
            response["workspace_revision"] = result.revision
        return response
    value = dict(result.value or {})
    if "revision" in value:
        if op in WORKSPACE_REVISION_OPS:
            value["workspace_revision"] = value["revision"]
        elif op in REVIEW_REVISION_OPS:
            value.setdefault("review_revision", value["revision"])
    if op in {"preview_corrections", "preview_stage_corrections", "preview_project_context"} and "preview_id" in value:
        value.update(preview_created=True, changes_applied=False)
    if op == "get_review_evidence":
        value["images"] = [{key: item[key] for key in ("path", "mimeType")} for item in value["images"]]
        if not full:
            metadata = value["metadata"]
            keep = ("evidence_id", "project_id", "revision", "page_number", "bbox",
                    "coordinates", "source_image_sha256", "result_path", "image_width", "image_height",
                    "image_frame", "requested_bbox")
            value["metadata"] = {key: metadata[key] for key in keep if key in metadata}
            if "page_number" not in value["metadata"] and "page" in metadata:
                value["metadata"]["page_number"] = metadata["page"]["page_number"]
        if value["images"]:
            from pathlib import Path

            value["metadata"] = {**value["metadata"],
                                 "metadata_path": str(Path(value["images"][0]["path"]).with_name("evidence.json"))}
        value["metadata"] = {**value["metadata"], "review_revision": value["metadata"]["revision"]}
    if op in {"get_job_status", "wait_for_job"} and value.get("job") and "preview" in value["job"]:
        preview = value["job"]["preview"]
        value["job"] = {**value["job"], "preview": {
            **preview, "review_revision": preview["revision"], "preview_created": True, "changes_applied": False,
        }}
    if not full and op in {"get_job_status", "wait_for_job"}:
        value = {key: value[key] for key in ("job", "recognition_queued", "queue_position", "review_revision") if key in value}
        if value.get("job") and "preview" in value["job"]:
            value["job"] = {**value["job"], "preview": _compact_review(value["job"]["preview"])}
        if value.get("job") and isinstance(value["job"].get("repair_plan"),dict):
            value["job"] = {**value["job"], "repair_plan": _compact_review(value["job"]["repair_plan"])}
    if not full and op == "list_review_issues":
        diagnostics = value["diagnostics"]
        value["diagnostics"] = {
            "execution_issue_count": len(diagnostics["execution_issues"]),
            "missing_result_page_count": len(diagnostics["missing_result_pages"]),
        }
        if value["stage_status"] == "waiting" and value["result_state"] != "complete":
            value["diagnostics"]["pending_layout_page_count"] = len(diagnostics["missing_result_pages"])
    if not full and op in {"get_review_summary", "preview_corrections", "preview_stage_corrections", "apply_corrections"}:
        value = _compact_review(value)
    if not full and op == "get_repair_plan":
        value = _compact_review(value)
    if not full and op == "get_project_context":
        value = _compact_context(value)
    response = {"api_version": API_VERSION, "ok": True, "workspace_id": workspace_id,
                "window_id": window_id, "result": value}
    if result.revision is not None:
        response["workspace_revision"] = result.revision
    return response


def _compact_review(value):
    compact = {key: item for key, item in value.items()
               if key not in {"corrections", "issues", "changes", "changed_node_details"}}
    if "repair_checks" in compact:
        checks = compact["repair_checks"]
        keep = {"blockers", "issue_counts_by_code"}
        summary = {key: item for key, item in checks.items()
                   if key in keep or not isinstance(item, (list, tuple, dict))}
        summary["detail_counts"] = {key: len(item) for key, item in checks.items() if key not in summary}
        compact["repair_checks"] = summary
    from ...application.workspace.review.feedback import compact_feedback
    return compact_feedback(compact)


def _compact_context(value):
    for key in ("rules", "goal", "issue_catalog", "supported_operations"):
        value.pop(key, None)
    for key, count_key in (("page_scales", "page_scale_count"), ("matchline_layouts", "matchline_layout_count"),
                           ("other_block_region_candidates", "other_block_region_candidate_count")):
        if key in value:
            value[count_key] = len(value.pop(key))
    if "diagnostics" in value:
        diagnostics = dict(value["diagnostics"])
        diagnostics["execution_issue_count"] = len(diagnostics.pop("execution_issues", ()))
        value["diagnostics"] = diagnostics
    if "agent2_review" in value:
        info = value["agent2_review"]
        value["agent2_review"] = {**info, "extractions": [
            {key: row[key] for key in ("page_number", "inv_count", "warnings") if key in row}
            for row in info["extractions"]]}
    return value


def discovery_payload(
    *,
    workspace_id: str,
    window_id: str,
    pid: int,
    url: str,
    capabilities: tuple[str, ...] | frozenset[str] | list[str],
) -> dict[str, Any]:
    """Content of the discovery file a client reads before its first call."""

    return {
        "api_version": API_VERSION,
        "workspace_id": workspace_id,
        "window_id": window_id,
        "pid": pid,
        "url": url,
        "capabilities": sorted(capabilities),
    }


def _envelope_request(payload: Mapping[str, Any], workspace_id: str) -> BridgeRequest:
    api_version = payload.get("api_version")
    if api_version != API_VERSION:
        raise ProtocolError(
            f"Unsupported api_version: {api_version!r}; expected {API_VERSION}",
            code="invalid_argument",
        )
    op = payload.get("op")
    if not isinstance(op, str) or not op:
        raise ProtocolError("Envelope op must be a non-empty string", code="invalid_argument")
    args = payload.get("args") or {}
    if not isinstance(args, Mapping):
        raise ProtocolError("Envelope args must be an object", code="invalid_argument")
    declared_workspace = payload.get("workspace_id")
    if declared_workspace is not None and workspace_id and str(declared_workspace) != workspace_id:
        # A stale discovery file must not address another window's workspace.
        raise ProtocolError(
            f"Envelope targets workspace {declared_workspace!r}, not {workspace_id!r}",
            code="workspace_mismatch",
            details={"workspace_id": workspace_id, "requested": str(declared_workspace)},
        )
    request_id = payload.get("request_id")
    envelope = dict(payload)
    if request_id is not None:
        envelope["request_id"] = str(request_id)
    return BridgeRequest(op=op, envelope=envelope)


def _legacy_request(
    payload: Mapping[str, Any], is_command: Callable[[str], bool]
) -> BridgeRequest:
    tool = payload.get("tool")
    if not isinstance(tool, str) or not tool:
        raise ProtocolError('Legacy "tool" must be a non-empty string', code="invalid_argument")
    raw_arguments = payload.get("arguments") or {}
    if not isinstance(raw_arguments, Mapping):
        raise ProtocolError("Legacy arguments must be an object", code="invalid_argument")

    arguments = dict(raw_arguments)
    request_id = arguments.pop("request_id", None)
    expected_revision = arguments.pop("expected_revision", None)
    expected_project_revision = arguments.pop("expected_project_revision", None)
    envelope: dict[str, Any] = {"api_version": API_VERSION, "op": tool, "args": arguments}
    if tool != START_SESSION and is_command(tool):
        # Commands own the request_id/revision policy; a legacy caller did not
        # have to send one, so every write gets a stable identity for retries.
        envelope["request_id"] = str(request_id) if request_id else uuid4().hex
        if expected_revision is not None:
            envelope["expected_revision"] = expected_revision
        if expected_project_revision is not None:
            envelope["expected_project_revision"] = expected_project_revision
    # Queries never carry command policy: the typed registry rejects
    # undeclared arguments, and request_id only identifies writes.
    return BridgeRequest(op=tool, envelope=envelope, legacy=True)


__all__ = [
    "API_VERSION",
    "BridgeRequest",
    "POLICY_KEYS",
    "ProtocolError",
    "START_SESSION",
    "TOOLS_PATH",
    "TRANSPORT_CAPABILITY",
    "discovery_payload",
    "error_payload",
    "parse_request",
    "success_payload",
]
