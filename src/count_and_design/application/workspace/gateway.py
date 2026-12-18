"""Workspace gateway: validation, revisions, idempotency and serialization.

Adapters (GUI, MCP, future CLI) call this object instead of touching
WorkspaceSession, RecognitionSession, ProjectSession or ReviewService
directly.  It owns the write-serial domain (one RLock per workspace), the
workspace revision gate, the request_id idempotency table and the translation
of handler exceptions into :class:`~count_and_design.application.workspace.contracts.Result`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields as dataclass_fields
from dataclasses import replace
import logging
from threading import RLock
from typing import Any

from . import handlers
from .contracts import CancelRecognition, Command, CommandContext, ImportReviewedToCount, ImportToProject, Query, Result, WaitForJob
from .errors import (
    InternalError,
    InvalidArgument,
    NotFound,
    RevisionConflict,
    WorkspaceBusy,
    WorkspaceError,
    WorkspaceErrorInfo,
)
from .events import Subscription
from .registry import OperationSpec, build_registry

logger = logging.getLogger(__name__)

# RuntimeError messages containing these words describe admission/queue state
# rather than a bug, so they surface as retryable "busy" failures.
_BUSY_WORDS = ("running", "busy", "wait", "in progress")

_ENVELOPE_POLICY_KEYS = ("request_id", "expected_revision", "expected_project_revision",
                         "expected_review_revision", "expected_workspace_revision")


class WorkspaceGateway:
    """Single entry point for workspace commands, queries and job waits."""

    def __init__(self, workspace: Any) -> None:
        self.workspace = workspace
        self.registry: dict[str, OperationSpec] = build_registry()
        self._specs_by_type = {
            spec.operation_type: spec for spec in self.registry.values()
        }
        self._lock = getattr(workspace, "write_lock", RLock())
        # request_id -> (fingerprint, first successful Result).  Only commits
        # are recorded: a failed attempt changed no state, so the same id stays
        # usable for a corrected retry.  The review service keeps its own
        # on-disk receipts for apply_corrections.
        self._idempotency: dict[str, tuple[tuple[Any, ...], Result]] = {}

    # -- commands --------------------------------------------------------

    def execute(self, command: Command, ctx: CommandContext | None = None) -> Result:
        """Run one command inside the workspace write-serial domain."""

        ctx = ctx or CommandContext()
        # Cancellation is job-control, not a drawing write. Accept the thread-safe
        # event even while a repair batch holds the write lock; the runner commits
        # that batch atomically and stops before its next batch.
        if isinstance(command, CancelRecognition) and command.job_id is not None:
            status = self.workspace.jobs.status_or_none(command.job_id)
            if status is not None and status.kind == "repair_plan":
                self.workspace.jobs.cancel(command.job_id)
                return Result.success({"job": self.workspace.jobs.status(command.job_id).to_dict()},
                                      revision=self._revision, operation_id=command.job_id)
        if not self._lock.acquire(blocking=False):
            return self._failure(WorkspaceBusy("Another project operation is running").to_info())
        try:
            spec = self._specs_by_type.get(type(command))
            if spec is None:
                return self._failure(NotFound(f"Unsupported command: {type(command).__name__}").to_info())
            request_id = getattr(command, "request_id", "") or ""
            fingerprint = _fingerprint(command) if request_id else ()
            if request_id:
                cached = self._idempotency.get(request_id)
                if cached is not None:
                    known_fingerprint, first = cached
                    if known_fingerprint == fingerprint:
                        return first
                    return self._failure(
                        InvalidArgument(
                            f"request_id {request_id!r} was already used for a different request"
                        )
                    )
            try:
                self._require_open()
                self._check_revisions(command)
                revision = self._revision
                def run() -> Result:
                    return handlers.execute_command(self.workspace, command, ctx)
                if spec.name.startswith("count_") or isinstance(command, (ImportToProject, ImportReviewedToCount)):
                    result = getattr(self.workspace, "call_on_owner", lambda action: action())(run)
                else:
                    result = run()
                if result.ok and ctx.principal.kind != "user" and self._revision != revision:
                    notify = getattr(self.workspace, "notify_external_change", None)
                    if notify is not None:
                        notify(ctx.principal.id, spec.name)
            except Exception as exc:  # noqa: BLE001 - mapped onto a Result
                result = self._failure(_map_exception(exc))
            if result.revision is None:
                result = replace(result, revision=self._revision)
            if request_id and result.ok:
                self._idempotency[request_id] = (fingerprint, result)
            return result
        finally:
            self._lock.release()

    # -- queries ---------------------------------------------------------

    def query(self, query: Query, ctx: CommandContext | None = None) -> Result:
        """Run one read-only query; queries never check revisions."""

        ctx = ctx or CommandContext()
        if isinstance(query, WaitForJob):
            # Waiting can block for timeout_s; holding the write lock would
            # stall every other command in this workspace.
            return self._run_query(query, ctx)
        with self._lock:
            return self._run_query(query, ctx)

    def _run_query(self, query: Query, ctx: CommandContext) -> Result:
        spec = self._specs_by_type.get(type(query))
        if spec is None:
            return self._failure(NotFound(f"Unsupported query: {type(query).__name__}").to_info())
        try:
            self._require_open()
            result = handlers.execute_query(self.workspace, query, ctx)
        except Exception as exc:  # noqa: BLE001 - mapped onto a Result
            result = self._failure(_map_exception(exc))
        if result.revision is None:
            result = replace(result, revision=self._revision)
        return result

    # -- jobs ------------------------------------------------------------

    def wait(self, job_id: str, timeout_s: float) -> Result:
        """Block until the job is terminal; timeout/unknown ids are Results."""

        try:
            return handlers.wait_for_job_status(self.workspace, job_id, timeout_s)
        except WorkspaceError as exc:
            return self._failure(exc.to_info())
        except Exception as exc:  # noqa: BLE001 - mapped onto a Result
            return self._failure(_map_exception(exc))

    # -- events ----------------------------------------------------------

    def subscribe(self, listener: Any) -> Subscription:
        """Forward to the workspace event bus (no Qt, no threads here)."""

        return self.workspace.events.subscribe(listener)

    # -- envelopes -------------------------------------------------------

    def execute_envelope(
        self, envelope: Mapping[str, Any], ctx: CommandContext | None = None
    ) -> Result:
        """Validate an api_version 1 envelope and dispatch it by op name."""

        ctx = ctx or CommandContext()
        try:
            spec, operation = self._parse_envelope(envelope)
        except WorkspaceError as exc:
            return self._failure(exc.to_info())
        except Exception as exc:  # noqa: BLE001 - malformed envelope
            return self._failure(_map_exception(exc))
        if spec.kind == "query":
            return self.query(operation, ctx)
        return self.execute(operation, ctx)

    def _parse_envelope(
        self, envelope: Mapping[str, Any]
    ) -> tuple[OperationSpec, Command | Query]:
        """Turn one wire envelope into its typed operation."""

        if not isinstance(envelope, Mapping):
            raise InvalidArgument("Envelope must be an object")
        api_version = envelope.get("api_version")
        if api_version != 1:
            raise InvalidArgument(
                f"Unsupported api_version: {api_version!r}; expected 1"
            )
        op = envelope.get("op")
        if not isinstance(op, str) or not op:
            raise InvalidArgument("Envelope op must be a non-empty string")
        spec = self.registry.get(op)
        if spec is None:
            raise NotFound(f"Unknown operation: {op}")
        args = envelope.get("args") or {}
        if not isinstance(args, Mapping):
            raise InvalidArgument("Envelope args must be an object")
        merged = dict(args)
        # Policy keys belong to commands only; queries must not receive
        # undeclared request_id/expected_revision arguments that the registry
        # would reject.
        if spec.kind == "command":
            for key in _ENVELOPE_POLICY_KEYS:
                if key in envelope:
                    merged.setdefault(key, envelope[key])
        return spec, spec.build(merged)

    # -- internals -------------------------------------------------------

    @property
    def _revision(self) -> int:
        return int(getattr(self.workspace, "revision", 0) or 0)

    @property
    def _review_revision(self) -> int:
        return int(getattr(getattr(self.workspace, "review", None), "revision", 0) or 0)

    def _failure(self, error: WorkspaceErrorInfo) -> Result:
        return Result.failure(error, revision=self._revision)

    def _require_open(self) -> None:
        if getattr(self.workspace, "closed", False):
            raise WorkspaceBusy("The workspace is closed")

    def _check_revisions(self, command: Command) -> None:
        expected_review = command.expected_review_revision
        if expected_review is not None:
            if type(expected_review) is not int:
                raise InvalidArgument("expected_review_revision must be an integer")
            self.workspace.review.sync()
            if expected_review != self._review_revision:
                raise RevisionConflict(
                    "Review revision changed; read the current status and retry",
                    details={"field": "expected_review_revision", "expected_review_revision": expected_review,
                             "review_revision": self._review_revision},
                )
        expected_workspace = command.expected_workspace_revision
        if expected_workspace is not None:
            if type(expected_workspace) is not int:
                raise InvalidArgument("expected_workspace_revision must be an integer")
            current_workspace = self._revision
            if expected_workspace != current_workspace:
                raise RevisionConflict(
                    "Workspace revision changed; read the current status and retry",
                    details={"field": "expected_workspace_revision", "expected_workspace_revision": expected_workspace,
                             "workspace_revision": current_workspace},
                )
        expected = getattr(command, "expected_revision", None)
        if expected is not None:
            if isinstance(expected, bool) or not isinstance(expected, int):
                raise InvalidArgument("expected_revision must be an integer")
            workspace_revision = self._revision
            review_revision = self._review_revision
            # The workspace revision is the gateway counter.  The review
            # revision is also accepted so the pre-migration MCP tools keep
            # working: their base_revision argument was a review revision and
            # ReviewService compares against that counter.
            if expected not in (workspace_revision, review_revision):
                raise RevisionConflict(
                    "Workspace revision changed; read the current status and retry",
                    details={
                        "field": "expected_revision",
                        "expected_revision": expected,
                        "revision": workspace_revision,
                        "workspace_revision": workspace_revision,
                        "review_revision": review_revision,
                    },
                )
        expected_project = getattr(command, "expected_project_revision", None)
        if expected_project is not None:
            if isinstance(expected_project, bool) or not isinstance(expected_project, int):
                raise InvalidArgument("expected_project_revision must be an integer")
            current_project = int(getattr(self.workspace, "project_revision", 0) or 0)
            if expected_project != current_project:
                raise RevisionConflict(
                    "Project revision changed; read the current status and retry",
                    details={
                        "field": "expected_project_revision",
                        "expected_project_revision": expected_project,
                        "project_revision": current_project,
                    },
                )


# ---------------------------------------------------------------------------
# Exception mapping and fingerprints
# ---------------------------------------------------------------------------


def _map_exception(exc: BaseException) -> WorkspaceErrorInfo:
    """Translate a handler failure into a structured workspace error."""

    if isinstance(exc, WorkspaceError):
        return exc.to_info()
    if isinstance(exc, ValueError):
        return InvalidArgument(str(exc)).to_info()
    if isinstance(exc, RuntimeError):
        text = str(exc)
        if any(word in text.lower() for word in _BUSY_WORDS):
            return WorkspaceBusy(text).to_info()
    # Anything else is a defect: keep the traceback in the log, not the result.
    logger.exception("workspace.gateway handler failed")
    return InternalError(_message(exc)).to_info()


def _message(exc: BaseException) -> str:
    return str(exc) or type(exc).__name__


def _fingerprint(command: Command) -> tuple[Any, ...]:
    """Stable identity of a command payload for request_id idempotency."""

    return (type(command).__name__,) + tuple(
        (field.name, _freeze(getattr(command, field.name)))
        for field in dataclass_fields(command)
    )


def _freeze(value: Any) -> Any:
    """Best-effort immutable projection of JSON-like handler arguments."""

    if isinstance(value, Mapping):
        return tuple(
            sorted(
                ((str(key), _freeze(item)) for key, item in value.items()),
                key=lambda pair: pair[0],
            )
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return tuple(sorted(repr(_freeze(item)) for item in value))
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


__all__ = ["WorkspaceGateway"]
