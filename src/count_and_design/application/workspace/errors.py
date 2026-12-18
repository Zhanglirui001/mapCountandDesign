"""Structured errors for the workspace layer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True)
class WorkspaceErrorInfo:
    """Serializable error payload returned by the gateway."""

    code: str
    message: str
    details: Mapping[str, Any] = field(default_factory=dict)
    retryable: bool = False


class WorkspaceError(Exception):
    """Base class for failures that the gateway can turn into a result."""

    code = "workspace_error"
    retryable = False

    def __init__(
        self,
        message: str,
        *,
        details: Mapping[str, Any] | None = None,
        code: str | None = None,
        retryable: bool | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.details = dict(details or {})
        if code is not None:
            self.code = code
        if retryable is not None:
            self.retryable = retryable

    def to_info(self) -> WorkspaceErrorInfo:
        return WorkspaceErrorInfo(
            code=self.code,
            message=self.message,
            details=self.details,
            retryable=self.retryable,
        )


class InvalidArgument(WorkspaceError):
    code = "invalid_argument"


class ArgumentValidationError(InvalidArgument, ValueError):
    """Argument rejection with structured details and ValueError compatibility."""


class CorrectionValidationError(ArgumentValidationError):
    code = "correction_validation_failed"

    def __init__(self, message: str, *, page_number: int, entity_id: str, field: str,
                 reason_code: str | None = None):
        details = {"page_number": page_number, "entity_id": entity_id, "field": field}
        if reason_code is not None:
            details["reason"] = reason_code
        super().__init__(message, details=details)


class RevisionConflict(WorkspaceError):
    code = "revision_conflict"
    retryable = True


class WorkspaceBusy(WorkspaceError):
    code = "busy"
    retryable = True


class NotFound(WorkspaceError):
    code = "not_found"


class OperationCancelled(WorkspaceError):
    code = "cancelled"
    retryable = True


class InternalError(WorkspaceError):
    code = "internal_error"
    retryable = True
