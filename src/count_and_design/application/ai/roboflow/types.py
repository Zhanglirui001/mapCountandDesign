"""Shared Roboflow workflow input and error types."""

from pathlib import Path


ImageInput = str | Path | bytes


class RoboflowServiceError(RuntimeError):
    """Raised when a Roboflow workflow request or response fails."""

    def __init__(self, message, *, status_code=None, error_type="service", diagnostics=None):
        super().__init__(message)
        self.status_code = status_code
        self.error_type = error_type
        self.diagnostics = diagnostics or {}
