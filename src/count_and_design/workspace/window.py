"""Compose one window's application state and temporary review files."""

from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

from ..application.project_session import ProjectSession
from ..application.workspace import WorkspaceGateway, WorkspaceSession
from ..application.workspace.events import EventBus
from ..application.workspace.recognition import RecognitionSession
from ..application.workspace.review.service import ReviewService
from ..application.workspace.store import ReviewStore


class WindowSession:
    """Own transient review files and the gateway of one product window."""

    def __init__(
        self,
        project: ProjectSession,
        owner_call: Callable[[Callable[[], Any]], Any],
        runtime_dir: Path | None = None,
    ) -> None:
        if runtime_dir is not None:
            runtime_dir.mkdir(parents=True, exist_ok=True)
        self._files = TemporaryDirectory(dir=runtime_dir, prefix="count-and-design-review-")
        recognition = RecognitionSession()
        self.workspace = WorkspaceSession(
            workspace_id=uuid4().hex,
            project=project,
            recognition=recognition,
            review=ReviewService(recognition, store=ReviewStore(Path(self._files.name))),
            jobs=recognition.jobs,
            events=EventBus(),
            owner_call=owner_call,
        )
        self.gateway = WorkspaceGateway(self.workspace)

    def release(self) -> None:
        """Release temporary files once the owner has stopped its work."""
        self._files.cleanup()
