"""Test-only helpers for the Workspace core.

These helpers deliberately use the production workspace/gateway/adapter path.
They are not part of the packaged application and must not re-introduce the
removed legacy GuiBridge/ReviewSession/AIStatisticsViewModel modules.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4

from count_and_design.application.ai_statistics import (
    AIStatisticsWorkflow,
    FakePageClassificationProvider,
)
from count_and_design.application.project_session import ProjectSession
from count_and_design.application.workspace import (
    EventBus,
    RecognitionSession,
    ReviewService,
    WorkspaceGateway,
    WorkspaceSession,
)
from count_and_design.application.workspace.contracts import GetStatus
from count_and_design.i18n import tr


def make_recognition(workflow: AIStatisticsWorkflow | None = None) -> RecognitionSession:
    """Build a Qt-free recognition session around a workflow."""

    return RecognitionSession(
        workflow or AIStatisticsWorkflow(FakePageClassificationProvider())
    )


def make_review(workflow: AIStatisticsWorkflow, directory: str | Path) -> ReviewService:
    """Build the review service used by old direct-session tests."""

    return ReviewService(make_recognition(workflow), directory=Path(directory))


def make_workspace(
    workflow: AIStatisticsWorkflow,
    directory: str | Path,
) -> tuple[RecognitionSession, ReviewService, WorkspaceSession, WorkspaceGateway]:
    """Build one complete test workspace."""

    recognition = make_recognition(workflow)
    review = ReviewService(recognition, directory=Path(directory))
    workspace = WorkspaceSession(
        workspace_id=uuid4().hex,
        project=ProjectSession(tr),
        recognition=recognition,
        review=review,
        jobs=recognition.jobs,
        events=EventBus(),
    )
    return recognition, review, workspace, WorkspaceGateway(workspace)


def make_gui(
    workflow: AIStatisticsWorkflow,
    directory: str | Path,
):
    """Build the production GUI projection and tab for a test workspace.

    The caller must have a QApplication instance.
    """

    from count_and_design.gui.adapters import WorkspaceAIStatisticsViewModel
    from count_and_design.gui.views.ai_statistics.tab import AIStatisticsTab

    recognition, review, workspace, gateway = make_workspace(workflow, directory)
    view_model = WorkspaceAIStatisticsViewModel(gateway, workspace)
    tab = AIStatisticsTab(view_model=view_model)
    return view_model, tab, workspace, gateway, review


class BridgeHarness:
    """Small test adapter over WorkspaceGateway, not a production bridge."""

    def __init__(self, gateway: WorkspaceGateway, workspace: WorkspaceSession, review: ReviewService) -> None:
        self.gateway = gateway
        self.workspace = workspace
        self.session = review

    def dispatch(self, tool: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = dict(arguments or {})
        if tool == "start_session":
            value = self._status()
        else:
            result = self.gateway.execute_envelope(
                {"api_version": 1, "op": tool, "args": args}
            )
            if not result.ok:
                message = result.error.message if result.error is not None else "operation failed"
                raise ValueError(message)
            value = dict(result.value or {})
        value.setdefault("window_id", "test-window")
        return value

    def _status(self) -> dict[str, Any]:
        value = self.gateway.query(GetStatus())
        if not value.ok:
            raise RuntimeError(value.error.message if value.error else "status failed")
        return dict(value.value or {})

    @property
    def jobs(self) -> dict[str, dict[str, Any]]:
        jobs: dict[str, dict[str, Any]] = {}
        for status in self.workspace.jobs.snapshot():
            item = status.to_dict()
            item["job_id"] = status.operation_id
            if item.get("status") == "succeeded":
                item["status"] = "completed"
            jobs[status.operation_id] = item
        return jobs

    def close(self) -> None:
        """Harness has no listener/socket to close."""
