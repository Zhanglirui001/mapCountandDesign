"""Qt projection of the workspace AI-statistics state.

This adapter owns no business state at all.  Every field it publishes is
derived from `RecognitionSession` / `WorkspaceSession`, and every mutation goes
through `WorkspaceGateway.execute` (except the synchronous `run_ai_model`
compatibility entry point, which has no command counterpart).

Threading contract from `docs/SESSION_ARCHITECTURE.md`: recognition callbacks run
on worker threads while holding the recognition lock, so they must not touch Qt.
The workspace event listener therefore only raises a `threading.Event`; a 50 ms
QTimer coalesces all notifications and performs one refresh on the GUI thread.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import logging
from pathlib import Path
from threading import Event
from typing import Any

from PySide6.QtCore import QObject, QTimer, Signal

from ..window_tasks import WindowTasks
from ...application.ai_statistics import (
    AIStatisticsActiveTask,
    AIStatisticsProgressStep,
    AIStatisticsStage,
    AIStatisticsStageStatus,
    DrawingPageType,
    ElementRecognitionResult,
    InvRecognitionSettings,
    OverallSiteExtraction,
    PageClassificationResult,
    PanelOrientation,
    ReviewedTree,
    TrackerDefinition,
)
from ...application.workspace import (
    CancelRecognition,
    ClearPdf,
    CommandContext,
    ConfigElementRecognition,
    ConfirmStageReview,
    GetProjectContext,
    ImportPdf,
    Principal,
    ReplaceElementResult,
    ReplaceElementReview,
    ReplaceOverallSiteExtractions,
    SelectStage,
    StartRecognition,
    UpdateInvRecognitionSettings,
    UpdateOverallSiteOrientation,
    UpdateOverallSiteReview,
    UpdatePageClassification,
    UpdateProjectRecognitionSettings,
)
from ...application.workspace.errors import InvalidArgument, WorkspaceBusy

logger = logging.getLogger(__name__)

# The legacy view model refreshed its queue timer every 250 ms.  Updates now
# arrive as coalesced workspace events, so a shorter interval keeps the tab
# feeling live without decoding previews more often than the old 250 ms poll.
_REFRESH_INTERVAL_MS = 50

# Audit note recorded when the GUI's interactive Confirm button is mapped onto
# the evidence-backed stage review the gateway requires before a later stage.
_GUI_STAGE_REVIEW_NOTE = "Confirmed interactively in the AI Statistics tab."

_AGENT_KIND_STAGE: dict[str, AIStatisticsStage] = {
    "agent1": AIStatisticsStage.PAGE_CLASSIFICATION,
    "agent2": AIStatisticsStage.INFO_RECOGNITION,
    "agent3": AIStatisticsStage.ELEMENT_RECOGNITION,
}

_TERMINAL_JOB_STATES = frozenset({"succeeded", "failed", "cancelled"})


@dataclass(frozen=True)
class StageStatusState:
    """Translation key plus fallback text shown in the workflow bar.

    Structurally identical to the legacy view state so the existing tab and
    tests can keep reading `state.stage_statuses[i].fallback`.
    """

    translation_key: str
    fallback: str


@dataclass(frozen=True)
class AIStatisticsViewState:
    """Read-only projection consumed by `AIStatisticsTab`.

    Field-for-field copy of the legacy `gui.viewmodels.ai_statistics` state.
    Keeping the state type local makes the adapter importable on its own and
    prevents the new GUI path from depending on the legacy view-model module.
    """

    recognition_queued: bool = False
    queue_position: int = 0
    pdf_path: Path | None = None
    page_count: int = 0
    current_stage: int = 0
    active_stage: int | None = None
    furthest_stage: int | None = None
    run_enabled: bool = False
    classification_running: bool = False
    element_running: bool = False
    information_recognition_running: bool = False
    progress_completed: int = 0
    progress_total: int = 0
    element_progress_steps: tuple[AIStatisticsProgressStep, ...] = ()
    element_progress_current_step: str = ""
    element_progress_page_number: int | None = None
    element_progress_detail: str = ""
    element_progress_active_tasks: tuple[AIStatisticsActiveTask, ...] = ()
    information_progress_completed: int = 0
    information_progress_total: int = 0
    error_message: str = ""
    page_classification: PageClassificationResult | None = None
    overall_preview_image_ids: tuple[tuple[int, int], ...] = ()
    element_recognition_result: ElementRecognitionResult | None = None
    overall_site_extractions: tuple[OverallSiteExtraction, ...] = ()
    overall_site_orientation: str | None = None
    confirm_enabled: tuple[bool, bool, bool] = (False, False, False)
    info_recognition_retry: bool = False
    stage_statuses: tuple[
        StageStatusState,
        StageStatusState,
        StageStatusState,
        StageStatusState,
    ] = (
        StageStatusState("ai_statistics.status.waiting", "waiting"),
        StageStatusState("ai_statistics.status.waiting", "waiting"),
        StageStatusState("ai_statistics.status.waiting", "waiting"),
        StageStatusState("ai_statistics.status.waiting", "waiting"),
    )
    project_type: str = ""
    eor: str = ""


_STATUS_LABELS: dict[AIStatisticsStageStatus, StageStatusState] = {
    AIStatisticsStageStatus.WAITING: StageStatusState(
        "ai_statistics.status.waiting", "waiting"
    ),
    AIStatisticsStageStatus.RUNNING: StageStatusState(
        "ai_statistics.status.running", "running"
    ),
    AIStatisticsStageStatus.RESULT_READY: StageStatusState(
        "ai_statistics.status.result_ready", "result ready"
    ),
    AIStatisticsStageStatus.NEEDS_CONFIRM: StageStatusState(
        "ai_statistics.status.needs_confirm", "needs confirm"
    ),
    AIStatisticsStageStatus.CONFIRMED: StageStatusState(
        "ai_statistics.status.confirmed", "confirmed"
    ),
    AIStatisticsStageStatus.FAILED: StageStatusState(
        "ai_statistics.status.failed", "failed"
    ),
}

# Fields whose changes the legacy view model published through
# `element_progress_changed` (cheap refresh) instead of `state_changed`
# (full tab re-render).  Agent3 emits many progress events per page and the
# full render decodes large preview pixmaps.
_ELEMENT_PROGRESS_FIELDS = (
    "element_progress_steps",
    "element_progress_current_step",
    "element_progress_page_number",
    "element_progress_detail",
    "element_progress_active_tasks",
)

_PROGRESS_FIELDS = (
    "progress_completed",
    "progress_total",
    "information_progress_completed",
    "information_progress_total",
)


class _CommandFailure(RuntimeError):
    """A gateway Result failure translated back into an exception."""

    def __init__(self, message: str, code: str = "") -> None:
        super().__init__(message)
        self.code = code


class WorkspaceAIStatisticsViewModel(QObject):
    """Expose the workspace recognition state to the AI Statistics tab.

    Public signals and methods match `AIStatisticsViewModel` so the tab and its
    tests can switch implementations without changes.  `pdf_changed` is the one
    addition: it lets the tab reload its `QPdfDocument` when the PDF was
    imported through the gateway by another adapter (MCP, bridge) instead of
    through the tab's upload dialog.
    """

    state_changed = Signal(object)
    agent3_edited = Signal()
    agent3_confirmed = Signal()
    progress_changed = Signal(int, int)
    element_progress_changed = Signal()
    classification_finished = Signal(object)
    element_finished = Signal(object)
    information_recognition_finished = Signal(object)
    information_recognition_failed = Signal(str)
    operation_failed = Signal(str)
    repair_plan_paused = Signal(object)
    operation_cancelled = Signal()
    pdf_changed = Signal(str)
    pdf_imported = Signal()

    def __init__(
        self,
        gateway: Any,
        workspace: Any,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        recognition = getattr(workspace, "recognition", None)
        if recognition is None:
            raise TypeError("workspace must expose a recognition session")
        self._gateway = gateway
        self._workspace = workspace
        self._recognition = recognition
        self._context = CommandContext(
            principal=Principal(kind="user", id="gui"),
        )
        self._pending = Event()
        self._subscription: Any = None
        self._previous_on_change: Any = None
        self._on_change_installed = False
        self._closed = False
        self._pending_orientation: tuple[int, str | None] | None = None
        self.file_tasks = WindowTasks(self)
        self._import_cancel = Event()
        self._job_states = self._snapshot_job_states()
        self._state = self._build_state()
        self._element_progress_key = _element_progress_key(self._state)
        self._progress_key = _progress_key(self._state)

        self._timer = QTimer(self)
        self._timer.setInterval(_REFRESH_INTERVAL_MS)
        self._timer.timeout.connect(self._drain)
        self._subscribe()
        self._timer.start()

    # -- public compatibility surface ------------------------------------

    @property
    def state(self) -> AIStatisticsViewState:
        return self._state

    @property
    def workflow(self) -> Any:
        """Recognition workflow (read-only; the tab still inspects metadata)."""

        return self._recognition.workflow

    @property
    def is_ai_running(self) -> bool:
        read = lambda: bool(self._recognition.is_running)
        view = getattr(self._recognition, "try_view", None)
        return read() if view is None else view(read) is not False

    @property
    def is_agent1_running(self) -> bool:
        return self._state.classification_running

    @property
    def is_agent2_running(self) -> bool:
        return self._state.information_recognition_running

    @property
    def is_agent3_running(self) -> bool:
        return self._state.element_running

    @property
    def recognition_cancelled(self) -> bool:
        return bool(getattr(self._recognition, "recognition_cancelled", False))

    @recognition_cancelled.setter
    def recognition_cancelled(self, value: bool) -> None:
        # Kept writable for parity with the legacy view model.  The recognition
        # session resets this flag itself before every submission.
        self._recognition.recognition_cancelled = bool(value)

    # -- input lifecycle -------------------------------------------------

    def load_pdf(
        self,
        path: str | Path,
        page_count: int,
        *,
        project_type: str = "",
        eor: str = "",
    ) -> None:
        """Import a PDF through `ImportPdf`.

        `page_count` is accepted for signature compatibility; the command
        handler re-reads the authoritative page count from the file.  The tab
        uploads a replacement PDF into the same window, so this uses
        `replace_existing=True` exactly like the legacy view model's direct
        workflow call.
        """

        del page_count  # the handler owns PDF validation and page counting
        command = ImportPdf(
            path=str(_absolute_pdf_path(path)),
            replace_existing=True,
            project_type=project_type,
            eor=eor,
        )
        self._import_cancel.clear()
        context = replace(self._context, cancelled=self._import_cancel.is_set)
        try:
            result = self.file_tasks.run(lambda: self._execute(command, context))
            if isinstance(result, dict) and result.get("status") == "requires_user_input":
                raise RuntimeError("Choose Project Type and EOR before importing the drawing")
        except _CommandFailure as exc:
            raise RuntimeError(str(exc)) from None
        imported = getattr(self, "history_imported", None)
        if imported is not None:
            imported(Path(path))
        self.pdf_imported.emit()
        self._refresh()

    def cancel_pdf_import(self) -> None:
        self._import_cancel.set()

    def clear_pdf(self) -> None:
        try:
            self.file_tasks.run(lambda: self._execute(ClearPdf()))
        except _CommandFailure as exc:
            raise RuntimeError(str(exc)) from None
        self._refresh()

    # -- recognition start / cancel --------------------------------------

    def start_ai_model(self) -> bool:
        return self._start_stage(self._current_stage())

    def start_element_recognition(self) -> bool:
        stage = AIStatisticsStage.ELEMENT_RECOGNITION
        if self._current_stage() != stage.index:
            raise ValueError("Select the requested recognition stage first")
        return self._start_stage(stage.index)

    def cancel_ai_model(self) -> None:
        try:
            self._execute(CancelRecognition())
        except _CommandFailure as exc:
            self.operation_failed.emit(str(exc))
            return
        self._refresh()

    def run_ai_model(self) -> PageClassificationResult:
        """Synchronous compatibility entry point.

        The gateway has no blocking recognition command (the transport must not
        hold the write domain for minutes), so this delegates to the
        recognition session exactly like the legacy method did.
        """

        if self.is_ai_running:
            raise RuntimeError("A recognition task is already queued or running")
        try:
            result = self._recognition.run_ai_model()
        except (WorkspaceBusy, InvalidArgument) as exc:
            raise RuntimeError(str(exc)) from None
        self._refresh()
        return result

    # -- stage lifecycle -------------------------------------------------

    def classification_review(self) -> dict:
        input_revision = self._recognition.input_revision
        context = self._review_query(GetProjectContext(stage=0))
        if input_revision != self._recognition.input_revision:
            raise ValueError("The drawing changed. Restart classification review.")
        return {**context["agent1_review"], "project_id": context["project_id"], "revision": context["revision"]}

    def _review_query(self, query: Any) -> dict:
        if self.file_tasks.running:
            raise ValueError("Another drawing operation is running")
        result = self.file_tasks.run(lambda: self._gateway.query(query, self._context))
        if not result.ok:
            raise ValueError(result.error.message if result.error else "Review unavailable")
        return dict(result.value or {})

    def confirm_current_stage(self, *, evidence_ids=(), gap_resolutions=None,
                              threshold_review_decision=None, review_project_id=None, review_revision=None,
                              accept_layout_gaps=False) -> int:
        stage_before = self._current_stage()
        if review_project_id is not None and stage_before != 0:
            raise ValueError("The selected stage changed during classification review")
        review = getattr(self._workspace, "review", None)
        project_id = getattr(review, "project_id", "")
        try:
            # Both GUI and MCP use the same gate. The tab collects explicit
            # review choices and evidence before submitting this command.
            self._execute(
                ConfirmStageReview(
                    project_id=review_project_id if review_project_id is not None else str(project_id),
                    expected_review_revision=review_revision,
                    stage=int(stage_before),
                    evidence_ids=tuple(evidence_ids),
                    gap_resolutions=gap_resolutions,
                    threshold_review_decision=threshold_review_decision,
                    accept_layout_gaps=accept_layout_gaps,
                    notes="Confirmed in the AI Statistics tab after result review.",
                )
            )
        except _CommandFailure as exc:
            if stage_before == 0 and exc.code in {"invalid_argument", "revision_conflict", "busy"}:
                raise ValueError(str(exc)) from None
            self.operation_failed.emit(str(exc))
            return stage_before
        if stage_before == AIStatisticsStage.ELEMENT_RECOGNITION.index:
            self.agent3_confirmed.emit()
        self._refresh()
        return self._current_stage()

    def set_current_stage(self, index: int) -> None:
        try:
            self._execute(SelectStage(index=int(index)))
        except _CommandFailure as exc:
            raise RuntimeError(str(exc)) from None
        self._refresh()

    # -- recognition state edits -----------------------------------------

    def configure_element_recognition(
        self,
        tracker_definitions: tuple[TrackerDefinition, ...],
        default_panel_orientation: PanelOrientation = PanelOrientation.UNKNOWN,
        inv_settings: tuple[InvRecognitionSettings, ...] = (),
        default_offset_snap_step_strings: float = 1.0,
        expected_inv_names: tuple[str, ...] = (),
    ) -> None:
        try:
            self._execute(
                ConfigElementRecognition(
                    tracker_definitions=tuple(tracker_definitions),
                    default_panel_orientation=default_panel_orientation,
                    inv_settings=tuple(inv_settings),
                    default_offset_snap_step_strings=default_offset_snap_step_strings,
                    expected_inv_names=tuple(expected_inv_names),
                )
            )
        except _CommandFailure as exc:
            raise RuntimeError(str(exc)) from None
        self._refresh()

    def update_project_recognition_settings(
        self,
        orientation: PanelOrientation,
        snap_step: float,
    ) -> None:
        try:
            self._execute(
                UpdateProjectRecognitionSettings(
                    orientation=orientation, snap_step=snap_step
                )
            )
        except _CommandFailure as exc:
            raise RuntimeError(str(exc)) from None
        self.agent3_edited.emit()
        self._refresh()

    def update_inv_recognition_settings(
        self,
        inv_name: str,
        orientation: PanelOrientation | None,
        snap_step: float,
    ) -> None:
        try:
            self._execute(
                UpdateInvRecognitionSettings(
                    inv_name=inv_name,
                    orientation=orientation,
                    snap_step=snap_step,
                )
            )
        except _CommandFailure as exc:
            raise RuntimeError(str(exc)) from None
        self.agent3_edited.emit()
        self._refresh()

    def update_page_classification(self, page_number: int, page_type: str) -> None:
        try:
            self._execute(
                UpdatePageClassification(
                    page_number=int(page_number), page_type=str(page_type)
                )
            )
        except _CommandFailure as exc:
            raise RuntimeError(str(exc)) from None
        self._refresh()

    def update_overall_site_orientation(self, orientation: str | None) -> None:
        self._pending_orientation = (self._state_input_revision, orientation)
        try:
            self._submit_pending_orientation()
        except _CommandFailure as exc:
            self._pending_orientation = None
            raise RuntimeError(str(exc)) from None
        if self._pending_orientation is not None:
            # Keep the user's latest selection visible while the workspace is
            # publishing. The existing refresh timer retries without blocking Qt.
            self._state = replace(self._state, overall_site_orientation=orientation)
            self._pending.set()
            return
        self._refresh()

    def _submit_pending_orientation(self) -> None:
        pending = self._pending_orientation
        if pending is None:
            return
        # Check drawing identity and submit in the same write domain. Reopening
        # even the same PDF increments input_revision and discards the old edit.
        lock = self._workspace.write_lock
        if not lock.acquire(blocking=False):
            self._pending.set()
            return
        try:
            input_revision, orientation = pending
            if input_revision != self._recognition.input_revision:
                self._pending_orientation = None
                return
            try:
                self._execute(UpdateOverallSiteOrientation(orientation=orientation))
            except _CommandFailure as exc:
                if exc.code == "busy":
                    self._pending.set()
                    return
                self._pending_orientation = None
                raise
            self._pending_orientation = None
        finally:
            lock.release()

    def update_overall_site_review(
        self,
        results: tuple[OverallSiteExtraction, ...],
        orientation: str | None,
    ) -> None:
        try:
            self._execute(
                UpdateOverallSiteReview(
                    results=tuple(results), orientation=orientation
                )
            )
        except _CommandFailure as exc:
            raise RuntimeError(str(exc)) from None
        self._refresh()

    def replace_overall_site_extractions(
        self, results: tuple[OverallSiteExtraction, ...]
    ) -> None:
        try:
            self._execute(
                ReplaceOverallSiteExtractions(results=tuple(results))
            )
        except _CommandFailure as exc:
            raise RuntimeError(str(exc)) from None
        self._refresh()

    def replace_element_result(self, result: ElementRecognitionResult) -> None:
        try:
            self._execute(ReplaceElementResult(result=result))
        except _CommandFailure as exc:
            raise RuntimeError(str(exc)) from None
        self.agent3_edited.emit()
        self._refresh()

    def replace_element_review(self, tree: ReviewedTree, *, expected_tree=None) -> None:
        try:
            self._execute(ReplaceElementReview(tree=tree, expected_tree=expected_tree))
        except _CommandFailure as exc:
            raise RuntimeError(str(exc)) from None
        self.agent3_edited.emit()
        self._refresh()

    def recover_element_result(self, result: ElementRecognitionResult) -> None:
        """Publish a recovery when Agent3 failed without a result.

        The gateway has no recovery command because recovery only exists for the
        interactive failure path; delegate to the authoritative session.
        """

        if self._recognition.snapshot.element_recognition_result is not None:
            raise ValueError("Use replace_element_result for an existing result")
        try:
            self._recognition.recover_element_result(result)
        except InvalidArgument as exc:
            raise ValueError(str(exc)) from None
        self._refresh()

    # -- lifecycle -------------------------------------------------------

    def shutdown(self, timeout_ms: int | None = None) -> bool:
        """Stop the projection timer, unsubscribe and stop recognition workers."""

        if self._closed:
            return True
        self._closed = True
        self._pending_orientation = None
        self._timer.stop()
        self._pending.clear()
        if self._on_change_installed:
            try:
                self._recognition.on_change = self._previous_on_change
            except Exception:  # pragma: no cover - defensive
                logger.exception("ai_statistics adapter hook restore failed")
            self._on_change_installed = False
            self._previous_on_change = None
        subscription = self._subscription
        self._subscription = None
        if subscription is not None:
            close = getattr(subscription, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # pragma: no cover - defensive
                    logger.exception("ai_statistics adapter unsubscribe failed")
        try:
            stopped = self._recognition.shutdown(timeout_ms)
        except Exception:
            logger.exception("ai_statistics adapter recognition shutdown failed")
            return False
        return bool(stopped)

    # -- gateway helpers -------------------------------------------------

    def _execute(self, command: Any, context: CommandContext | None = None) -> Any:
        """Run one command in the workspace write domain and unwrap its value."""

        try:
            result = self._gateway.execute(command, context or self._context)
        except Exception as exc:  # noqa: BLE001 - broken custom gateway
            raise _CommandFailure(str(exc) or type(exc).__name__) from exc
        if getattr(result, "ok", False):
            return getattr(result, "value", None)
        error = getattr(result, "error", None)
        message = getattr(error, "message", "") or "Workspace operation failed"
        code = getattr(error, "code", "") or ""
        raise _CommandFailure(message, code)

    def _start_stage(self, index: int) -> bool:
        if self.is_ai_running:
            return False
        try:
            self._execute(StartRecognition(stage=index))
        except _CommandFailure as exc:
            # `StartRecognition` also enforces the evidence-backed review gate
            # that the MCP bridge needs.  The GUI already confirmed the stage
            # interactively through the tab's Confirm button; record that
            # confirmation as a stage review and retry through the gateway.
            if "confirm_stage_review" in str(exc):
                if self._record_prior_stage_reviews(index):
                    return self._resubmit_stage(index)
                # Never bypass the review gate: a GUI confirmation must produce
                # a real stage-review receipt first.
                raise ValueError(str(exc)) from None
            if exc.code == "busy":
                return False
            if exc.code == "invalid_argument":
                raise ValueError(str(exc)) from None
            self.operation_failed.emit(str(exc))
            raise RuntimeError(str(exc)) from None
        self._refresh()
        return True

    def _record_prior_stage_reviews(self, index: int) -> bool:
        """Record interactive confirms as reviews the gateway gate can read.

        The legacy Confirm button only advanced the workflow.  The gateway
        additionally requires one review receipt per earlier stage, so map
        the user's confirmation onto that audit record before retrying; the
        review service itself still validates readiness and panel orientation.
        """

        review = getattr(self._workspace, "review", None)
        project_id = getattr(review, "project_id", None)
        if not project_id:
            return False
        existing = getattr(review, "stage_reviews", None)
        known = set(existing) if isinstance(existing, dict) else set()
        for prior in range(index):
            if str(prior) in known:
                continue
            if self._recognition.snapshot.stage_statuses[prior] != AIStatisticsStageStatus.CONFIRMED:
                return False
            try:
                self._execute(
                    ConfirmStageReview(
                        project_id=str(project_id),
                        stage=prior,
                        evidence_ids=(),
                        notes=_GUI_STAGE_REVIEW_NOTE,
                    )
                )
            except _CommandFailure as exc:
                logger.info("stage review %s not recorded: %s", prior, exc)
                return False
        return True

    def _resubmit_stage(self, index: int) -> bool:
        try:
            self._execute(StartRecognition(stage=index))
        except _CommandFailure as exc:
            if exc.code == "busy":
                return False
            if exc.code == "invalid_argument":
                raise ValueError(str(exc)) from None
            self.operation_failed.emit(str(exc))
            raise RuntimeError(str(exc)) from None
        self._refresh()
        return True

    # -- refresh / signal marshalling ------------------------------------

    def _subscribe(self) -> None:
        events = getattr(self._workspace, "events", None)
        subscribe = getattr(events, "subscribe", None)
        if callable(subscribe):
            try:
                self._subscription = subscribe(self._on_workspace_event)
                return
            except Exception:  # pragma: no cover - defensive
                logger.exception("ai_statistics adapter event subscription failed")
        # A workspace assembled without an event bus (tests, embedded use) can
        # still notify through the recognition session.  Preserve any existing
        # callback instead of replacing the owner's publication hook.
        previous = getattr(self._recognition, "on_change", None)
        self._previous_on_change = previous

        def forward(areas: Any = None) -> None:
            if previous is not None:
                try:
                    previous(areas)
                except Exception:  # pragma: no cover - defensive
                    logger.exception("previous recognition.on_change failed")
            self._on_workspace_event(areas)

        try:
            self._recognition.on_change = forward
            self._on_change_installed = True
        except Exception:  # pragma: no cover - defensive
            logger.exception("ai_statistics adapter recognition hook failed")

    def _on_workspace_event(self, _event: Any = None) -> None:
        """Workspace event listener; runs on whichever thread published."""

        if not self._closed:
            self._pending.set()

    def _drain(self) -> None:
        if self._closed or self.file_tasks.running or not self._pending.is_set():
            return
        self._pending.clear()
        try:
            try:
                self._submit_pending_orientation()
            except _CommandFailure as exc:
                self.operation_failed.emit(str(exc))
            # Project edits also publish workspace events; do not re-render
            # the AI tab when the projection is unchanged by them.
            self._refresh(notify_unchanged=False)
        except Exception:  # pragma: no cover - defensive
            logger.exception("ai_statistics adapter refresh failed")

    def _refresh(self, *, notify_unchanged: bool = True) -> None:
        """Recompute the projection and emit only the signals that changed."""

        previous = self._state
        view = getattr(self._recognition, "try_view", None)
        state = self._build_state() if view is None else view(self._build_state)
        if state is None:
            self._pending.set()
            return
        self._state = state

        old_element = self._element_progress_key
        old_progress = self._progress_key
        element_key = _element_progress_key(state)
        progress_key = _progress_key(state)
        core_changed = _core_signature(state) != _core_signature(previous)

        if state.pdf_path != previous.pdf_path:
            self.pdf_changed.emit(
                str(state.pdf_path) if state.pdf_path is not None else ""
            )

        element_detail_changed = element_key != old_element
        progress_numbers_changed = progress_key != old_progress
        if element_detail_changed or (
            state.element_running and progress_numbers_changed
        ):
            if state.element_running:
                self.element_progress_changed.emit()

        if progress_numbers_changed:
            if state.information_recognition_running:
                self.progress_changed.emit(
                    state.information_progress_completed,
                    state.information_progress_total,
                )
            else:
                self.progress_changed.emit(
                    state.progress_completed, state.progress_total
                )

        self._element_progress_key = element_key
        self._progress_key = progress_key

        # Progress widgets are updated by their dedicated signals for all agents.
        if core_changed or notify_unchanged:
            self.state_changed.emit(state)

        self._report_job_outcomes()

    def _publish(self) -> None:
        """Force one projection refresh.

        Compatibility entry point for tests that mutate the workflow directly
        instead of going through a gateway command.  Production code never
        calls this; it relies on the coalesced workspace-event refresh.
        """

        self._refresh()

    def _report_job_outcomes(self) -> None:
        for status in self._job_snapshot():
            job_id = getattr(status, "operation_id", "") or ""
            job_state = getattr(status, "status", "") or ""
            if not job_id:
                continue
            if (job_state == "failed" and getattr(status, "kind", None) == "agent2"
                    and self._state.information_recognition_running):
                continue
            previous = self._job_states.get(job_id)
            self._job_states[job_id] = job_state
            if job_state not in _TERMINAL_JOB_STATES:
                continue
            if previous is not None and previous in _TERMINAL_JOB_STATES:
                continue
            if previous == job_state:
                continue
            self._report_job_terminal(job_id, status)

    def _report_job_terminal(self, job_id: str, status: Any) -> None:
        kind = getattr(status, "kind", "") or ""
        job_state = getattr(status, "status", "") or ""
        if job_state == "succeeded":
            result = self._job_result(job_id)
            if kind == "agent1" and result is not None:
                self.classification_finished.emit(result)
            elif kind == "agent2" and result is not None:
                self.information_recognition_finished.emit(result)
            elif kind == "agent3" and result is not None:
                self.element_finished.emit(result)
            return
        if job_state == "failed":
            message = getattr(status, "error", None) or "Recognition failed."
            if kind == "repair_plan":
                # Repairs are external review work, not recognition failures.
                # Keep the failed job and diagnostic report available to tools
                # without interrupting the user with a recognition dialog.
                result = self._job_result(job_id)
                self.repair_plan_paused.emit(result if isinstance(result, dict) else {"error": str(message)})
            elif kind == "agent2":
                self.information_recognition_failed.emit(str(message))
            else:
                self.operation_failed.emit(str(message))
            return
        if job_state == "cancelled" and kind in _AGENT_KIND_STAGE:
            self.operation_cancelled.emit()

    # -- state composition ------------------------------------------------

    def _build_state(self) -> AIStatisticsViewState:
        snapshot = self._snapshot()
        self._state_input_revision = self._recognition.input_revision
        pending_orientation = self._pending_orientation
        if pending_orientation is not None and pending_orientation[0] != self._state_input_revision:
            self._pending_orientation = pending_orientation = None
        workflow = self._recognition.workflow
        is_running = self._recognition.is_running
        element_selected = (
            snapshot.selected_stage == AIStatisticsStage.ELEMENT_RECOGNITION
        )
        queued_kind = self._queued_job_kind()
        classification = snapshot.page_classification
        overall_preview_image_ids = ()
        if classification is not None and snapshot.selected_stage is AIStatisticsStage.INFO_RECOGNITION:
            images = classification.cached_images_for_type(DrawingPageType.OVERALL_LAYOUT.value)
            overall_preview_image_ids = tuple(sorted((number, id(image)) for number, image in images.items()))

        def stage_status(stage: AIStatisticsStage) -> AIStatisticsStageStatus:
            try:
                return snapshot.stage_statuses[stage.index]
            except Exception:  # pragma: no cover - defensive
                return AIStatisticsStageStatus.WAITING

        return AIStatisticsViewState(
            recognition_queued=bool(
                getattr(self._recognition, "recognition_queued", False)
            ),
            queue_position=int(
                getattr(self._recognition, "queue_position", 0) or 0
            ),
            pdf_path=snapshot.pdf_path,
            page_count=int(getattr(snapshot, "page_count", 0) or 0),
            current_stage=snapshot.selected_stage.index,
            active_stage=(
                snapshot.active_stage.index
                if snapshot.active_stage is not None
                else None
            ),
            furthest_stage=(
                snapshot.furthest_stage.index
                if snapshot.furthest_stage is not None
                else None
            ),
            run_enabled=(
                not is_running
                and (
                    workflow.is_run_enabled()
                    or workflow.is_overall_site_run_enabled()
                )
            ),
            classification_running=(
                queued_kind == "agent1"
                or stage_status(AIStatisticsStage.PAGE_CLASSIFICATION)
                == AIStatisticsStageStatus.RUNNING
            ),
            element_running=(
                queued_kind == "agent3"
                or stage_status(AIStatisticsStage.ELEMENT_RECOGNITION)
                == AIStatisticsStageStatus.RUNNING
            ),
            information_recognition_running=(
                queued_kind == "agent2"
                or stage_status(AIStatisticsStage.INFO_RECOGNITION)
                == AIStatisticsStageStatus.RUNNING
            ),
            progress_completed=(
                snapshot.element_progress_completed
                if element_selected
                else snapshot.classification_progress_completed
            ),
            progress_total=(
                snapshot.element_progress_total
                if element_selected
                else snapshot.classification_progress_total
            ),
            element_progress_steps=tuple(
                getattr(snapshot, "element_progress_steps", ()) or ()
            ),
            element_progress_current_step=str(
                getattr(snapshot, "element_progress_current_step", "") or ""
            ),
            element_progress_page_number=getattr(
                snapshot, "element_progress_page_number", None
            ),
            element_progress_detail=str(
                getattr(snapshot, "element_progress_detail", "") or ""
            ),
            element_progress_active_tasks=tuple(
                getattr(snapshot, "element_progress_active_tasks", ()) or ()
            ),
            information_progress_completed=int(
                getattr(snapshot, "information_progress_completed", 0) or 0
            ),
            information_progress_total=int(
                getattr(snapshot, "information_progress_total", 0) or 0
            ),
            error_message=str(getattr(snapshot, "error_message", "") or ""),
            page_classification=classification,
            overall_preview_image_ids=overall_preview_image_ids,
            element_recognition_result=snapshot.element_recognition_result,
            overall_site_extractions=tuple(
                getattr(snapshot, "overall_site_extractions", ()) or ()
            ),
            overall_site_orientation=(pending_orientation[1] if pending_orientation is not None
                                      else getattr(snapshot, "overall_site_orientation", None)),
            confirm_enabled=(
                not is_running
                and workflow.is_confirm_enabled(
                    AIStatisticsStage.PAGE_CLASSIFICATION
                ),
                not is_running
                and workflow.is_confirm_enabled(
                    AIStatisticsStage.INFO_RECOGNITION
                ),
                not is_running
                and workflow.is_confirm_enabled(
                    AIStatisticsStage.ELEMENT_RECOGNITION
                ),
            ),
            info_recognition_retry=(
                snapshot.selected_stage == AIStatisticsStage.INFO_RECOGNITION
                and workflow.is_overall_site_retry_run()
            ),
            stage_statuses=tuple(
                _status_state(status) for status in snapshot.stage_statuses
            ),
            project_type=getattr(
                getattr(snapshot, "drawing_context", None), "project_type", ""
            )
            or "",
            eor=getattr(
                getattr(snapshot, "drawing_context", None), "eor", ""
            )
            or "",
        )

    def _snapshot(self) -> Any:
        """Composite workspace snapshot, falling back to the recognition one."""

        snapshot_attr = getattr(self._workspace, "snapshot", None)
        if snapshot_attr is not None:
            try:
                composite = (
                    snapshot_attr() if callable(snapshot_attr) else snapshot_attr
                )
            except Exception:  # pragma: no cover - defensive
                logger.exception("workspace snapshot failed")
            else:
                recognition_snapshot = getattr(composite, "recognition", None)
                if recognition_snapshot is not None:
                    return recognition_snapshot
                if hasattr(composite, "selected_stage"):
                    return composite
        return self._recognition.snapshot

    def _current_stage(self) -> int:
        try:
            return int(self._recognition.snapshot.selected_stage.index)
        except Exception:  # pragma: no cover - defensive
            return int(getattr(self._state, "current_stage", 0) or 0)

    def _job_snapshot(self) -> tuple[Any, ...]:
        jobs = getattr(self._recognition, "jobs", None)
        snapshot = getattr(jobs, "snapshot", None)
        if not callable(snapshot):
            return ()
        try:
            return tuple(snapshot())
        except Exception:  # pragma: no cover - defensive
            logger.exception("job snapshot failed")
            return ()

    def _snapshot_job_states(self) -> dict[str, str]:
        states: dict[str, str] = {}
        for status in self._job_snapshot():
            job_id = getattr(status, "operation_id", "") or ""
            if job_id:
                states[job_id] = getattr(status, "status", "") or ""
        return states

    def _queued_job_kind(self) -> str:
        if not getattr(self._recognition, "recognition_queued", False):
            return ""
        job_id = getattr(self._recognition, "active_job_id", None)
        if not job_id:
            return ""
        jobs = getattr(self._recognition, "jobs", None)
        status_or_none = getattr(jobs, "status_or_none", None)
        if not callable(status_or_none):
            return ""
        status = status_or_none(job_id)
        if status is None:
            return ""
        return getattr(status, "kind", "") or ""

    def _job_result(self, job_id: str) -> Any:
        jobs = getattr(self._recognition, "jobs", None)
        result = getattr(jobs, "result", None)
        if not callable(result):
            return None
        try:
            return result(job_id)
        except Exception:  # pragma: no cover - defensive
            return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _absolute_pdf_path(path: str | Path) -> Path:
    path = Path(path)
    try:
        return path.expanduser().resolve()
    except OSError:  # pragma: no cover - unreadable parent
        return path


def _status_state(status: Any) -> StageStatusState:
    label = _STATUS_LABELS.get(status)
    if label is not None:
        return label
    # Unknown/string statuses still render a stable waiting-like label.
    name = getattr(status, "name", None) or str(status)
    return StageStatusState(
        f"ai_statistics.status.{str(name).lower()}", str(name).lower()
    )


def _element_progress_key(state: AIStatisticsViewState) -> tuple[Any, ...]:
    return tuple(getattr(state, name) for name in _ELEMENT_PROGRESS_FIELDS)


def _progress_key(state: AIStatisticsViewState) -> tuple[int, int, int, int]:
    return tuple(int(getattr(state, name) or 0) for name in _PROGRESS_FIELDS)  # type: ignore[return-value]


def _core_signature(state: AIStatisticsViewState) -> tuple[Any, ...]:
    """Cheap identity signature of every non-progress state field.

    Large recognition results are compared by identity: the core replaces
    them instead of mutating them, and a structural comparison on every
    progress event would be far more expensive than the UI refresh itself.
    """

    return (
        state.pdf_path,
        state.page_count,
        state.current_stage,
        state.active_stage,
        state.furthest_stage,
        state.run_enabled,
        state.classification_running,
        state.element_running,
        state.information_recognition_running,
        state.error_message,
        id(state.page_classification),
        state.overall_preview_image_ids,
        id(state.element_recognition_result),
        tuple(id(item) for item in state.overall_site_extractions),
        state.overall_site_orientation,
        state.confirm_enabled,
        state.info_recognition_retry,
        state.stage_statuses,
        state.project_type,
        state.eor,
        state.recognition_queued,
        state.queue_position,
    )


__all__ = [
    "AIStatisticsViewState",
    "StageStatusState",
    "WorkspaceAIStatisticsViewModel",
]
