"""Stateful application workflow for AI Statistics."""

from __future__ import annotations

from count_and_design.application.config import RenderConfig

from ...models.drawing_scale import DrawingScale

import logging
import multiprocessing
import threading
from collections.abc import Iterator, Mapping, MutableMapping
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict, fields, replace
from pathlib import Path


from .models import (
    AIStatisticsActiveTask,
    AIStatisticsProgressStep,
    AIStatisticsSnapshot,
    AIStatisticsStage,
    AIStatisticsStageStatus,
    DrawingContext,
    DrawingPageType,
    EOR_OPTIONS,
    PROJECT_TYPE_OPTIONS,
    PageClassificationResult,
    LazyPageImages,
    RecognitionState,
    ReviewedTree,
    TrackerOcrTotal,
)
from ..config import DrawingClassificationConfig, OverallSiteExtractionConfig
from .pdf_rendering import initialize_pdf_render_worker, render_high_resolution_page, render_high_resolution_page_worker
from .element_recognition import (
    AGENT3_PROGRESS_STEP_ORDER,
    Agent3Cancelled,
    Agent3ElementRecognizer,
    Agent3ProgressUpdate,
    Agent2ElementContract,
    ArrayLayoutPageInput,
    ElementRecognitionRequest,
    ElementRecognitionResult,
    InvExpectedStringCount,
    InvRecognitionSettings,
    PanelOrientation,
    TrackerDefinition,
    inv_names_from_overall_site,
    inv_string_counts_from_overall_site,
    match_inv_names,
)
from .element_recognition.contracts import AGENT3_LYNX_EVIDENCE_STEPS
from .element_recognition.process_runner import Agent3ProcessRunner
from .element_recognition.box_review import current_box_issues
from .element_recognition.issue_causality import resolve_issue_causality
from .element_recognition.issue_review import with_issues
from .element_recognition.issues import IssueCode
from .process_task import ProcessTask, TaskCancelled, RemoteTaskError
from .preprocessing import BackgroundPreprocessor, read_prepared_overall_image
from .element_recognition.service import (
    annotate_tracker_length_outliers,
    encode_agent3_page_png,
    recalculate_agent2_geometry,
    redetermine_page_inv_names,
)
from .info_recognition import (
    Agent2Cancelled,
    Agent2OverallSiteRecognizer,
    OverallSiteExtraction,
    build_agent4_validation_input,
)
from .info_recognition.overall_site import (
    STRATEGY_MINERU_GLM,
    Agent2OverallSiteError,
    _consolidate_duplicate_overall_pages,
)
from .page_classification import (
    Agent1Cancelled,
    Agent1NoRelevantDrawingPagesError,
    Agent1NoReadablePagesError,
    Agent1ProgressCallback,
    EmbeddingPageClassificationProvider,
    PageClassificationProvider,
)
from .validation import (
    Agent4ValidationService,
    element_review_to_validation_payload,
    reviewed_tree_to_validation_payload,
)

_OVERALL_SITE_PANEL_ORIENTATIONS = {
    "P-B": PanelOrientation.TOWARD_BOX,
    "N-B": PanelOrientation.AWAY_FROM_BOX,
    "P-N": PanelOrientation.POSITIVE_NORTH,
    "P-S": PanelOrientation.POSITIVE_SOUTH,
    "P-E": PanelOrientation.POSITIVE_EAST,
    "P-W": PanelOrientation.POSITIVE_WEST,
}

logger = logging.getLogger(__name__)

_RERUNNABLE_AGENT1_STATUSES = {
    AIStatisticsStageStatus.WAITING,
    AIStatisticsStageStatus.FAILED,
    AIStatisticsStageStatus.RESULT_READY,
    AIStatisticsStageStatus.NEEDS_CONFIRM,
    AIStatisticsStageStatus.CONFIRMED,
}
_RERUNNABLE_AGENT2_STATUSES = {
    AIStatisticsStageStatus.WAITING,
    AIStatisticsStageStatus.FAILED,
    AIStatisticsStageStatus.RESULT_READY,
    AIStatisticsStageStatus.NEEDS_CONFIRM,
    AIStatisticsStageStatus.CONFIRMED,
}


class AIStatisticsWorkflowError(RuntimeError):
    """Raised when the AI Statistics workflow receives an invalid command."""


class AIStatisticsWorkflow:
    """Own the Agent1-4 workflow state outside the PySide view layer."""

    def __init__(
        self,
        page_classification_provider: PageClassificationProvider | None = None,
        overall_site_recognizer: Agent2OverallSiteRecognizer | None = None,
        validation_service: Agent4ValidationService | None = None,
        element_recognizer: Agent3ElementRecognizer | None = None,
        *,
        auto_warm_element_runtime: bool = False,
    ) -> None:
        self._snapshot = AIStatisticsSnapshot()
        self._page_classification_provider = (
            page_classification_provider
            or EmbeddingPageClassificationProvider()
        )
        self._overall_site_recognizer = overall_site_recognizer
        self._validation_service = validation_service or Agent4ValidationService()
        self._element_recognizer = element_recognizer
        # Production Agent3 is isolated because its blocking HTTP and ONNX
        # calls cannot be interrupted safely inside the GUI process. Injected
        # recognizers remain in-process for tests and integrations.
        self._element_process_runner = (
            Agent3ProcessRunner() if element_recognizer is None else None
        )
        # Opt-in warmup applies only to explicitly injected in-process
        # recognizers. Production model initialization stays in the killable
        # process above.
        self._auto_warm_element_runtime = auto_warm_element_runtime
        self._element_warmup_started = False
        self._isolate_classification = auto_warm_element_runtime and page_classification_provider is None
        self._isolate_overall = auto_warm_element_runtime and overall_site_recognizer is None
        self._classification_task = None
        self._overall_task = None
        self._overall_use_retry_strategy = False
        self._preprocessor = None
        self._agent2_inv_names: tuple[str, ...] = ()
        self._agent2_inv_string_counts: tuple[InvExpectedStringCount, ...] = ()
        self._page_scales: tuple[DrawingScale, ...] = ()
        self._tracker_definitions: tuple[TrackerDefinition, ...] = ()
        self._default_panel_orientation = PanelOrientation.UNKNOWN
        self._default_offset_snap_step_strings = 1.0
        self._inv_recognition_settings: tuple[InvRecognitionSettings, ...] = ()

    @property
    def snapshot(self) -> AIStatisticsSnapshot:
        return self._snapshot

    _HISTORY_SETTINGS = (
        "_agent2_inv_names", "_agent2_inv_string_counts", "_tracker_definitions",
        "_default_panel_orientation", "_default_offset_snap_step_strings",
        "_inv_recognition_settings", "_page_scales",
    )

    def _history_snapshot(self) -> AIStatisticsSnapshot:
        # Progress counters and active worker metadata are transient.
        return replace(
            self._snapshot, classification_progress_completed=0,
            classification_progress_total=0, element_progress_completed=0,
            element_progress_total=0, element_progress_steps=(),
            element_progress_current_step="", element_progress_page_number=None,
            element_progress_detail="", element_progress_active_tasks=(),
            information_progress_completed=0, information_progress_total=0,
        )

    def history_content_refs(self) -> tuple[object, ...]:
        snapshot = self._history_snapshot()
        return tuple(
            getattr(snapshot, field.name)
            for field in fields(snapshot)
            if field.name not in {"selected_stage", "active_stage"}
        ) + tuple(getattr(self, key) for key in self._HISTORY_SETTINGS)

    def _history_data(self) -> tuple[AIStatisticsSnapshot, dict]:
        return self._history_snapshot(), {key: getattr(self, key) for key in self._HISTORY_SETTINGS}

    def capture_history(self) -> tuple[AIStatisticsSnapshot, dict]:
        from copy import deepcopy

        snapshot, settings = self._history_data()
        classification = snapshot.page_classification
        images = classification.page_images if classification is not None else None
        # Only the immutable render parameters of lazy images are encoded.
        memo = {id(images): images} if isinstance(images, LazyPageImages) else {}
        result = snapshot.element_recognition_result
        if result is not None:
            # Detections and their bounds are immutable. Pages, raw metadata
            # and issue parameters still need a snapshot of their own.
            memo.update((id(page.detections), page.detections) for page in result.pages)
        return deepcopy((snapshot, settings), memo)

    @staticmethod
    def encode_history(data: tuple[AIStatisticsSnapshot, dict]) -> dict:
        from ..project_history import encode

        snapshot, settings = data
        return {"snapshot": encode(snapshot), "settings": {key: encode(value) for key, value in settings.items()}}

    def history_payload(self) -> dict:
        return self.encode_history(self._history_data())

    def restore_history(self, payload: dict, pdf_path: Path) -> None:
        snapshot, settings = self.decode_history(payload, pdf_path)
        self.apply_history(snapshot, settings)

    @classmethod
    def decode_history(cls, payload: dict, pdf_path: Path) -> tuple[AIStatisticsSnapshot, dict]:
        from ..project_history import decode
        snapshot = decode(payload["snapshot"], pdf_path=pdf_path)
        if (not isinstance(snapshot, AIStatisticsSnapshot)
                or not isinstance(snapshot.page_count, int) or snapshot.page_count <= 0):
            raise ValueError("Invalid workflow snapshot")
        if (len(snapshot.stage_statuses) != 4
                or any(not isinstance(status, AIStatisticsStageStatus) for status in snapshot.stage_statuses)
                or not isinstance(snapshot.selected_stage, AIStatisticsStage)
                or any(stage is not None and not isinstance(stage, AIStatisticsStage)
                       for stage in (snapshot.active_stage, snapshot.furthest_stage))):
            raise ValueError("Invalid workflow stages")
        if (snapshot.page_classification is not None
                and snapshot.page_classification.total_pages != snapshot.page_count):
            raise ValueError("Saved page classification does not match the drawing")
        # A killed worker cannot be resumed. Keep committed results and allow retry.
        statuses = tuple(AIStatisticsStageStatus.WAITING if status is AIStatisticsStageStatus.RUNNING
                         else status for status in snapshot.stage_statuses)
        settings = {key: decode(payload["settings"][key], pdf_path=pdf_path)
                    for key in cls._HISTORY_SETTINGS if key != "_page_scales"}
        if "_page_scales" in payload["settings"]:
            settings["_page_scales"] = decode(payload["settings"]["_page_scales"], pdf_path=pdf_path)
        else:
            # Older history records did not persist the recognition setting.
            # Recover scales from their reviewed result, never the project
            # that happened to be open before this one was restored.
            tree = snapshot.reviewed_tree or getattr(snapshot.element_recognition_result, "reviewed_tree", None)
            settings["_page_scales"] = tuple(tree.page_scales) if tree is not None else ()
        retry_pending = snapshot.overall_site_retry_pending or (
            bool(snapshot.overall_site_extractions)
            and snapshot.stage_statuses[1] is AIStatisticsStageStatus.RUNNING
        )
        result = snapshot.element_recognition_result
        if result is not None:
            saved_issues = result.all_issues
            issues = resolve_issue_causality(saved_issues)
            if any(issue.code == IssueCode.BOX_PARENT_REVIEW_REQUIRED.value for issue in issues):
                issues = tuple(current_box_issues(result, issues))
            updated = result if issues == saved_issues else with_issues(result, issues)
            definitions = settings["_tracker_definitions"]
            if definitions and any(
                issue.code == IssueCode.TRACKER_LENGTH_OUTLIER.value and "tracker_id" in issue.params
                for issue in issues
            ):
                updated = annotate_tracker_length_outliers(updated, definitions)
            if updated is not result:
                snapshot = replace(
                    snapshot, element_recognition_result=updated,
                    reviewed_tree=(updated.reviewed_tree if snapshot.reviewed_tree == result.reviewed_tree
                                   else snapshot.reviewed_tree),
                )
        return replace(snapshot, pdf_path=pdf_path, stage_statuses=statuses,
                       overall_site_retry_pending=retry_pending), settings

    def apply_history(self, snapshot: AIStatisticsSnapshot, settings: dict) -> None:
        self._snapshot = snapshot
        for key, value in settings.items():
            setattr(self, key, value)

    @property
    def page_classification_provider(self) -> PageClassificationProvider:
        return self._page_classification_provider

    def clear_pdf(self) -> AIStatisticsSnapshot:
        self.stop_background_work(clear=True)
        self._snapshot = AIStatisticsSnapshot()
        self._agent2_inv_names = ()
        self._agent2_inv_string_counts = ()
        self._page_scales: tuple[DrawingScale, ...] = ()
        self._tracker_definitions = ()
        self._default_panel_orientation = PanelOrientation.UNKNOWN
        self._default_offset_snap_step_strings = 1.0
        self._inv_recognition_settings = ()
        return self._snapshot

    @property
    def element_recognition_request(self) -> ElementRecognitionRequest | None:
        try:
            return self._build_element_request()
        except AIStatisticsWorkflowError:
            return None

    @property
    def element_recognition_request_metadata(self) -> ElementRecognitionRequest | None:
        """Request metadata without touching any high-resolution page bytes.

        Safe to evaluate on the GUI thread for previews and enablement checks;
        materializing the actual PNGs happens in the recognition worker.
        """

        try:
            return self._build_element_request(materialize_images=False)
        except AIStatisticsWorkflowError:
            return None

    @property
    def array_layout_page_numbers(self) -> tuple[int, ...]:
        result = self._snapshot.page_classification
        if result is None:
            return ()
        return tuple(
            page.page_number
            for page in result.pages
            if page.page_type == DrawingPageType.ARRAY_LAYOUT.value
        )

    @property
    def agent2_inv_names(self) -> tuple[str, ...]:
        return self._agent2_inv_names

    @property
    def agent2_tracker_definitions(self) -> tuple[TrackerDefinition, ...]:
        return self._tracker_definitions

    @property
    def panel_orientation(self) -> PanelOrientation:
        return self._default_panel_orientation

    def require_panel_orientation(self) -> None:
        if self._default_panel_orientation not in _OVERALL_SITE_PANEL_ORIENTATIONS.values():
            raise AIStatisticsWorkflowError(
                "Panel installation direction is required in Agent2 before Agent3 recognition "
                "or calculation. Supply the project's direction as P-N, P-S, P-E, P-W, P-B, or N-B."
            )

    def configure_element_recognition(
        self,
        tracker_definitions: tuple[TrackerDefinition, ...],
        default_panel_orientation: PanelOrientation = PanelOrientation.UNKNOWN,
        inv_settings: tuple[InvRecognitionSettings, ...] = (),
        default_offset_snap_step_strings: float = 1.0,
        expected_inv_names: tuple[str, ...] = (),
        expected_inv_string_counts: tuple[InvExpectedStringCount, ...] = (),
        page_scales: tuple[DrawingScale, ...] = (),
    ) -> AIStatisticsSnapshot:
        """Store the Agent2-to-Agent3 contract without importing Agent2 types."""

        if default_offset_snap_step_strings <= 0:
            raise AIStatisticsWorkflowError(
                "Project offset snap step must be positive."
            )
        self._agent2_inv_names = tuple(expected_inv_names)
        self._agent2_inv_string_counts = tuple(expected_inv_string_counts)
        self._page_scales = tuple(page_scales)
        self._tracker_definitions = tuple(tracker_definitions)
        self._default_panel_orientation = default_panel_orientation
        self._default_offset_snap_step_strings = (
            default_offset_snap_step_strings
        )
        self._inv_recognition_settings = tuple(inv_settings)
        statuses = _set_status(
            self._snapshot.stage_statuses,
            AIStatisticsStage.ELEMENT_RECOGNITION,
            AIStatisticsStageStatus.WAITING,
        )
        statuses = _set_status(
            statuses,
            AIStatisticsStage.VALIDATION,
            AIStatisticsStageStatus.WAITING,
        )
        self._snapshot = _replace_snapshot(
            self._snapshot,
            tracker_totals=_tracker_totals_for_definitions(tracker_definitions),
            element_recognition_result=None,
            reviewed_tree=None,
            validation_report=None,
            stage_statuses=statuses,
        )
        return self._snapshot

    def configure_agent2_contract(
        self,
        contract: Agent2ElementContract,
    ) -> AIStatisticsSnapshot:
        """Configure Agent3 through the isolated Agent2 adapter."""

        return self.configure_element_recognition(
            contract.tracker_definitions,
            contract.default_panel_orientation,
            contract.inv_settings,
            contract.default_offset_snap_step_strings,
            contract.inv_names,
            contract.inv_string_counts,
            contract.page_scales,
        )

    def update_project_recognition_settings(
        self,
        panel_orientation: PanelOrientation,
        offset_snap_step_strings: float,
    ) -> AIStatisticsSnapshot:
        if offset_snap_step_strings <= 0:
            raise AIStatisticsWorkflowError(
                "Project offset snap step must be positive."
            )
        self._default_panel_orientation = panel_orientation
        self._default_offset_snap_step_strings = offset_snap_step_strings
        return self._snapshot

    def update_inv_recognition_settings(
        self,
        inv_name: str,
        *,
        panel_orientation: PanelOrientation | None = None,
        offset_snap_step_strings: float = 1.0,
    ) -> AIStatisticsSnapshot:
        if offset_snap_step_strings <= 0:
            raise AIStatisticsWorkflowError("Offset snap step must be positive.")
        updated = [item for item in self._inv_recognition_settings if item.inv_name != inv_name]
        updated.append(
            InvRecognitionSettings(
                inv_name=inv_name,
                panel_orientation=panel_orientation,
                offset_snap_step_strings=offset_snap_step_strings,
            )
        )
        self._inv_recognition_settings = tuple(updated)
        return self._snapshot

    def load_pdf(
        self,
        path: str | Path,
        page_count: int,
        *,
        project_type: str = "",
        eor: str = "",
    ) -> AIStatisticsSnapshot:
        if page_count <= 0:
            raise AIStatisticsWorkflowError("PDF page count must be positive.")
        if project_type or eor:
            context = DrawingContext(project_type=project_type, eor=eor)
            _require_drawing_context(context)
        else:
            context = self._snapshot.drawing_context
        # A new drawing must never inherit another project's electrical settings.
        # The ViewModel restores snapshot/settings if durable import fails.
        self.clear_pdf()
        self._snapshot = AIStatisticsSnapshot(
            pdf_path=Path(path),
            page_count=page_count,
            drawing_context=context,
        )
        self._page_scales = ()
        return self._snapshot

    def update_drawing_context(self, *, project_type: str, eor: str) -> AIStatisticsSnapshot:
        """Correct metadata in place, preserving recognition evidence and results."""
        if self._snapshot.pdf_path is None:
            raise AIStatisticsWorkflowError("Import a PDF before correcting its context")
        context = DrawingContext(project_type=project_type, eor=eor)
        _require_drawing_context(context)
        self.stop_background_work(clear=True)
        statuses = tuple(AIStatisticsStageStatus.NEEDS_CONFIRM if s in {
            AIStatisticsStageStatus.CONFIRMED, AIStatisticsStageStatus.RESULT_READY,
            AIStatisticsStageStatus.NEEDS_CONFIRM} else s for s in self._snapshot.stage_statuses[:3])
        self._snapshot = replace(self._snapshot, drawing_context=context,
            stage_statuses=(*statuses,AIStatisticsStageStatus.WAITING),validation_report=None,
            drawing_context_requires_review=True)
        return self._snapshot

    def set_current_stage(self, index: int) -> AIStatisticsSnapshot:
        stage = AIStatisticsStage.from_index(index)
        if not self.is_stage_clickable(stage):
            raise AIStatisticsWorkflowError(
                f"Stage is not available yet: {stage.name}"
            )
        self._snapshot = replace(
            self._snapshot,
            selected_stage=stage,
            active_stage=stage,
        )
        return self._snapshot

    def begin_page_classification(self) -> AIStatisticsSnapshot:
        self.stop_background_work(clear=True)
        snapshot = self._snapshot
        if snapshot.pdf_path is None:
            raise AIStatisticsWorkflowError("No PDF is loaded.")
        if snapshot.selected_stage != AIStatisticsStage.PAGE_CLASSIFICATION:
            raise AIStatisticsWorkflowError(
                "AI model can only be started from Page Classification."
            )
        if self.status_for(AIStatisticsStage.PAGE_CLASSIFICATION) not in (
            _RERUNNABLE_AGENT1_STATUSES
        ):
            raise AIStatisticsWorkflowError(
                "Page Classification has already started or produced a result."
            )
        if self.status_for(AIStatisticsStage.PAGE_CLASSIFICATION) not in {
            AIStatisticsStageStatus.WAITING,
            AIStatisticsStageStatus.FAILED,
        } and self._agent2_and_downstream_have_progress():
            self._invalidate_agent2_and_downstream()
            snapshot = self._snapshot
        self._snapshot = _replace_snapshot(
            snapshot,
            active_stage=AIStatisticsStage.PAGE_CLASSIFICATION,
            stage_statuses=_set_status(
                snapshot.stage_statuses,
                AIStatisticsStage.PAGE_CLASSIFICATION,
                AIStatisticsStageStatus.RUNNING,
            ),
            classification_progress_completed=0,
            classification_progress_total=snapshot.page_count,
            error_message="",
        )
        return self._snapshot

    def classify_page_document(
        self,
        *,
        on_progress: Agent1ProgressCallback | None = None,
        is_cancelled=None,
    ) -> PageClassificationResult:
        snapshot = self._snapshot
        if snapshot.pdf_path is None:
            raise AIStatisticsWorkflowError("No PDF is loaded.")
        if self.status_for(
            AIStatisticsStage.PAGE_CLASSIFICATION
        ) != AIStatisticsStageStatus.RUNNING:
            raise AIStatisticsWorkflowError(
                "Page Classification has not been started."
            )
        classification_options = {}
        if isinstance(self._page_classification_provider, EmbeddingPageClassificationProvider):
            classification_options["eor"] = snapshot.drawing_context.eor
        if self._isolate_classification:
            from .provider_processes import classify
            task = self._classification_task = ProcessTask()
            try:
                pages, thumbnails, size = task.run(classify,
                    (str(snapshot.pdf_path), snapshot.page_count, snapshot.drawing_context.eor),
                    on_event=lambda kind, *args: on_progress(*args) if kind == "progress" and on_progress else None,
                    is_cancelled=is_cancelled)
                result = PageClassificationResult(pages=pages, thumbnails=thumbnails,
                    page_images=LazyPageImages(snapshot.pdf_path, snapshot.page_count, width=size[0], height=size[1]))
            except TaskCancelled as exc:
                raise Agent1Cancelled("Page classification was cancelled.") from exc
            except RemoteTaskError as exc:
                if exc.kind == "Agent1NoReadablePagesError":
                    raise Agent1NoReadablePagesError(str(exc)) from exc
                raise
            finally:
                self._classification_task = None
        else:
            result = self._page_classification_provider.classify(
                snapshot.pdf_path,
                snapshot.page_count,
                on_progress=on_progress,
                is_cancelled=is_cancelled,
                **classification_options,
            )
        if not any(
            result.has_page_type(page_type.value)
            for page_type in (
                DrawingPageType.ARRAY_LAYOUT,
                DrawingPageType.OVERALL_LAYOUT,
            )
        ):
            raise Agent1NoRelevantDrawingPagesError(
                "No Array Layout or Overall Layout pages were recognized. "
                "This PDF may not be a drawing for the current project. "
                "Please upload the correct project drawing PDF."
            )
        return result

    def update_page_classification_progress(
        self,
        completed: int,
        total: int,
    ) -> AIStatisticsSnapshot:
        if self.status_for(
            AIStatisticsStage.PAGE_CLASSIFICATION
        ) != AIStatisticsStageStatus.RUNNING:
            return self._snapshot
        self._snapshot = _replace_snapshot(
            self._snapshot,
            classification_progress_completed=max(0, min(completed, total)),
            classification_progress_total=max(0, total),
        )
        return self._snapshot

    def complete_page_classification(
        self,
        result: PageClassificationResult,
    ) -> AIStatisticsSnapshot:
        if result.total_pages != self._snapshot.page_count:
            raise AIStatisticsWorkflowError(
                "Page classifier result does not match PDF page count."
            )
        self._snapshot = _replace_snapshot(
            self._snapshot,
            furthest_stage=AIStatisticsStage.PAGE_CLASSIFICATION,
            stage_statuses=_set_status(
                self._snapshot.stage_statuses,
                AIStatisticsStage.PAGE_CLASSIFICATION,
                AIStatisticsStageStatus.RESULT_READY,
            ),
            classification_progress_completed=result.total_pages,
            classification_progress_total=result.total_pages,
            error_message="",
            page_classification=result,
        )
        self.start_background_preprocessing()
        return self._snapshot

    def fail_page_classification(self, message: str) -> AIStatisticsSnapshot:
        self._snapshot = _replace_snapshot(
            self._snapshot,
            stage_statuses=_set_status(
                self._snapshot.stage_statuses,
                AIStatisticsStage.PAGE_CLASSIFICATION,
                AIStatisticsStageStatus.FAILED,
            ),
            error_message=message,
        )
        return self._snapshot

    def cancel_page_classification(self) -> AIStatisticsSnapshot:
        self._snapshot = _replace_snapshot(
            self._snapshot,
            active_stage=None,
            stage_statuses=_set_status(
                self._snapshot.stage_statuses,
                AIStatisticsStage.PAGE_CLASSIFICATION,
                AIStatisticsStageStatus.WAITING,
            ),
            classification_progress_completed=0,
            classification_progress_total=0,
            error_message="",
        )
        return self._snapshot

    def run_page_classification(self) -> PageClassificationResult:
        """Synchronous compatibility entry point used by non-GUI callers."""

        self.begin_page_classification()
        try:
            result = self.classify_page_document(
                on_progress=self.update_page_classification_progress,
            )
        except Agent1Cancelled:
            self.cancel_page_classification()
            raise
        except Exception as exc:
            self.fail_page_classification(str(exc))
            raise
        self.complete_page_classification(result)
        return result

    def update_page_classification(
        self,
        page_number: int,
        page_type: str,
    ) -> AIStatisticsSnapshot:
        result = self._snapshot.page_classification
        if result is None:
            raise AIStatisticsWorkflowError("No page classification result.")
        matched = False
        changed = False
        pages = []
        for page in result.pages:
            if page.page_number != page_number:
                pages.append(page)
                continue
            matched = True
            changed = page.page_type != page_type
            pages.append(
                type(page)(
                    page_number=page.page_number,
                    page_type=page_type,
                    purpose=page.purpose,
                    source=page.source,
                    state=RecognitionState.USER_CONFIRMED,
                )
            )
        if not matched:
            raise AIStatisticsWorkflowError(
                f"Unknown PDF page number: {page_number}"
            )
        if self._snapshot.overall_site_retry_pending:
            self._invalidate_agent2_and_downstream(preserved_overall=tuple(
                item for item in self._snapshot.overall_site_extractions
                if not changed or item.page_number != page_number
            ))
        elif self._agent2_and_downstream_have_progress():
            self._invalidate_agent2_and_downstream()
        statuses = self._snapshot.stage_statuses
        stage = AIStatisticsStage.PAGE_CLASSIFICATION
        if self.status_for(stage) == AIStatisticsStageStatus.CONFIRMED:
            statuses = _set_status(statuses, stage, AIStatisticsStageStatus.NEEDS_CONFIRM)
        self._snapshot = _replace_snapshot(
            self._snapshot,
            stage_statuses=statuses,
            page_classification=PageClassificationResult(
                pages=tuple(pages),
                thumbnails=result.thumbnails,
                page_images=result.page_images,
            ),
        )
        self.start_background_preprocessing()
        return self._snapshot

    def start_background_preprocessing(self):
        if not self._auto_warm_element_runtime or self._element_process_runner is None:
            return
        snapshot = self._snapshot
        if snapshot.pdf_path is None or snapshot.page_classification is None:
            return
        if self._preprocessor is None:
            self._preprocessor = BackgroundPreprocessor()
        # Prioritize Node/Tracker/Box evidence while the user reviews Agent1/2.
        pages = sorted(((p.page_number, p.page_type) for p in snapshot.page_classification.pages
                        if p.page_type in {"Array Layout", "Overall Layout"}),
                       key=lambda p: (p[1] != "Array Layout", p[0]))
        self._preprocessor.start(snapshot.pdf_path, pages, snapshot.drawing_context.project_type)

    def stop_background_work(self, *, clear=False):
        if self._preprocessor is not None:
            if clear:
                self._preprocessor.close()
                self._preprocessor = None
            else:
                self._preprocessor.stop()

    def cancel_provider_execution(self):
        for task in (self._classification_task, self._overall_task):
            if task is not None:
                task.cancel()
        self.cancel_element_execution()
        self.stop_background_work()

    def begin_overall_site_recognition(self) -> AIStatisticsSnapshot:
        snapshot = self._snapshot
        if snapshot.page_classification is None:
            raise AIStatisticsWorkflowError(
                "Page Classification must finish before Agent2."
            )
        if snapshot.selected_stage != AIStatisticsStage.INFO_RECOGNITION:
            raise AIStatisticsWorkflowError(
                "Agent2 can only run from Information Recognition."
            )
        if self.status_for(AIStatisticsStage.INFO_RECOGNITION) not in (
            _RERUNNABLE_AGENT2_STATUSES
        ):
            raise AIStatisticsWorkflowError(
                "Information Recognition has already started or finished."
            )
        if self._agent3_and_downstream_have_progress():
            self._invalidate_agent3_and_downstream()
            snapshot = self._snapshot
        overall_page_numbers = (
            snapshot.page_classification.available_page_numbers_for_type(
                DrawingPageType.OVERALL_LAYOUT.value
            )
        )
        if not overall_page_numbers:
            raise AIStatisticsWorkflowError(
                "No reviewed Overall Layout page is available."
            )
        self._overall_use_retry_strategy = self.is_overall_site_retry_run()
        self._snapshot = _replace_snapshot(
            snapshot,
            active_stage=AIStatisticsStage.INFO_RECOGNITION,
            stage_statuses=_set_status(
                snapshot.stage_statuses,
                AIStatisticsStage.INFO_RECOGNITION,
                AIStatisticsStageStatus.RUNNING,
            ),
            error_message="",
            information_progress_completed=0,
            overall_site_extractions=(
                snapshot.overall_site_extractions if snapshot.overall_site_retry_pending else ()
            ),
            information_progress_total=len(self._pending_overall_pages(overall_page_numbers)) * 2,
        )
        return self._snapshot

    def _pending_overall_pages(self, page_numbers):
        snapshot = self._snapshot
        if not snapshot.overall_site_retry_pending:
            return tuple(page_numbers)
        successful = {
            item.page_number for item in snapshot.overall_site_extractions
            if not _overall_page_failed(item)
        }
        return tuple(number for number in page_numbers if number not in successful)

    def recognize_overall_site_pages(
        self,
        *,
        on_progress=None,
        is_cancelled=None,
        on_partial=None,
        on_image=None,
    ) -> tuple[OverallSiteExtraction, ...]:
        snapshot = self._snapshot
        if self.status_for(
            AIStatisticsStage.INFO_RECOGNITION
        ) != AIStatisticsStageStatus.RUNNING:
            raise AIStatisticsWorkflowError("Agent2 has not been started.")
        assert snapshot.page_classification is not None
        overall_page_numbers = tuple(
            sorted(
                snapshot.page_classification.page_numbers_for_type(
                    DrawingPageType.OVERALL_LAYOUT.value
                )
            )
        )
        page_numbers = self._pending_overall_pages(overall_page_numbers)
        retry_pending = snapshot.overall_site_retry_pending
        page_images = snapshot.page_classification.page_images

        def finish(results):
            if not retry_pending:
                return results
            by_page = {
                item.page_number: item for item in snapshot.overall_site_extractions
                if not _overall_page_failed(item)
            }
            by_page.update((item.page_number, item) for item in results)
            merged = tuple(by_page[number] for number in overall_page_numbers if number in by_page)
            if any(_overall_page_failed(item) for item in merged):
                return merged
            cached = page_images.cached_items(set(by_page)) if isinstance(page_images, LazyPageImages) else page_images
            return _consolidate_duplicate_overall_pages(merged, page_images=cached)

        if not page_numbers:
            return finish(())
        if self._isolate_overall:
            from .provider_processes import recognize_overall
            recognizer = self._configure_overall_site_recognizer(retry=self._overall_use_retry_strategy)
            images = page_images
            cached = images.cached_items(set(page_numbers)) if isinstance(images, LazyPageImages) else {
                n: images[n] for n in page_numbers if n in images}
            directory = self._preprocessor.directory if self._preprocessor else ""
            def event(kind, *args):
                if kind == "progress" and on_progress:
                    on_progress(*args)
                elif kind == "partial" and on_partial:
                    on_partial(args[0])
                elif kind == "image":
                    if isinstance(images, LazyPageImages):
                        images.cache_page(*args)
                    if on_image is not None:
                        on_image()
            task = self._overall_task = ProcessTask()
            try:
                results, rendered = task.run(recognize_overall,
                    (str(snapshot.pdf_path), page_numbers, cached, directory, recognizer.config, not retry_pending),
                    on_event=event, is_cancelled=is_cancelled)
                if isinstance(images, LazyPageImages):
                    for number, image in rendered.items():
                        images.cache_page(number, image)
                return finish(results)
            except TaskCancelled as exc:
                raise Agent2Cancelled("Information recognition was cancelled.") from exc
            except RemoteTaskError as exc:
                logger.error("Agent2 worker failed: %s", exc)
                raise Agent2OverallSiteError(exc.message) from exc
            finally:
                self._overall_task = None
        images = self._materialize_overall_page_images(
            snapshot,
            page_numbers,
            is_cancelled=is_cancelled,
            on_image=on_image,
        )
        recognizer = self._configure_overall_site_recognizer(
            retry=self._overall_use_retry_strategy,
        )
        kwargs = {}
        if on_progress is not None or is_cancelled is not None:
            kwargs.update(on_progress=on_progress, is_cancelled=is_cancelled)
        if isinstance(recognizer, Agent2OverallSiteRecognizer):
            if on_partial is not None:
                kwargs["on_partial"] = on_partial
            if retry_pending:
                kwargs["consolidate"] = False
        return finish(recognizer.recognize_pages(images, **kwargs))

    def update_information_recognition_progress(
        self,
        completed: int,
        total: int,
    ) -> AIStatisticsSnapshot:
        if self.status_for(
            AIStatisticsStage.INFO_RECOGNITION
        ) != AIStatisticsStageStatus.RUNNING:
            return self._snapshot
        self._snapshot = _replace_snapshot(
            self._snapshot,
            information_progress_completed=max(
                0,
                min(completed, total),
            ),
            information_progress_total=max(0, total),
        )
        return self._snapshot

    def complete_overall_site_recognition(
        self,
        results: tuple[OverallSiteExtraction, ...],
    ) -> AIStatisticsSnapshot:
        if not results:
            raise AIStatisticsWorkflowError(
                "Agent2 returned no overall-site extraction."
            )
        failed = tuple(item for item in results if _overall_page_failed(item))
        if failed:
            self.update_overall_partial(results)
            raise Agent2OverallSiteError("\n".join(
                warning for item in failed for warning in item.warnings
            ))
        try:
            adapted = Agent2ElementContract.from_overall_site(results)
        except (AttributeError, TypeError, ValueError):
            tracker_definitions: tuple[TrackerDefinition, ...] = ()
        else:
            tracker_definitions = adapted.tracker_definitions
        self._tracker_definitions = tracker_definitions
        self._agent2_inv_names = inv_names_from_overall_site(results)
        self._agent2_inv_string_counts = inv_string_counts_from_overall_site(
            results
        )
        statuses = _set_status(
            self._snapshot.stage_statuses,
            AIStatisticsStage.INFO_RECOGNITION,
            AIStatisticsStageStatus.NEEDS_CONFIRM,
        )
        statuses = _set_status(
            statuses,
            AIStatisticsStage.ELEMENT_RECOGNITION,
            AIStatisticsStageStatus.WAITING,
        )
        statuses = _set_status(
            statuses,
            AIStatisticsStage.VALIDATION,
            AIStatisticsStageStatus.WAITING,
        )
        self._snapshot = _replace_snapshot(
            self._snapshot,
            furthest_stage=_max_stage(
                self._snapshot.furthest_stage,
                AIStatisticsStage.INFO_RECOGNITION,
            ),
            stage_statuses=statuses,
            overall_site_extractions=results,
            overall_site_retry_pending=False,
            tracker_totals=_tracker_totals_for_definitions(tracker_definitions),
            element_recognition_result=None,
            reviewed_tree=None,
            validation_report=None,
            information_progress_completed=(
                self._snapshot.information_progress_total
            ),
            error_message="",
        )
        return self._snapshot

    def update_overall_site_orientation(self, orientation: str | None) -> AIStatisticsSnapshot:
        """Save the user's direction even while Agent2 has no extraction yet."""
        if orientation is not None and orientation not in _OVERALL_SITE_PANEL_ORIENTATIONS:
            raise AIStatisticsWorkflowError("A valid Agent2 connection orientation is required.")
        self._default_panel_orientation = (
            _OVERALL_SITE_PANEL_ORIENTATIONS[orientation]
            if orientation is not None else PanelOrientation.UNKNOWN
        )
        if orientation != self._snapshot.overall_site_orientation:
            self._snapshot = _replace_snapshot(
                self._snapshot,
                overall_site_orientation=orientation,
                element_recognition_result=self._remember_applied_agent2_inputs(),
                validation_report=None,
                stage_statuses=self._overall_site_edit_statuses(),
            )
        return self._snapshot

    def _publish_prepared_inv_names(self, prepared):
        # Prepared under the workspace write lock; no rendering or geometry rebuild.
        self._agent2_inv_names = prepared["expected_names"]
        self._agent2_inv_string_counts = prepared["expected_counts"]
        self._inv_recognition_settings = prepared["settings"]
        result = prepared["result"]
        self._snapshot = _replace_snapshot(self._snapshot,
            overall_site_extractions=prepared["extractions"],
            element_recognition_result=result, reviewed_tree=result.reviewed_tree,
            validation_report=None, stage_statuses=self._overall_site_edit_statuses())
        return self._snapshot

    def update_overall_site_review(
        self,
        results: tuple[OverallSiteExtraction, ...],
        orientation: str | None,
    ) -> AIStatisticsSnapshot:
        """Save Agent2 edits, including drafts without a selected orientation."""

        panel_orientation = _OVERALL_SITE_PANEL_ORIENTATIONS.get(orientation)
        if orientation is not None and panel_orientation is None:
            raise AIStatisticsWorkflowError(
                "A valid Agent2 connection orientation is required."
            )
        if not results:
            raise AIStatisticsWorkflowError(
                "Agent2 review must contain at least one extraction."
            )
        self._default_panel_orientation = panel_orientation or PanelOrientation.UNKNOWN
        if (
            results == self._snapshot.overall_site_extractions
            and orientation == self._snapshot.overall_site_orientation
        ):
            return self._snapshot
        element_result = self._remember_applied_agent2_inputs()
        inv_names = inv_names_from_overall_site(results)
        names_changed = inv_names != self._agent2_inv_names
        self._agent2_inv_names = inv_names
        if element_result is not None and names_changed:
            # Keep applied inputs for the page rematch on confirmation.
            element_result = self._refresh_inv_name_matches(element_result)
        self._agent2_inv_string_counts = inv_string_counts_from_overall_site(
            results
        )
        try:
            definitions = Agent2ElementContract.from_overall_site(results).tracker_definitions
        except ValueError:
            # Keep the last usable definitions while the table is being edited.
            # Confirm validates the completed table.
            definitions = self._tracker_definitions
        tracker_changed = definitions != self._tracker_definitions
        tracker_totals = self._snapshot.tracker_totals
        if tracker_changed:
            self._tracker_definitions = definitions
            tracker_totals = _tracker_totals_for_definitions(definitions)
        self._snapshot = _replace_snapshot(
            self._snapshot,
            overall_site_extractions=results,
            overall_site_orientation=orientation,
            element_recognition_result=element_result,
            tracker_totals=tracker_totals,
            validation_report=None,
            stage_statuses=self._overall_site_edit_statuses(),
        )
        return self._snapshot

    def _overall_site_edit_statuses(self):
        statuses = self._snapshot.stage_statuses
        # Preserve the Agent3 draft, but require review before validating it
        # against the changed Agent2 inputs.
        for stage in (AIStatisticsStage.INFO_RECOGNITION, AIStatisticsStage.ELEMENT_RECOGNITION):
            if self.status_for(stage) == AIStatisticsStageStatus.CONFIRMED:
                statuses = _set_status(statuses, stage, AIStatisticsStageStatus.NEEDS_CONFIRM)
        return _set_status(statuses, AIStatisticsStage.VALIDATION, AIStatisticsStageStatus.WAITING)

    def _apply_confirmed_agent2_inputs(self) -> AIStatisticsSnapshot:
        snapshot = self._snapshot
        definitions = self._tracker_definitions
        if snapshot.overall_site_extractions:
            try:
                contract = Agent2ElementContract.from_overall_site(snapshot.overall_site_extractions)
            except ValueError as exc:
                if definitions:
                    raise AIStatisticsWorkflowError(str(exc)) from exc
            else:
                definitions = contract.tracker_definitions

        definitions_changed = definitions != self._tracker_definitions
        changes = {}
        if definitions_changed:
            changes["tracker_totals"] = _tracker_totals_for_definitions(definitions)
        result = snapshot.element_recognition_result
        if result is not None:
            edited = self.status_for(AIStatisticsStage.INFO_RECOGNITION) != AIStatisticsStageStatus.CONFIRMED
            applied_definitions = result.raw.get("agent2_tracker_definitions")
            if applied_definitions is None:
                # Older drafts may already contain edits without an applied-input record.
                tracker_changed = edited or definitions_changed
            else:
                # Overall counts feed Agent4. Agent3 uses the type, width and module label.
                tracker_changed = tuple(
                    (item.code, item.strings_per_tracker, item.panel_label) for item in definitions
                ) != tuple(
                    (item["code"], item["strings_per_tracker"], item.get("panel_label", ""))
                    for item in applied_definitions
                )
            applied_names = result.raw.get("agent2_inv_names")
            names_changed = edited if applied_names is None else tuple(applied_names) != self.agent2_inv_names
            if names_changed:
                result = redetermine_page_inv_names(result, self.agent2_inv_names)
            direction = snapshot.overall_site_orientation
            direction_changed = (
                result.raw.get("agent2_panel_orientation", direction) != direction
                or (edited and "agent2_panel_orientation" not in result.raw)
            )
            if tracker_changed or direction_changed:
                result = recalculate_agent2_geometry(
                    result, definitions, self._default_panel_orientation,
                    rebuild_trackers=tracker_changed,
                )
            if tracker_changed or names_changed or direction_changed:
                result = self._refresh_element_review_metadata(
                    self._record_agent2_inputs(result, definitions)
                )
                changes.update(
                    element_recognition_result=result,
                    reviewed_tree=result.reviewed_tree,
                    validation_report=None,
                    stage_statuses=self._overall_site_edit_statuses(),
                )
        if changes:
            self._snapshot = _replace_snapshot(snapshot, **changes)
        self._tracker_definitions = definitions
        return self._snapshot

    def _remember_applied_agent2_inputs(self) -> ElementRecognitionResult | None:
        result = self._snapshot.element_recognition_result
        if result is None or self.status_for(AIStatisticsStage.INFO_RECOGNITION) != AIStatisticsStageStatus.CONFIRMED:
            return result
        # Before editing an older result, capture the confirmed inputs still in use.
        missing = {
            key: value for key, value in self._agent2_inputs(self._tracker_definitions).items()
            if key not in result.raw
        }
        return replace(result, raw={**result.raw, **missing}) if missing else result

    def _agent2_inputs(self, definitions: tuple[TrackerDefinition, ...]) -> dict[str, object]:
        return {
            "agent2_inv_names": list(self.agent2_inv_names),
            "agent2_panel_orientation": self._snapshot.overall_site_orientation,
            "agent2_tracker_definitions": [asdict(item) for item in definitions],
        }

    def _record_agent2_inputs(
        self, result: ElementRecognitionResult, definitions: tuple[TrackerDefinition, ...],
    ) -> ElementRecognitionResult:
        return replace(result, raw={**result.raw, **self._agent2_inputs(definitions)})

    def fail_overall_site_recognition(self, message: str) -> AIStatisticsSnapshot:
        self._snapshot = _replace_snapshot(
            self._snapshot,
            stage_statuses=_set_status(
                self._snapshot.stage_statuses,
                AIStatisticsStage.INFO_RECOGNITION,
                AIStatisticsStageStatus.FAILED,
            ),
            error_message=message,
            overall_site_retry_pending=True,
        )
        return self._snapshot

    def cancel_overall_site_recognition(self) -> AIStatisticsSnapshot:
        self._snapshot = _replace_snapshot(
            self._snapshot,
            active_stage=AIStatisticsStage.INFO_RECOGNITION,
            stage_statuses=_set_status(
                self._snapshot.stage_statuses,
                AIStatisticsStage.INFO_RECOGNITION,
                AIStatisticsStageStatus.WAITING,
            ),
            error_message="",
            information_progress_completed=0,
            information_progress_total=0,
            overall_site_retry_pending=bool(self._snapshot.overall_site_extractions),
        )
        return self._snapshot

    def run_overall_site_recognition(
        self,
    ) -> tuple[OverallSiteExtraction, ...]:
        """Synchronous Agent2 entry point for service and test callers."""

        self.begin_overall_site_recognition()
        try:
            results = self.recognize_overall_site_pages(on_partial=self.update_overall_partial)
            self.complete_overall_site_recognition(results)
        except Exception as exc:
            self.fail_overall_site_recognition(str(exc))
            raise
        return results

    def confirm_current_stage(self, *, defer_validation=False) -> AIStatisticsSnapshot:
        snapshot = self._snapshot
        stage = snapshot.selected_stage
        if stage == AIStatisticsStage.ELEMENT_RECOGNITION:
            self.require_consistent_row_polarity()
        if stage == AIStatisticsStage.INFO_RECOGNITION:
            self.require_panel_orientation()
        if stage == AIStatisticsStage.VALIDATION:
            return snapshot
        if not self.is_confirm_enabled(stage):
            raise AIStatisticsWorkflowError(
                f"Stage cannot be confirmed yet: {stage.name}"
            )
        if stage == AIStatisticsStage.INFO_RECOGNITION:
            snapshot = self._apply_confirmed_agent2_inputs()
        if (
            stage == AIStatisticsStage.PAGE_CLASSIFICATION
            and self.status_for(stage) != AIStatisticsStageStatus.CONFIRMED
            and self._agent2_and_downstream_have_progress()
            and not snapshot.drawing_context_requires_review
            and not snapshot.overall_site_retry_pending
        ):
            self._invalidate_agent2_and_downstream()
            snapshot = self._snapshot
        next_stage = stage.next()
        if next_stage is None:
            return snapshot

        furthest = _max_stage(snapshot.furthest_stage, next_stage)
        statuses = _set_status(
            snapshot.stage_statuses,
            stage,
            AIStatisticsStageStatus.CONFIRMED,
        )
        changes: dict[str, object] = {
            "selected_stage": next_stage,
            "active_stage": next_stage,
            "furthest_stage": furthest,
            "stage_statuses": statuses,
        }
        if self.requires_validation_on_confirm():
            if snapshot.drawing_context_requires_review:
                expected_type = "LYNX" if snapshot.drawing_context.project_type == "LYNX Plus Cluster" else "IBEX"
                if snapshot.reviewed_tree is None or snapshot.reviewed_tree.project_type != expected_type:
                    raise AIStatisticsWorkflowError("Preserved Agent3 results do not match the corrected Project Type; rerun Agent3")
                if not all(s == AIStatisticsStageStatus.CONFIRMED for s in statuses[:3]):
                    raise AIStatisticsWorkflowError("Review all preserved stages after correcting project context")
                changes["drawing_context_requires_review"] = False
            reviewed_tree = snapshot.reviewed_tree
            if reviewed_tree is None:
                raise AIStatisticsWorkflowError(
                    "Agent4 requires a reviewed Agent3 structure."
                )
            totals_payload = _build_agent4_totals_payload(snapshot)
            if defer_validation:
                changes["stage_statuses"] = _set_status(statuses, AIStatisticsStage.VALIDATION,
                                                        AIStatisticsStageStatus.RUNNING)
                self._snapshot = _replace_snapshot(snapshot, **changes)
                return self._snapshot
            report = self._validation_service.validate(
                totals_payload,
                _agent4_structure_payload(
                    snapshot.element_recognition_result,
                    reviewed_tree,
                ),
            )
            changes.update(
                {
                    "stage_statuses": _set_status(
                        statuses,
                        AIStatisticsStage.VALIDATION,
                        AIStatisticsStageStatus.RESULT_READY,
                    ),
                    "tracker_totals": report.tracker_totals,
                    "reviewed_tree": report.reviewed_tree,
                    "validation_report": report,
                }
            )
        self._snapshot = _replace_snapshot(snapshot, **changes)
        return self._snapshot

    def requires_validation_on_confirm(self) -> bool:
        """Start Agent4 when Agent3 changed or has no report to return to."""
        stage = AIStatisticsStage.ELEMENT_RECOGNITION
        return self._snapshot.selected_stage == stage and (
            self.status_for(stage) != AIStatisticsStageStatus.CONFIRMED
            or self._snapshot.validation_report is None
        )

    def validation_payload(self):
        snapshot = self._snapshot
        return (_build_agent4_totals_payload(snapshot),
                _agent4_structure_payload(snapshot.element_recognition_result, snapshot.reviewed_tree))

    def complete_validation(self, report):
        if self.status_for(AIStatisticsStage.VALIDATION) != AIStatisticsStageStatus.RUNNING:
            return self._snapshot
        self._snapshot = _replace_snapshot(self._snapshot,
            stage_statuses=_set_status(self._snapshot.stage_statuses, AIStatisticsStage.VALIDATION,
                                      AIStatisticsStageStatus.RESULT_READY),
            tracker_totals=report.tracker_totals, reviewed_tree=report.reviewed_tree, validation_report=report)
        return self._snapshot

    def retry_validation(self):
        stage = AIStatisticsStage.VALIDATION
        if (self.status_for(AIStatisticsStage.ELEMENT_RECOGNITION) != AIStatisticsStageStatus.CONFIRMED
                or self.status_for(stage) not in {AIStatisticsStageStatus.FAILED, AIStatisticsStageStatus.WAITING}):
            raise AIStatisticsWorkflowError("Only failed or cancelled Agent4 validation can be retried.")
        payload = self.validation_payload()
        self._snapshot = _replace_snapshot(
            self._snapshot,
            selected_stage=stage,
            active_stage=stage,
            stage_statuses=_set_status(self._snapshot.stage_statuses, stage, AIStatisticsStageStatus.RUNNING),
            error_message=None,
        )
        return payload

    def fail_validation(self, message):
        if self.status_for(AIStatisticsStage.VALIDATION) != AIStatisticsStageStatus.RUNNING:
            return self._snapshot
        self._snapshot = _replace_snapshot(self._snapshot,
            stage_statuses=_set_status(self._snapshot.stage_statuses, AIStatisticsStage.VALIDATION,
                                      AIStatisticsStageStatus.FAILED), error_message=message)
        return self._snapshot

    def cancel_validation(self):
        if self.status_for(AIStatisticsStage.VALIDATION) == AIStatisticsStageStatus.RUNNING:
            self._snapshot = _replace_snapshot(self._snapshot,
                stage_statuses=_set_status(self._snapshot.stage_statuses, AIStatisticsStage.VALIDATION,
                                          AIStatisticsStageStatus.WAITING))
        return self._snapshot

    def begin_element_recognition(self) -> AIStatisticsSnapshot:
        self._element_partial_started = False
        self.require_panel_orientation()
        if self._snapshot.selected_stage != AIStatisticsStage.ELEMENT_RECOGNITION:
            raise AIStatisticsWorkflowError(
                "Agent3 can only run from Element Recognition."
            )
        if self.status_for(AIStatisticsStage.ELEMENT_RECOGNITION) not in {
            AIStatisticsStageStatus.WAITING,
            AIStatisticsStageStatus.FAILED,
            AIStatisticsStageStatus.RESULT_READY,
            AIStatisticsStageStatus.NEEDS_CONFIRM,
            AIStatisticsStageStatus.CONFIRMED,
        }:
            raise AIStatisticsWorkflowError("Element Recognition is already running.")
        page_count = len(self._require_element_request_possible())
        lynx_mode = self._snapshot.drawing_context.project_type in {"LYNX", "LYNX Plus Cluster"}
        step_keys = AGENT3_PROGRESS_STEP_ORDER
        if lynx_mode:
            step_keys = (*step_keys, *AGENT3_LYNX_EVIDENCE_STEPS, "lynx_geometry")
        # A production run owns a fresh killable process. Injected recognizers
        # keep the legacy optional in-process warmup behavior.
        if self._element_process_runner is not None:
            self._element_process_runner.reset()
        else:
            self._start_element_warmup(page_count)
            if not callable(getattr(self._element_recognizer, "recognize_stream", None)):
                step_keys = ()
        # A rerun replaces the structure a previous Agent4 report validated,
        # so that report must not survive the new run.
        statuses = _set_status(
            self._snapshot.stage_statuses,
            AIStatisticsStage.ELEMENT_RECOGNITION,
            AIStatisticsStageStatus.RUNNING,
        )
        statuses = _set_status(
            statuses,
            AIStatisticsStage.VALIDATION,
            AIStatisticsStageStatus.WAITING,
        )
        self._snapshot = _replace_snapshot(
            self._snapshot,
            active_stage=AIStatisticsStage.ELEMENT_RECOGNITION,
            stage_statuses=statuses,
            validation_report=None,
            element_progress_completed=0,
            element_progress_total=page_count * (6 if lynx_mode else 5),
            element_progress_steps=tuple(
                AIStatisticsProgressStep(
                    key=key,
                    total=1 if key == "finalizing" else page_count,
                )
                for key in step_keys
            ),
            element_progress_current_step="",
            element_progress_page_number=None,
            element_progress_detail="",
            element_progress_active_tasks=(),
            error_message="",
        )
        return self._snapshot

    def recognize_element_pages(
        self,
        *,
        on_progress=None,
        on_step=None,
        is_cancelled=None,
        admission=None,
        on_partial=None,
    ) -> ElementRecognitionResult:
        self.require_panel_orientation()
        if self.status_for(AIStatisticsStage.ELEMENT_RECOGNITION) != AIStatisticsStageStatus.RUNNING:
            raise AIStatisticsWorkflowError("Agent3 has not been started.")
        request = self._build_element_request(materialize_images=False)
        logger.info(
            "agent3.request pages=%s",
            [page.page_number for page in request.pages],
        )
        if self._element_process_runner is not None:
            self.stop_background_work()
            if self._preprocessor is not None:
                request = replace(request, preprocess_dir=self._preprocessor.directory)
            snapshot = self._snapshot
            if snapshot.pdf_path is None or snapshot.page_classification is None:
                raise AIStatisticsWorkflowError(
                    "Agent3 rendering requires the source PDF."
                )
            page_numbers = {page.page_number for page in request.pages}
            images = snapshot.page_classification.page_images
            if isinstance(images, LazyPageImages):
                cached_images = images.cached_items(page_numbers)
            else:
                cached_images = {
                    page_number: images[page_number]
                    for page_number in page_numbers
                    if page_number in images
                }
            result, rendered_images = self._element_process_runner.run(
                request,
                snapshot.pdf_path,
                cached_images,
                on_progress=on_progress,
                on_step=on_step,
                is_cancelled=is_cancelled,
                admission=admission,
                on_partial=on_partial,
                on_image=lambda number, image: images.cache_page(number, image) if isinstance(images, LazyPageImages)
                    else images.__setitem__(number, image) if isinstance(images, MutableMapping) else None,
            )
            if isinstance(images, LazyPageImages):
                for page_number, image in rendered_images.items():
                    images.cache_page(page_number, image)
            elif isinstance(images, MutableMapping):
                images.update(rendered_images)
            return result

        recognizer = self._ensure_element_recognizer()
        recognize_stream = getattr(recognizer, "recognize_stream", None)
        if callable(recognize_stream):
            options = {"on_partial": on_partial} if on_partial is not None and isinstance(recognizer, Agent3ElementRecognizer) else {}
            return recognize_stream(
                request,
                self._iter_element_page_inputs(
                    tuple(page.page_number for page in request.pages),
                    on_step=on_step,
                    is_cancelled=is_cancelled,
                ),
                on_progress=on_progress,
                on_step=on_step,
                is_cancelled=is_cancelled,
                **options,
            )
        # Compatibility for injected recognizers that only implement the old
        # eager API (primarily application tests and third-party integrations).
        request = self._build_element_request()
        return recognizer.recognize(
            request,
            on_progress=on_progress,
            is_cancelled=is_cancelled,
        )

    def cancel_element_execution(self) -> None:
        """Immediately terminate the production Agent3 process, if active."""

        if self._element_process_runner is not None:
            self._element_process_runner.cancel()

    def _iter_element_page_inputs(
        self,
        page_numbers: tuple[int, ...],
        *,
        on_step=None,
        is_cancelled=None,
    ) -> Iterator[ArrayLayoutPageInput]:
        """Yield selected Agent3 pages as soon as parallel renders finish."""

        _render_config = RenderConfig.from_env()
        snapshot = self._snapshot
        result = snapshot.page_classification
        if result is None or snapshot.pdf_path is None:
            raise AIStatisticsWorkflowError("Agent3 rendering requires the source PDF.")
        images = result.page_images
        render_processes = DrawingClassificationConfig.from_env().render_processes
        if render_processes <= 0:
            raise AIStatisticsWorkflowError("AGENT1_RENDER_PROCESSES must be positive.")

        cached: list[ArrayLayoutPageInput] = []
        missing: list[int] = []
        for page_number in page_numbers:
            image = _cached_mapping_image(images, page_number)
            if image is None:
                missing.append(page_number)
                continue
            display_image = encode_agent3_page_png(
                image,
                max_side=_render_config.agent3_render_max_side,
            )
            if isinstance(images, LazyPageImages):
                images.cache_page(page_number, display_image)
            elif isinstance(images, MutableMapping):
                images[page_number] = display_image
            cached.append(ArrayLayoutPageInput(page_number, display_image))

        for page in cached:
            if is_cancelled is not None and is_cancelled():
                raise Agent3Cancelled("Element recognition was cancelled.")
            if on_step is not None:
                on_step(
                    Agent3ProgressUpdate(
                        "rendering",
                        "running",
                        page.page_number,
                        "cached",
                        f"agent3-render-{page.page_number}",
                    )
                )
                on_step(
                    Agent3ProgressUpdate(
                        "rendering",
                        "completed",
                        page.page_number,
                        "cached",
                        f"agent3-render-{page.page_number}",
                    )
                )
            yield page
        if not missing:
            return

        if render_processes == 1:
            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="agent3-render")
            futures = {
                executor.submit(
                    render_high_resolution_page,
                    snapshot.pdf_path,
                    page_number - 1,
                    width=_render_config.agent3_render_max_side,
                    height=_render_config.agent3_render_max_side,
                ): page_number
                for page_number in missing
            }
        else:
            executor = ProcessPoolExecutor(
                max_workers=render_processes,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=initialize_pdf_render_worker,
                initargs=(str(snapshot.pdf_path),),
            )
            futures = {
                executor.submit(
                    render_high_resolution_page_worker,
                    page_number - 1,
                    _render_config.agent3_render_max_side,
                    _render_config.agent3_render_max_side,
                ): page_number
                for page_number in missing
            }
        if on_step is not None:
            for page_number in missing:
                on_step(
                    Agent3ProgressUpdate(
                        "rendering",
                        "running",
                        page_number,
                        worker_name=f"agent3-render-{page_number}",
                    )
                )
        try:
            for future in as_completed(futures):
                if is_cancelled is not None and is_cancelled():
                    raise Agent3Cancelled("Element recognition was cancelled.")
                page_number = futures[future]
                try:
                    rendered = future.result()
                except Exception as exc:
                    if on_step is not None:
                        on_step(
                            Agent3ProgressUpdate(
                                "rendering",
                                "failed",
                                page_number,
                                str(exc),
                                f"agent3-render-{page_number}",
                            )
                        )
                    raise
                image = rendered[1] if isinstance(rendered, tuple) else rendered
                display_image = encode_agent3_page_png(
                    image,
                    max_side=_render_config.agent3_render_max_side,
                )
                if isinstance(images, LazyPageImages):
                    images.cache_page(page_number, display_image)
                logger.info(
                    "agent3.render page=%d max_side=%d bytes=%d",
                    page_number,
                    _render_config.agent3_render_max_side,
                    len(display_image),
                )
                if on_step is not None:
                    on_step(
                        Agent3ProgressUpdate(
                            "rendering",
                            "completed",
                            page_number,
                            worker_name=f"agent3-render-{page_number}",
                        )
                    )
                yield ArrayLayoutPageInput(page_number, display_image)
        finally:
            for future in futures:
                future.cancel()
            executor.shutdown(wait=True, cancel_futures=True)

    def _agent2_and_downstream_have_progress(self) -> bool:
        snapshot = self._snapshot
        if snapshot.overall_site_extractions:
            return True
        info_status = self.status_for(AIStatisticsStage.INFO_RECOGNITION)
        if info_status not in {
            AIStatisticsStageStatus.WAITING,
            AIStatisticsStageStatus.RUNNING,
        }:
            return True
        if snapshot.element_recognition_result is not None:
            return True
        if snapshot.reviewed_tree is not None:
            return True
        if snapshot.validation_report is not None:
            return True
        return False

    def _invalidate_agent2_and_downstream(self, *, preserved_overall=None) -> None:
        """Drop Agent2+ results after Agent1 input changes."""

        self._agent2_inv_names = ()
        self._agent2_inv_string_counts = ()
        self._tracker_definitions = ()
        snapshot = self._snapshot
        self._default_panel_orientation = _OVERALL_SITE_PANEL_ORIENTATIONS.get(
            snapshot.overall_site_orientation, PanelOrientation.UNKNOWN
        )
        statuses = snapshot.stage_statuses
        for downstream_stage in (
            AIStatisticsStage.INFO_RECOGNITION,
            AIStatisticsStage.ELEMENT_RECOGNITION,
            AIStatisticsStage.VALIDATION,
        ):
            statuses = _set_status(
                statuses,
                downstream_stage,
                AIStatisticsStageStatus.WAITING,
            )
        furthest = snapshot.furthest_stage
        if (
            furthest is not None
            and furthest.index > AIStatisticsStage.INFO_RECOGNITION.index
        ):
            furthest = AIStatisticsStage.INFO_RECOGNITION
        self._snapshot = _replace_snapshot(
            snapshot,
            furthest_stage=furthest,
            stage_statuses=statuses,
            overall_site_extractions=preserved_overall or (),
            overall_site_retry_pending=preserved_overall is not None,
            tracker_totals=(),
            element_recognition_result=None,
            reviewed_tree=None,
            validation_report=None,
            information_progress_completed=0,
            information_progress_total=0,
            element_progress_completed=0,
            element_progress_total=0,
            element_progress_steps=(),
            element_progress_current_step="",
            element_progress_page_number=None,
            element_progress_detail="",
            element_progress_active_tasks=(),
            error_message="",
        )

    def _agent3_and_downstream_have_progress(self) -> bool:
        snapshot = self._snapshot
        if snapshot.element_recognition_result is not None:
            return True
        if snapshot.reviewed_tree is not None:
            return True
        if snapshot.validation_report is not None:
            return True
        element_status = self.status_for(AIStatisticsStage.ELEMENT_RECOGNITION)
        if element_status not in {
            AIStatisticsStageStatus.WAITING,
            AIStatisticsStageStatus.RUNNING,
        }:
            return True
        validation_status = self.status_for(AIStatisticsStage.VALIDATION)
        if validation_status not in {
            AIStatisticsStageStatus.WAITING,
            AIStatisticsStageStatus.RUNNING,
        }:
            return True
        return False

    def _invalidate_agent3_and_downstream(self) -> None:
        """Drop Agent3+ results when Agent2 is rerun."""

        snapshot = self._snapshot
        statuses = snapshot.stage_statuses
        for downstream_stage in (
            AIStatisticsStage.ELEMENT_RECOGNITION,
            AIStatisticsStage.VALIDATION,
        ):
            statuses = _set_status(
                statuses,
                downstream_stage,
                AIStatisticsStageStatus.WAITING,
            )
        furthest = snapshot.furthest_stage
        if (
            furthest is not None
            and furthest.index > AIStatisticsStage.ELEMENT_RECOGNITION.index
        ):
            furthest = AIStatisticsStage.ELEMENT_RECOGNITION
        self._snapshot = _replace_snapshot(
            snapshot,
            furthest_stage=furthest,
            stage_statuses=statuses,
            element_recognition_result=None,
            reviewed_tree=None,
            validation_report=None,
            element_progress_completed=0,
            element_progress_total=0,
            element_progress_steps=(),
            element_progress_current_step="",
            element_progress_page_number=None,
            element_progress_detail="",
            element_progress_active_tasks=(),
            error_message="",
        )

    def is_overall_site_retry_run(self) -> bool:
        """Whether the next Agent2 run should retry with MinerU table location."""

        if self._snapshot.selected_stage != AIStatisticsStage.INFO_RECOGNITION:
            return False
        if self._snapshot.overall_site_retry_pending or self._snapshot.overall_site_extractions:
            return True
        return self.status_for(AIStatisticsStage.INFO_RECOGNITION) in {
            AIStatisticsStageStatus.NEEDS_CONFIRM,
            AIStatisticsStageStatus.RESULT_READY,
            AIStatisticsStageStatus.CONFIRMED,
            AIStatisticsStageStatus.FAILED,
        }

    def _configure_overall_site_recognizer(
        self,
        *,
        retry: bool,
    ) -> Agent2OverallSiteRecognizer:
        """Create or reuse Agent2 and apply the table-location strategy."""

        recognizer = self._ensure_overall_site_recognizer()
        base = OverallSiteExtractionConfig.from_env()
        # The retry only switches the locator (YOLO -> MinerU). Vision stays
        # on OpenRouter.
        recognizer.config = (
            replace(base, strategy=STRATEGY_MINERU_GLM) if retry else base
        )
        return recognizer

    def _ensure_overall_site_recognizer(self) -> Agent2OverallSiteRecognizer:
        """Create the Agent2 recognizer once and reuse it across runs.

        Reusing one instance keeps the overall-schedule YOLO session warm
        instead of paying ONNX Runtime startup again after cancel/retry.
        """

        if self._overall_site_recognizer is None:
            self._overall_site_recognizer = Agent2OverallSiteRecognizer()
        return self._overall_site_recognizer

    def load_overall_preview_images(
        self, snapshot: AIStatisticsSnapshot, *, on_image, is_cancelled
    ) -> None:
        """Warm the same page cache Agent2 reads, outside the GUI thread."""

        classification = snapshot.page_classification
        if classification is None or not isinstance(classification.page_images, LazyPageImages):
            return
        numbers = classification.available_page_numbers_for_type(DrawingPageType.OVERALL_LAYOUT.value)
        self._materialize_overall_page_images(
            snapshot, tuple(sorted(numbers)), is_cancelled=is_cancelled, on_image=on_image
        )

    def _materialize_overall_page_images(
        self,
        snapshot: AIStatisticsSnapshot,
        page_numbers: tuple[int, ...],
        *,
        is_cancelled=None,
        on_image=None,
    ) -> dict[int, bytes]:
        """Load Overall Layout PNGs in a PDFium worker process.

        Agent2 shares the GUI process with Qt's PDF document. Opening the
        same file with pypdfium2 in that process can stall the first run
        until the user cancels. Worker processes isolate PDFium the same
        way Agent1/Agent3 already do.
        """

        result = snapshot.page_classification
        if result is None or snapshot.pdf_path is None:
            raise AIStatisticsWorkflowError(
                "Agent2 rendering requires the source PDF."
            )
        images = result.page_images
        materialized: dict[int, bytes] = {}
        missing: list[int] = []
        preprocessor = self._preprocessor if self._snapshot.pdf_path == snapshot.pdf_path else None
        directory = preprocessor.directory if preprocessor is not None else ""

        def publish(page_number: int, image: bytes) -> None:
            if isinstance(images, LazyPageImages):
                image = images.cache_page(page_number, image, replace_existing=False)
            elif isinstance(images, MutableMapping):
                images[page_number] = image
            materialized[page_number] = image
            if on_image is not None:
                on_image()

        for page_number in page_numbers:
            if is_cancelled is not None and is_cancelled():
                raise Agent2Cancelled("Information recognition was cancelled.")
            cached = _cached_mapping_image(images, page_number)
            if cached is not None:
                materialized[page_number] = cached
                continue
            prepared = read_prepared_overall_image(directory, page_number)
            if prepared is None:
                missing.append(page_number)
            else:
                publish(page_number, prepared)
        if not missing:
            return materialized

        render_processes = DrawingClassificationConfig.from_env().render_processes
        if render_processes <= 0:
            raise AIStatisticsWorkflowError(
                "AGENT1_RENDER_PROCESSES must be positive."
            )
        if isinstance(images, LazyPageImages):
            width, height = images.render_size
        else:
            render_config = RenderConfig.from_env()
            width, height = render_config.render_page_width, render_config.render_page_height
        executor = ProcessPoolExecutor(
            max_workers=min(render_processes, len(missing)),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=initialize_pdf_render_worker,
            initargs=(str(snapshot.pdf_path),),
        )
        futures = {
            executor.submit(
                render_high_resolution_page_worker,
                page_number - 1,
                width,
                height,
            ): page_number
            for page_number in missing
        }
        try:
            for future in as_completed(futures):
                if is_cancelled is not None and is_cancelled():
                    raise Agent2Cancelled(
                        "Information recognition was cancelled."
                    )
                page_number = futures[future]
                rendered = future.result()
                image = rendered[1] if isinstance(rendered, tuple) else rendered
                publish(page_number, image)
                logger.info(
                    "agent2.render page=%d bytes=%d",
                    page_number,
                    len(image),
                )
        finally:
            for future in futures:
                future.cancel()
            executor.shutdown(wait=True, cancel_futures=True)
        return materialized

    def _ensure_element_recognizer(self) -> Agent3ElementRecognizer:
        """Create the Agent3 recognizer once and reuse it across runs.

        Reusing one instance keeps loaded YOLO runtimes warm between
        recognitions instead of paying model loading again per run.
        """

        if self._element_recognizer is None:
            self._element_recognizer = Agent3ElementRecognizer()
        return self._element_recognizer

    def _start_element_warmup(self, page_count: int) -> None:
        """Preload Agent3's local runtime on a daemon thread, best-effort."""

        if not self._auto_warm_element_runtime:
            return
        if self._element_warmup_started:
            return
        recognizer = self._ensure_element_recognizer()
        warmup = getattr(recognizer, "warmup", None)
        if warmup is None or not callable(warmup):
            return
        self._element_warmup_started = True

        def _warm() -> None:
            try:
                try:
                    warmup(page_count=page_count)
                except TypeError:
                    warmup()
            except Exception as exc:  # pragma: no cover - depends on runtime
                logger.warning("agent3.warmup failed: %s", exc)
            else:
                logger.info("agent3.warmup ready")

        threading.Thread(target=_warm, name="agent3-warmup", daemon=True).start()

    def update_element_recognition_progress(self, completed: int, total: int) -> AIStatisticsSnapshot:
        if self.status_for(AIStatisticsStage.ELEMENT_RECOGNITION) != AIStatisticsStageStatus.RUNNING:
            return self._snapshot
        self._snapshot = _replace_snapshot(
            self._snapshot,
            element_progress_completed=max(0, min(completed, total)),
            element_progress_total=max(0, total),
        )
        return self._snapshot

    def update_element_recognition_step(
        self,
        update: Agent3ProgressUpdate,
    ) -> AIStatisticsSnapshot:
        """Track settled pages and work completed within still-running stages."""

        if self.status_for(AIStatisticsStage.ELEMENT_RECOGNITION) != AIStatisticsStageStatus.RUNNING:
            return self._snapshot
        steps = list(self._snapshot.element_progress_steps)
        active_tasks = list(self._snapshot.element_progress_active_tasks)
        for index, step in enumerate(steps):
            if step.key != update.step:
                continue
            if update.status == "running":
                steps[index] = AIStatisticsProgressStep(
                    key=step.key,
                    completed=step.completed,
                    total=step.total,
                    failed=step.failed,
                    active=step.active + 1,
                )
            elif update.status in {"completed", "failed"}:
                steps[index] = AIStatisticsProgressStep(
                    key=step.key,
                    completed=min(step.total, step.completed + 1),
                    total=step.total,
                    failed=step.failed + (1 if update.status == "failed" else 0),
                    active=max(0, step.active - 1),
                )
            break
        worker_name = update.worker_name or (
            f"{update.step}:{update.page_number}"
        )
        if update.status == "progress":
            for index, task in enumerate(active_tasks):
                matches_task = task.worker_name == worker_name or (
                    not update.worker_name and task.step == update.step
                    and task.page_number == update.page_number
                )
                if not matches_task:
                    continue
                fraction = task.fraction
                if update.fraction is not None:
                    fraction = max(fraction, min(update.fraction, 1.0))
                active_tasks[index] = replace(task, detail=update.detail or task.detail, fraction=fraction)
        elif update.status == "running":
            active_tasks = [
                task
                for task in active_tasks
                if task.worker_name != worker_name
            ]
            active_tasks.append(
                AIStatisticsActiveTask(
                    worker_name=worker_name,
                    step=update.step,
                    page_number=update.page_number,
                    detail=update.detail,
                )
            )
        elif update.status in {"completed", "failed"}:
            active_tasks = [
                task
                for task in active_tasks
                if not (
                    task.worker_name == worker_name
                    and task.step == update.step
                    and task.page_number == update.page_number
                )
            ]
        self._snapshot = _replace_snapshot(
            self._snapshot,
            element_progress_steps=tuple(steps),
            element_progress_current_step=update.step,
            element_progress_page_number=update.page_number,
            element_progress_detail=update.detail,
            element_progress_active_tasks=tuple(active_tasks),
        )
        return self._snapshot

    def update_element_partial(self, result):
        if self.status_for(AIStatisticsStage.ELEMENT_RECOGNITION) == AIStatisticsStageStatus.RUNNING:
            previous = self._snapshot.element_recognition_result if getattr(self, "_element_partial_started", False) else None
            self._element_partial_started = True
            if result.raw.get("page_delta") and previous is not None:
                numbers = {page.page_number for page in result.pages}
                result = replace(result,
                    pages=tuple(sorted((*[page for page in previous.pages if page.page_number not in numbers], *result.pages),
                                       key=lambda page: page.page_number)),
                    reviewed_tree=replace(result.reviewed_tree,
                        invs=tuple(sorted((*[inv for inv in previous.reviewed_tree.invs if inv.page not in numbers],
                                           *result.reviewed_tree.invs), key=lambda inv: inv.page or 0)),
                        page_scales=tuple(sorted((*[scale for scale in previous.reviewed_tree.page_scales
                                                    if scale.page_number not in numbers], *result.reviewed_tree.page_scales),
                                                 key=lambda scale: scale.page_number))))
            self._snapshot = _replace_snapshot(self._snapshot, element_recognition_result=result)
        return self._snapshot

    def update_overall_partial(self, results):
        if self.status_for(AIStatisticsStage.INFO_RECOGNITION) == AIStatisticsStageStatus.RUNNING:
            by_page = {
                item.page_number: item for item in self._snapshot.overall_site_extractions
            } if self._snapshot.overall_site_retry_pending else {}
            by_page.update((item.page_number, item) for item in results)
            self._snapshot = _replace_snapshot(
                self._snapshot,
                overall_site_extractions=tuple(by_page[number] for number in sorted(by_page)),
            )
        return self._snapshot

    def complete_element_recognition(self, result: ElementRecognitionResult) -> AIStatisticsSnapshot:
        if not result.has_output:
            raise AIStatisticsWorkflowError("Agent3 returned no reviewable structure.")
        result = self._refresh_element_review_metadata(
            self._record_agent2_inputs(result, self._tracker_definitions)
        )
        self._snapshot = _replace_snapshot(
            self._snapshot,
            furthest_stage=_max_stage(
                self._snapshot.furthest_stage,
                AIStatisticsStage.ELEMENT_RECOGNITION,
            ),
            stage_statuses=_set_status(
                self._snapshot.stage_statuses,
                AIStatisticsStage.ELEMENT_RECOGNITION,
                AIStatisticsStageStatus.RESULT_READY,
            ),
            element_recognition_result=result,
            reviewed_tree=result.reviewed_tree,
            element_progress_completed=self._snapshot.element_progress_total,
            element_progress_active_tasks=(),
            error_message="",
        )
        return self._snapshot

    def fail_element_recognition(self, message: str) -> AIStatisticsSnapshot:
        self._snapshot = _replace_snapshot(
            self._snapshot,
            stage_statuses=_set_status(
                self._snapshot.stage_statuses,
                AIStatisticsStage.ELEMENT_RECOGNITION,
                AIStatisticsStageStatus.FAILED,
            ),
            element_failure_context={
                "error": message,
                "step": self._snapshot.element_progress_current_step,
                "page_number": self._snapshot.element_progress_page_number,
                "detail": self._snapshot.element_progress_detail,
                "active_tasks": [asdict(t) for t in self._snapshot.element_progress_active_tasks],
            },
            element_progress_active_tasks=(),
            error_message=message,
        )
        return self._snapshot

    def cancel_element_recognition(self) -> AIStatisticsSnapshot:
        self._snapshot = _replace_snapshot(
            self._snapshot,
            stage_statuses=_set_status(
                self._snapshot.stage_statuses,
                AIStatisticsStage.ELEMENT_RECOGNITION,
                AIStatisticsStageStatus.WAITING,
            ),
            element_progress_completed=0,
            element_progress_total=0,
            element_progress_steps=(),
            element_progress_current_step="",
            element_progress_page_number=None,
            element_progress_detail="",
            element_progress_active_tasks=(),
            error_message="",
        )
        return self._snapshot

    def run_element_recognition(self) -> ElementRecognitionResult:
        self.begin_element_recognition()
        try:
            result = self.recognize_element_pages(
                on_progress=self.update_element_recognition_progress,
            )
        except Agent3Cancelled:
            self.cancel_element_recognition()
            raise
        except Exception as exc:
            self.fail_element_recognition(str(exc))
            raise
        self.complete_element_recognition(result)
        return result

    def replace_element_review(self, tree: ReviewedTree, *, expected_tree=None) -> AIStatisticsSnapshot:
        result = self._snapshot.element_recognition_result
        if result is None:
            raise AIStatisticsWorkflowError("No Agent3 result is available for review.")
        if expected_tree is not None and expected_tree is not result.reviewed_tree:
            raise AIStatisticsWorkflowError("The Agent3 structure changed before the rename was applied.")
        from .element_recognition.issue_review import refresh_review_issues, structure_rename_path

        updated = replace(result, reviewed_tree=tree)
        rename_path = structure_rename_path(result.reviewed_tree, tree)
        if rename_path is None:
            return self.replace_element_result(updated)
        updated = refresh_review_issues(
            updated, result, tracker_definitions=self._tracker_definitions,
            expected_inv_names=self.agent2_inv_names, rename_path=rename_path,
        )
        if len(rename_path) == 1:
            updated = self._refresh_inv_name_matches(updated)
        return self._publish_prepared_element_result(updated)

    def validate_element_result(self, result: ElementRecognitionResult):
        """Calculate Agent4 comparisons for a candidate without advancing stages."""
        return self._validation_service.validate(
            _build_agent4_totals_payload(self._snapshot),
            _agent4_structure_payload(result, result.reviewed_tree),
        )

    def replace_element_result(
        self,
        updated: ElementRecognitionResult,
    ) -> AIStatisticsSnapshot:
        """Persist a reviewed Agent3 result, including edited table rows."""

        if self._snapshot.element_recognition_result is None:
            raise AIStatisticsWorkflowError("No Agent3 result is available for review.")
        updated = self.prepare_element_result_review(updated)
        return self._publish_prepared_element_result(updated)

    def _publish_prepared_element_result(self, updated: ElementRecognitionResult) -> AIStatisticsSnapshot:
        """Internal commit for an already prepared, revision-checked repair candidate."""
        if self._snapshot.element_recognition_result is None:
            raise AIStatisticsWorkflowError("No Agent3 result is available for review.")
        statuses = _set_status(
            self._snapshot.stage_statuses,
            AIStatisticsStage.ELEMENT_RECOGNITION,
            AIStatisticsStageStatus.NEEDS_CONFIRM,
        )
        statuses = _set_status(
            statuses,
            AIStatisticsStage.VALIDATION,
            AIStatisticsStageStatus.WAITING,
        )
        self._snapshot = _replace_snapshot(
            self._snapshot,
            element_recognition_result=updated,
            reviewed_tree=updated.reviewed_tree,
            validation_report=None,
            stage_statuses=statuses,
        )
        return self._snapshot

    def prepare_element_result_review(
        self, updated: ElementRecognitionResult,
    ) -> ElementRecognitionResult:
        """Prepare the same reviewed result for preview and publication, without mutation."""
        from .element_recognition.issue_review import refresh_review_issues

        if updated.reviewed_tree.project_type == "LYNX":
            from .element_recognition.lynx_service import refresh_lynx_issues

            updated = refresh_lynx_issues(updated, self._tracker_definitions)
        previous = self._snapshot.element_recognition_result
        if previous is not None:
            updated = refresh_review_issues(
                updated, previous, tracker_definitions=self._tracker_definitions,
                expected_inv_names=self.agent2_inv_names,
            )
        return self._refresh_element_review_metadata(updated)

    def require_consistent_row_polarity(self):
        from .element_recognition.polarity_review import current_polarity_issues

        result = self._snapshot.element_recognition_result
        if result is not None:
            issues = list(current_polarity_issues(result, ()))
            if issues:
                raise AIStatisticsWorkflowError(issues[0].message)

    def _refresh_inv_name_matches(
        self,
        result: ElementRecognitionResult,
    ) -> ElementRecognitionResult:
        """Keep hidden Agent2/Agent3 associations aligned with review edits."""

        return replace(
            result,
            inv_name_matches=match_inv_names(
                self.agent2_inv_names,
                (inv.name for inv in result.reviewed_tree.invs),
            ),
        )

    def _refresh_element_review_metadata(
        self, result: ElementRecognitionResult,
    ) -> ElementRecognitionResult:
        from .element_recognition.polarity_review import annotate_row_polarity

        return annotate_row_polarity(self._refresh_inv_name_matches(result))

    def _require_element_request_possible(self) -> tuple[int, ...]:
        """Validate Agent3 prerequisites without rendering any page image.

        Rendering high-resolution PNGs is expensive; it must happen in the
        recognition worker, never inside GUI-thread enablement checks.
        """

        result = self._snapshot.page_classification
        if result is None:
            raise AIStatisticsWorkflowError("Page Classification must finish before Agent3.")
        if not self._tracker_definitions:
            raise AIStatisticsWorkflowError("Agent2 did not provide tracker definitions.")
        page_numbers = self.array_layout_page_numbers
        if not page_numbers:
            raise AIStatisticsWorkflowError(
                "Agent1 did not provide any reviewed Array Layout pages."
            )
        return page_numbers

    def _build_element_request(
        self,
        *,
        materialize_images: bool = True,
    ) -> ElementRecognitionRequest:
        page_numbers = self._require_element_request_possible()
        result = self._snapshot.page_classification
        assert result is not None
        pages: list[ArrayLayoutPageInput] = []
        for page_number in page_numbers:
            if materialize_images:
                image = result.page_images.get(page_number)
                if image is None:
                    raise AIStatisticsWorkflowError(
                        f"Array Layout page {page_number} has no high-resolution PNG."
                    )
            else:
                image = b""
            pages.append(
                ArrayLayoutPageInput(
                    page_number=page_number,
                    png_bytes=image,
                )
            )
        return ElementRecognitionRequest(
            pages=tuple(pages),
            tracker_definitions=self._tracker_definitions,
            expected_inv_names=self.agent2_inv_names,
            expected_inv_string_counts=self._agent2_inv_string_counts,
            default_panel_orientation=self._default_panel_orientation,
            inv_settings=self._inv_recognition_settings,
            project_name=(self._snapshot.pdf_path.stem if self._snapshot.pdf_path else ""),
            default_offset_snap_step_strings=(
                self._default_offset_snap_step_strings
            ),
            project_type=self._snapshot.drawing_context.project_type,
            eor=self._snapshot.drawing_context.eor,
            page_scales=self._page_scales,
            pdf_path=str(self._snapshot.pdf_path or ""),
            workflow_timeline=self._snapshot.execution_timeline,
        )

    def status_for(self, stage: AIStatisticsStage) -> AIStatisticsStageStatus:
        return self._snapshot.stage_statuses[stage.index]

    def is_stage_clickable(self, stage: AIStatisticsStage) -> bool:
        furthest = self._snapshot.furthest_stage
        return furthest is not None and stage.index <= furthest.index

    def is_run_enabled(self) -> bool:
        if self._snapshot.selected_stage == AIStatisticsStage.ELEMENT_RECOGNITION:
            return self.is_element_recognition_run_enabled()
        return (
            self._snapshot.pdf_path is not None
            and self._snapshot.selected_stage
            == AIStatisticsStage.PAGE_CLASSIFICATION
            and self.status_for(AIStatisticsStage.PAGE_CLASSIFICATION)
            in _RERUNNABLE_AGENT1_STATUSES
        )

    def is_element_recognition_run_enabled(self) -> bool:
        if self._snapshot.selected_stage != AIStatisticsStage.ELEMENT_RECOGNITION:
            return False
        if self.status_for(AIStatisticsStage.ELEMENT_RECOGNITION) == AIStatisticsStageStatus.RUNNING:
            return False
        try:
            self.require_panel_orientation()
            self._require_element_request_possible()
        except AIStatisticsWorkflowError:
            return False
        return True

    def is_overall_site_run_enabled(self) -> bool:
        result = self._snapshot.page_classification
        return (
            result is not None
            and self._snapshot.selected_stage
            == AIStatisticsStage.INFO_RECOGNITION
            and self.status_for(AIStatisticsStage.INFO_RECOGNITION)
            in _RERUNNABLE_AGENT2_STATUSES
            and result.has_images_for_type(DrawingPageType.OVERALL_LAYOUT.value)
        )

    def is_confirm_enabled(self, stage: AIStatisticsStage) -> bool:
        if self._snapshot.pdf_path is None:
            return False
        if stage != self._snapshot.selected_stage:
            return False
        if stage == AIStatisticsStage.PAGE_CLASSIFICATION:
            return self.status_for(stage) in {
                AIStatisticsStageStatus.RESULT_READY,
                AIStatisticsStageStatus.NEEDS_CONFIRM,
                AIStatisticsStageStatus.CONFIRMED,
            }
        if stage == AIStatisticsStage.ELEMENT_RECOGNITION:
            return self._snapshot.element_recognition_result is not None
        if stage == AIStatisticsStage.INFO_RECOGNITION:
            status_ready = self.status_for(stage) in {
                AIStatisticsStageStatus.RESULT_READY,
                AIStatisticsStageStatus.NEEDS_CONFIRM,
                AIStatisticsStageStatus.CONFIRMED,
            }
            result = self._snapshot.page_classification
            has_overall_image = bool(
                result
                and result.has_images_for_type(
                    DrawingPageType.OVERALL_LAYOUT.value
                )
            )
            if self._snapshot.overall_site_retry_pending:
                return bool(status_ready or (
                    result and not result.page_numbers_for_type(DrawingPageType.OVERALL_LAYOUT.value)
                ))
            return status_ready or not has_overall_image
        return False


def _tracker_totals_for_definitions(
    definitions: tuple[TrackerDefinition, ...],
) -> tuple[TrackerOcrTotal, ...]:
    return tuple(TrackerOcrTotal(tracker_type=item.code, total=item.total_count) for item in definitions)


def _overall_page_failed(result: OverallSiteExtraction) -> bool:
    return result.raw.get("extraction_status") == "failed"


def _cached_mapping_image(
    images: Mapping[int, bytes],
    page_number: int,
) -> bytes | None:
    """Read an existing cache entry without triggering LazyPageImages render."""

    if isinstance(images, LazyPageImages):
        return images.cached_items({page_number}).get(page_number)
    return images.get(page_number)


def _set_status(statuses, stage, status):
    updated = list(statuses)
    updated[stage.index] = status
    return tuple(updated)


def _max_stage(
    left: AIStatisticsStage | None,
    right: AIStatisticsStage,
) -> AIStatisticsStage:
    if left is None or right.index > left.index:
        return right
    return left


def _require_drawing_context(context: DrawingContext) -> None:
    if context.project_type not in PROJECT_TYPE_OPTIONS:
        allowed = ", ".join(PROJECT_TYPE_OPTIONS)
        raise AIStatisticsWorkflowError(
            f"Project Type must be one of: {allowed}."
        )
    if context.eor not in EOR_OPTIONS:
        allowed = ", ".join(EOR_OPTIONS)
        raise AIStatisticsWorkflowError(f"EOR must be one of: {allowed}.")


def _replace_snapshot(
    snapshot: AIStatisticsSnapshot,
    **changes: object,
) -> AIStatisticsSnapshot:
    from .timing import workflow_timeline
    data = {
        "execution_timeline": workflow_timeline(snapshot.execution_timeline,
            snapshot.stage_statuses, changes.get("stage_statuses", snapshot.stage_statuses)),
        "pdf_path": snapshot.pdf_path,
        "page_count": snapshot.page_count,
        "selected_stage": snapshot.selected_stage,
        "active_stage": snapshot.active_stage,
        "furthest_stage": snapshot.furthest_stage,
        "stage_statuses": snapshot.stage_statuses,
        "page_classification": snapshot.page_classification,
        "tracker_totals": snapshot.tracker_totals,
        "overall_site_extractions": snapshot.overall_site_extractions,
        "overall_site_retry_pending": snapshot.overall_site_retry_pending,
        "overall_site_orientation": snapshot.overall_site_orientation,
        "reviewed_tree": snapshot.reviewed_tree,
        "validation_report": snapshot.validation_report,
        "element_recognition_result": snapshot.element_recognition_result,
        "classification_progress_completed": (
            snapshot.classification_progress_completed
        ),
        "classification_progress_total": snapshot.classification_progress_total,
        "element_progress_completed": snapshot.element_progress_completed,
        "element_progress_total": snapshot.element_progress_total,
        "element_progress_steps": snapshot.element_progress_steps,
        "element_progress_current_step": snapshot.element_progress_current_step,
        "element_progress_page_number": snapshot.element_progress_page_number,
        "element_progress_detail": snapshot.element_progress_detail,
        "element_progress_active_tasks": (
            snapshot.element_progress_active_tasks
        ),
        "information_progress_completed": (
            snapshot.information_progress_completed
        ),
        "information_progress_total": snapshot.information_progress_total,
        "error_message": snapshot.error_message,
        "drawing_context": snapshot.drawing_context,
        "drawing_context_requires_review":snapshot.drawing_context_requires_review,
    }
    data.update(changes)
    if snapshot.stage_statuses != data["stage_statuses"] and data["element_recognition_result"] is not None:
        result = data["element_recognition_result"]
        data["element_recognition_result"] = replace(result,
            raw={**result.raw, "workflow_timeline": data["execution_timeline"]})
    return AIStatisticsSnapshot(**data)


def _build_agent4_totals_payload(
    snapshot: AIStatisticsSnapshot,
) -> dict[str, object]:
    if snapshot.overall_site_extractions:
        return build_agent4_validation_input(snapshot.overall_site_extractions)
    return _tracker_totals_payload(snapshot)


def _agent4_structure_payload(
    element_result: ElementRecognitionResult | None,
    reviewed_tree: ReviewedTree,
) -> dict[str, object]:
    """Serialize the reviewed Agent3 result, reviewed table rows included.

    The reviewed tree alone carries only the Nodes the structure kept, which
    would show Agent4's Node Details as the intersection of table recognition
    and the YOLO + manual structure. The full result keeps every reviewed
    table row, so Agent4 can compare the union instead.
    """

    if element_result is not None:
        return element_review_to_validation_payload(element_result)
    return reviewed_tree_to_validation_payload(reviewed_tree)


def _tracker_totals_payload(snapshot: AIStatisticsSnapshot) -> dict[str, object]:
    if not snapshot.tracker_totals:
        raise AIStatisticsWorkflowError(
            "Agent4 requires Agent2 tracker totals."
        )
    rows = [
        {
            "tracker_type": item.tracker_type,
            "power_counts": {field.name: field.value for field in item.fields},
            "total": item.total,
        }
        for item in snapshot.tracker_totals
    ]
    return {
        "tracker_totals": rows,
        "grand_total": sum(item.total for item in snapshot.tracker_totals),
    }
