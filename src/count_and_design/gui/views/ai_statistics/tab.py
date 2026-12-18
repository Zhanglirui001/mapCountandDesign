"""Container for the AI statistics workflow."""

from __future__ import annotations

import logging
from pathlib import Path
from threading import Event
from time import monotonic

from PySide6.QtCore import QObject, QEventLoop, QSignalBlocker, QThreadPool, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QCursor, QDragEnterEvent, QDropEvent
from PySide6.QtPdf import QPdfDocument
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from ....application.ai_statistics.models import (
    DrawingPageType,
    EOR_OPTIONS,
    LazyPageImages,
    PROJECT_TYPE_OPTIONS,
    ValidationInvComparison,
    ValidationNodeComparison,
)
from ....application.ai_statistics.info_recognition.overall_site import Agent2Cancelled
from ....i18n import TranslationManager, tr
from ...adapters import WorkspaceAIStatisticsViewModel
from .dialogs import (
    EorSelectionDialog,
    UploadFailedDialog,
    UploadProgressDialog,
    UploadReadyDialog,
)
from .pages import (
    ElementRecognitionPage,
    InfoRecognitionPage,
    PageClassificationPage,
    ValidationPage,
)
from .helpers.pdf_upload import PdfUploadError, load_pdf_document, validate_pdf_path
from .helpers.progress import agent3_progress_percent, progress_tooltip
from .dialogs.classification_review import prepare_classification_review
from .workflow_bar import WorkflowBar


logger = logging.getLogger(__name__)


class _OverallPreviewLoad(QObject):
    updated = Signal(object)

    def __init__(self, workflow, snapshot) -> None:
        super().__init__()
        self.workflow = workflow
        self.snapshot = snapshot
        self.cancelled = Event()
        self.finished = False

    def run(self) -> None:
        try:
            self.workflow.load_overall_preview_images(
                self.snapshot,
                on_image=lambda: self.updated.emit(self),
                is_cancelled=self.cancelled.is_set,
            )
        except Agent2Cancelled:
            pass
        except Exception:
            logger.warning("Could not load the overall layout preview", exc_info=True)
        finally:
            self.finished = True
            self.updated.emit(self)


def _pdf_identity(path: Path | None) -> Path | None:
    """Normalize a PDF path for comparing the uploaded and core-imported one."""

    if path is None:
        return None
    try:
        return path.expanduser().resolve()
    except OSError:  # pragma: no cover - missing parent
        return path


class AIStatisticsTab(QWidget):
    """Own shared PDF state and coordinate the four workflow stage pages."""

    pdf_loaded = Signal(str)
    stage_changed = Signal(int)
    import_to_count_requested = Signal(dict)
    _FIRST_RUN_STAGE = 0
    _INFO_RECOGNITION_STAGE = 1
    _ELEMENT_RECOGNITION_STAGE = 2
    _VALIDATION_STAGE = 3
    _LYNX_PLUS_CLUSTER = "LYNX Plus Cluster"
    upload_finished = Signal()


    _STYLE = """
        AIStatisticsTab {
            background: #f5f7fa;
        }
        QFrame#workflowCard, QFrame#panel {
            background: #ffffff;
            border: 1px solid #dfe4ea;
            border-radius: 4px;
        }
        QFrame#stageCard {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 5px;
        }
        QFrame#stageCard[active="true"] {
            background: #f2f6ff;
            border: 1px solid #4676f2;
        }
        QFrame#stageCard[clickable="true"]:hover {
            background: #eef2f6;
            border-color: #94a3b8;
        }
        QLabel#pageTitle {
            color: #243447;
            font-size: 14px;
            font-weight: 600;
        }
        QLabel#sectionTitle, QLabel#panelTitle {
            color: #334155;
            font-weight: 600;
        }
        QLabel#validationSectionTitle {
            color: #243447;
            font-size: 14px;
            font-weight: 600;
        }
        QLabel#validationSubTitle {
            color: #334155;
            font-size: 13px;
            font-weight: 600;
            padding-top: 4px;
        }
        QLabel#muted, QLabel#panelMeta, QLabel#emptyHint {
            color: #94a3b8;
        }
        QLabel#emptyHint {
            font-size: 13px;
            font-weight: 600;
        }
        QLabel#statusBadge {
            color: #94a3b8;
            background: #eef2f6;
            border-radius: 8px;
            padding: 2px 7px;
            font-size: 10px;
        }
        QLabel#statusBadge[status="confirmed"] {
            color: #1f7a45;
            background: #e7f6ed;
        }
        QLabel#statusBadge[status="result_ready"] {
            color: #9a6700;
            background: #fff8e6;
        }
        QLabel#statusBadge[status="needs_confirm"] {
            color: #b45309;
            background: #fff4e5;
        }

        QFrame#panelHeader {
            background: #f8fafc;
            border: none;
            border-bottom: 1px solid #e2e8f0;
        }
        QSplitter#infoRecognitionSplitter::handle {
            background: transparent;
            width: 10px;
        }
        QSplitter#agent3MainSplitter::handle,
        QSplitter#agent3ReviewSplitter::handle {
            background: #eef2f6;
            width: 8px;
            height: 8px;
        }
        QSplitter#agent3MainSplitter::handle:hover,
        QSplitter#agent3ReviewSplitter::handle:hover {
            background: #cbd5e1;
        }
        QWidget#agent3PreviewToolbar {
            background: #f8fafc;
            border-bottom: 1px solid #e2e8f0;
        }
        QPushButton#agent3CompactButton,
        QPushButton#agent3IssueButton {
            min-height: 25px;
            min-width: 0;
            padding: 0 9px;
        }
        QPushButton#agent3CompactButton[attention="true"] {
            color: #9a6700;
            background: #fff8e6;
            border-color: #e7c45c;
        }
        QPushButton#agent3IssueButton {
            color: #b45309;
            background: #fff8e6;
            border-color: #f1d48a;
        }
        QPushButton#agent3IssueButton:disabled {
            color: #94a3b8;
            background: #eef2f6;
            border-color: #dfe4ea;
        }
        QTreeWidget#agent3StructureTree {
            border: 1px solid #dfe4ea;
            background: #ffffff;
        }
        QTreeWidget#agent3IssueList {
            color: #0f172a;
            background: #ffffff;
            border: 1px solid #dfe4ea;
            selection-color: #0f172a;
            selection-background-color: #dbeafe;
        }
        QTreeWidget#agent3IssueList::item:selected {
            color: #0f172a;
            background: #dbeafe;
        }
        QScrollArea#agent3PropertyScroll {
            border: none;
            background: #ffffff;
        }
        QLabel#agent3PropertyTitle {
            color: #334155;
            font-size: 13px;
            font-weight: 600;
        }
        QTabWidget#overallPageTabs::pane {
            border: none;
            background: #f8fafc;
        }
        QTabWidget#overallPageTabs QTabBar::tab {
            color: #64748b;
            background: #eef2f6;
            border: 1px solid #dfe4ea;
            padding: 5px 12px;
        }
        QTabWidget#overallPageTabs QTabBar::tab:selected {
            color: #245c64;
            background: #ffffff;
            border-bottom-color: #ffffff;
        }
        QScrollArea#agent2ResultTree,
        QWidget#recognitionResultsContent {
            border: none;
            background: #f8fafc;
        }
        QFrame#recognitionCard {
            background: #ffffff;
            border: 1px solid #dfe4ea;
            border-radius: 6px;
        }
        QLabel#recognitionCardTitle {
            color: #243447;
            font-weight: 600;
        }
        QPushButton#trackerEditButton,
        QPushButton#trackerAddRowButton,
        QPushButton#trackerAddColumnButton,
        QPushButton#trackerSaveButton,
        QPushButton#trackerCancelButton {
            min-height: 24px;
            padding: 0 10px;
        }
        QPushButton#trackerSaveButton {
            color: #ffffff;
            background: #24736f;
            border-color: #24736f;
        }
        QPushButton#trackerSaveButton:hover {
            background: #1f6663;
        }
        QPushButton#trackerAddRowButton,
        QPushButton#trackerAddColumnButton {
            color: #2563eb;
            background: #eff6ff;
            border: 1px solid #93c5fd;
            border-radius: 11px;
            min-width: 22px;
            max-width: 22px;
            min-height: 22px;
            max-height: 22px;
            padding: 0;
            font-size: 14px;
        }
        QPushButton#trackerAddRowButton:hover,
        QPushButton#trackerAddColumnButton:hover {
            color: #ffffff;
            background: #2563eb;
        }
        QPushButton#trackerDeleteRowButton,
        QPushButton#trackerDeleteColumnButton {
            color: #b42318;
            background: #fff5f4;
            border: 1px solid #f5b7b1;
            border-radius: 11px;
            min-width: 22px;
            max-width: 22px;
            min-height: 22px;
            max-height: 22px;
            padding: 0;
            font-size: 14px;
        }
        QPushButton#trackerDeleteRowButton:hover,
        QPushButton#trackerDeleteColumnButton:hover {
            color: #ffffff;
            background: #b42318;
        }
        QLabel#reviewBadge {
            color: #a16207;
            background: #fff7d6;
            border-radius: 8px;
            padding: 2px 7px;
            font-size: 10px;
        }
        QFrame#agent2OrientationPanel {
            background: #ffffff;
            border: 1px solid #d7e2e8;
            border-left: 3px solid #2f7b78;
            border-radius: 8px;
        }
        QLabel#agent2OrientationTitle {
            color: #243447;
            font-weight: 600;
            font-size: 12px;
        }
        QLabel#agent2OrientationHelp {
            color: #718096;
            font-size: 10px;
        }
        QComboBox#agent2OrientationCombo {
            min-height: 36px;
            color: #334155;
            background: #ffffff;
            border: 1px solid #b9c9d3;
            border-radius: 6px;
            padding: 0 10px;
            font-size: 11px;
        }
        QComboBox#agent2OrientationCombo:hover {
            border-color: #5b918f;
        }
        QComboBox#agent2OrientationCombo:focus {
            border: 1px solid #2f7b78;
        }
        QComboBox#agent2OrientationCombo QAbstractItemView {
            color: #334155;
            background: #ffffff;
            border: 1px solid #b9c9d3;
            selection-color: #204f50;
            selection-background-color: #e7f3f2;
            padding: 4px;
        }
        QTableWidget#trackerOcrTable,
        QTableWidget#invEditTable {
            color: #334155;
            background: #ffffff;
            alternate-background-color: #f8fafc;
            border: 1px solid #dbe3eb;
            gridline-color: #dbe3eb;
            selection-background-color: transparent;
        }
        QTableWidget#trackerOcrTable::item,
        QTableWidget#invEditTable::item {
            padding: 4px 6px;
            border: none;
        }
        QTableWidget#trackerOcrTable QHeaderView::section,
        QTableWidget#invEditTable QHeaderView::section {
            color: #526273;
            background: #eaf0f5;
            border: none;
            border-right: 1px solid #dbe3eb;
            border-bottom: 1px solid #dbe3eb;
            padding: 5px 6px;
            font-size: 11px;
            font-weight: 600;
        }
        QLabel#resultDetailLabel, QLabel#resultEmpty {
            color: #7b8794;
        }
        QLabel#resultChip {
            color: #246b61;
            background: #e9f7f3;
            border: 1px solid #c5e8df;
            border-radius: 9px;
            padding: 2px 7px;
        }
        QLabel#invItem {
            color: #334155;
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 3px;
            padding: 6px 8px;
        }
        QLabel#warningItem {
            color: #9a6700;
            background: #fff9e8;
            padding: 5px;
        }
        QLabel#resultPageLabel {
            color: #64748b;
            font-weight: 600;
            padding: 2px 1px;
        }
        QPushButton {
            min-height: 25px;
            padding: 0 12px;
            border: 1px solid #d9e0e7;
            border-radius: 3px;
            background: #ffffff;
            color: #334155;
        }
        QPushButton:hover {
            background: #f8fafc;
            border-color: #b8c4d0;
        }
        QPushButton:disabled {
            color: #aeb8c4;
            background: #edf1f5;
            border-color: #e2e8f0;
        }
        QPushButton#confirmButton {
            min-width: 160px;
            background: #1f6f78;
            color: #ffffff;
            border: 1px solid #1a5c64;
        }
        QPushButton#confirmButton:hover {
            background: #26828c;
            border-color: #1a5c64;
        }
        QPushButton#confirmButton:disabled {
            color: #d7e4e6;
            background: #8aa9ad;
            border-color: #7a989c;
        }
        QPushButton#validationFilterButton {
            min-height: 23px;
            padding: 0 14px;
            border: 1px solid #d9e0e7;
            border-radius: 4px;
            background: #ffffff;
            color: #64748b;
            font-size: 12px;
            font-weight: 400;
        }
        QPushButton#validationFilterButton:hover {
            color: #334155;
            background: #f8fafc;
            border-color: #b8c4d0;
        }
        QPushButton#validationFilterButton:checked {
            color: #334155;
            background: #f2f6ff;
            border-color: #4676f2;
            font-weight: 400;
        }
        QPushButton#validationFilterButton[filterState="mismatch"] {
            color: #dc2626;
        }
        QPushButton#validationFilterButton[filterState="mismatch"]:checked {
            color: #dc2626;
            background: #fee2e2;
            border-color: #fecaca;
            font-weight: 400;
        }
        QPushButton#validationFilterButton[filterState="passed"] {
            color: #047857;
        }
        QPushButton#validationFilterButton[filterState="passed"]:checked {
            color: #047857;
            background: #ecfdf3;
            border-color: #bbf7d0;
            font-weight: 400;
        }
        QLineEdit#validationInvSearch {
            min-height: 25px;
            min-width: 210px;
            max-width: 260px;
            padding: 0 8px;
            border: 1px solid #d9e0e7;
            border-radius: 3px;
            background: #ffffff;
            color: #334155;
        }
        QLineEdit#validationInvSearch:focus {
            border-color: #4676f2;
            background: #ffffff;
        }
        QPushButton#validationDownloadButton {
            min-width: 88px;
            min-height: 25px;
            background: #4676f2;
            color: #ffffff;
            border: 1px solid #4676f2;
            border-radius: 3px;
            font-weight: 600;
        }
        QPushButton#validationDownloadButton:hover {
            background: #335fd7;
            border-color: #335fd7;
        }
        QPushButton#exportLynxPlusButton {
            min-height: 25px;
            padding: 0 12px;
            background: #ffffff;
            color: #047857;
            border: 1px solid #047857;
            border-radius: 3px;
            font-weight: 600;
        }
        QPushButton#exportLynxPlusButton:hover {
            background: #ecfdf3;
        }
        QPushButton#exportLynxPlusButton:disabled {
            color: #94a3b8;
            background: #ffffff;
            border-color: #d9e0e7;
            font-weight: 400;
        }
        QPushButton#runAiModelButton {
            min-width: 98px;
            min-height: 25px;
            background: #4676f2;
            color: #ffffff;
            border: 1px solid #4676f2;
            border-radius: 3px;
            font-weight: 600;
        }
        QPushButton#runAiModelButton:hover {
            background: #335fd7;
            border-color: #335fd7;
        }
        QPushButton#runAiModelButton:disabled {
            background: #eef2f6;
            color: #94a3b8;
            border-color: #d9e0e7;
            font-weight: 400;
        }
        QPushButton#validationImportButton {
            min-width: 112px;
            min-height: 25px;
            background: #047857;
            color: #ffffff;
            border: 1px solid #047857;
            border-radius: 3px;
            font-weight: 600;
        }
        QPushButton#validationImportButton:hover {
            background: #065f46;
            border-color: #065f46;
        }
        QTableWidget {
            background: #ffffff;
            alternate-background-color: #f8fafc;
            border: 1px solid #dfe4ea;
            border-radius: 3px;
            color: #0f172a;
            gridline-color: #e2e8f0;
            selection-background-color: #dbeafe;
            selection-color: #0f172a;
        }
        QHeaderView::section {
            background: #eef2f6;
            color: #0f172a;
            border: 0;
            border-right: 1px solid #dfe4ea;
            border-bottom: 1px solid #dfe4ea;
            padding: 4px 8px;
            font-weight: 600;
        }
    """

    def __init__(
        self,
        parent: QWidget | None = None,
        view_model: WorkspaceAIStatisticsViewModel | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("AIStatisticsTab")
        self.setAcceptDrops(True)
        self.setStyleSheet(self._STYLE)

        self._pdf_document = QPdfDocument(self)
        if view_model is None:
            raise TypeError("AIStatisticsTab requires a WorkspaceAIStatisticsViewModel")
        self._view_model = view_model
        self._view_model.state_changed.connect(self._render_view_state)
        # Workspace adapters emit pdf_changed when a PDF was imported through
        # the gateway (for example by the MCP bridge); the legacy view model
        # has no such signal.
        pdf_changed = getattr(self._view_model, "pdf_changed", None)
        if pdf_changed is not None:
            pdf_changed.connect(self._on_pdf_changed)
        self._view_model.progress_changed.connect(self._update_stage_progress)
        self._view_model.element_progress_changed.connect(
            self._update_agent3_progress_bar
        )
        self._view_model.operation_failed.connect(self._show_agent1_error)
        self._view_model.repair_plan_paused.connect(self._show_repair_plan_notice)
        self._view_model.information_recognition_failed.connect(
            self._show_agent2_error
        )
        self._pdf_path = self._view_model.state.pdf_path
        # The QPdfDocument already loaded by the upload path.  pdf_changed
        # skips reloading when the core import matches this document.
        self._loaded_pdf_path = _pdf_identity(self._pdf_path)
        self._stage_ai_completed = [False] * 4
        self._furthest_stage = self._view_model.state.furthest_stage
        self._upload_in_progress = False
        self._upload_cancelled = False
        self._pending_upload_path: Path | None = None
        self._pending_project_type = ""
        self._pending_eor = ""
        self._last_upload_success = False
        self._upload_dialog: UploadProgressDialog | None = None
        self._upload_timer = QTimer(self)
        self._upload_timer.setSingleShot(True)
        self._upload_timer.timeout.connect(self._complete_upload)
        self._agent3_elapsed_timer = QTimer(self)
        self._agent3_elapsed_timer.setInterval(1000)
        self._agent3_elapsed_timer.timeout.connect(
            self._update_agent3_progress_bar
        )
        self._agent3_started_at: float | None = None
        self._overall_preview_load: _OverallPreviewLoad | None = None
        self._starting_agent2 = False
        self._setup_ui()
        self._install_compatibility_aliases()
        TranslationManager.instance().language_changed.connect(
            lambda _locale: self._retranslate()
        )
        self._retranslate()

    @property
    def pdf_path(self) -> Path | None:
        return self._view_model.state.pdf_path

    @property
    def current_stage(self) -> int:
        return self._stage_stack.currentIndex()

    def _setup_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 16)
        root.setSpacing(12)

        toolbar = QHBoxLayout()
        self._page_title = QLabel()
        self._page_title.setObjectName("pageTitle")
        toolbar.addWidget(self._page_title)
        toolbar.addStretch()
        self._export_lynx_plus_button = QPushButton()
        self._export_lynx_plus_button.setObjectName("exportLynxPlusButton")
        self._export_lynx_plus_button.clicked.connect(
            self._export_lynx_plus_statistics
        )
        self._export_lynx_plus_button.hide()
        toolbar.addWidget(self._export_lynx_plus_button)
        self._upload_button = QPushButton()
        self._upload_button.clicked.connect(self._choose_pdf)
        toolbar.addWidget(self._upload_button)
        self._run_button = QPushButton()
        self._run_button.setObjectName("runAiModelButton")
        self._run_button.setEnabled(False)
        self._run_button.clicked.connect(self._run_ai_model)
        toolbar.addWidget(self._run_button)
        self._agent1_progress = QProgressBar()
        self._agent1_progress.setFixedWidth(150)
        self._agent1_progress.setTextVisible(True)
        self._agent1_progress.hide()
        toolbar.addWidget(self._agent1_progress)
        self._agent2_progress = QProgressBar()
        self._agent2_progress.setObjectName("agent2Progress")
        self._agent2_progress.setFixedWidth(150)
        self._agent2_progress.setTextVisible(True)
        self._agent2_progress.setFormat("Agent2 %v/%m")
        self._agent2_progress.hide()
        toolbar.addWidget(self._agent2_progress)
        self._agent3_progress = QProgressBar()
        self._agent3_progress.setMinimumWidth(320)
        self._agent3_progress.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )
        self._agent3_progress.setTextVisible(True)
        self._agent3_progress.hide()
        self._cancel_ai_button = QPushButton()
        self._cancel_ai_button.clicked.connect(
            self._view_model.cancel_ai_model
        )
        self._cancel_ai_button.hide()
        toolbar.addWidget(self._cancel_ai_button)
        root.addLayout(toolbar)
        # Keep progress on its own row so the action buttons can never cover
        # or squeeze Agent3's detailed status text.
        root.addWidget(self._agent3_progress)

        self._workflow_bar = WorkflowBar()
        self._workflow_bar.stage_clicked.connect(self._on_workflow_stage_clicked)
        root.addWidget(self._workflow_bar)

        self.page_classification_page = PageClassificationPage(self._pdf_document)
        self.page_classification_page.classification_changed.connect(
            self._on_page_classification_changed
        )
        self.info_recognition_page = InfoRecognitionPage()
        self.info_recognition_page.review_saved.connect(self._save_information_review)
        self.info_recognition_page.review_requirement_changed.connect(
            self._update_stage_actions
        )
        self.info_recognition_page.orientation_changed.connect(
            self._on_overall_site_orientation_changed
        )
        self.element_recognition_page = ElementRecognitionPage(
            submit_rename=self._view_model.replace_element_review,
        )
        self.element_recognition_page.review_changed.connect(
            self._view_model.replace_element_review
        )
        self.element_recognition_page.table_review_changed.connect(
            self._view_model.replace_element_result
        )
        self.element_recognition_page.result_review_changed.connect(
            self._view_model.replace_element_result
        )
        self.element_recognition_page.inv_settings_changed.connect(
            self._view_model.update_inv_recognition_settings
        )
        self.element_recognition_page.project_settings_changed.connect(
            self._view_model.update_project_recognition_settings
        )
        self.validation_page = ValidationPage()
        self.validation_page.import_to_count_requested.connect(
            self.import_to_count_requested.emit
        )
        self.validation_page.inv_activated.connect(self._open_inv_in_agent3)
        self.validation_page.node_activated.connect(self._open_node_in_agent3)
        self.pages = (
            self.page_classification_page,
            self.info_recognition_page,
            self.element_recognition_page,
            self.validation_page,
        )

        self._stage_stack = QStackedWidget()
        for page in self.pages:
            self._stage_stack.addWidget(page)
            if hasattr(page, "confirm_clicked"):
                page.confirm_clicked.connect(self._confirm_current_stage)
        root.addWidget(self._stage_stack, 1)
        self._update_stage_actions()

    def _update_stage_progress(self, completed: int, total: int) -> None:
        state = self._view_model.state
        if state.recognition_queued:
            return
        if state.information_recognition_running:
            bar = self._agent2_progress
        elif state.classification_running:
            bar = self._agent1_progress
        else:
            return
        bar.setRange(0, max(1, total))
        bar.setValue(completed)

    def _update_stage_actions(self) -> None:
        """Enable Run/Confirm based on PDF load and the active workflow page."""
        self._update_lynx_plus_export_button()
        if self._upload_in_progress:
            self._run_button.setEnabled(False)
            self._upload_button.setEnabled(False)
            for page in self.pages[:3]:
                page.confirm_button.setEnabled(False)
            return

        state = self._view_model.state
        ai_running = (
            state.classification_running
            or state.information_recognition_running
            or state.element_running
        )
        self._upload_button.setEnabled(not ai_running)
        self._run_button.setEnabled(state.run_enabled)
        if (
            state.current_stage == self._INFO_RECOGNITION_STAGE
            and state.info_recognition_retry
        ):
            self._run_button.setText(
                tr("ai_statistics.retry_button", "Retry AI Model")
            )
        else:
            self._run_button.setText(
                tr("ai_statistics.run_button", "Run AI Model")
            )
        self._agent1_progress.setVisible(
            state.classification_running
        )
        self._agent2_progress.setVisible(
            state.information_recognition_running
        )
        self._agent3_progress.setVisible(state.element_running)
        self._cancel_ai_button.setVisible(ai_running)
        if state.element_running and not state.recognition_queued:
            if self._agent3_started_at is None:
                self._agent3_started_at = monotonic()
                self._agent3_elapsed_timer.start()
            self._update_agent3_progress_bar()
        else:
            self._agent3_elapsed_timer.stop()
            self._agent3_started_at = None
            self._agent3_progress.setToolTip("")
        if state.classification_running:
            self._agent1_progress.setFormat("Agent1 %v/%m")
            total = max(1, state.progress_total)
            self._agent1_progress.setRange(0, total)
            self._agent1_progress.setValue(state.progress_completed)
        if state.information_recognition_running:
            self._agent2_progress.setFormat("Agent2 %v/%m")
            total = max(1, state.information_progress_total)
            self._agent2_progress.setRange(0, total)
            self._agent2_progress.setValue(
                state.information_progress_completed
            )
        if state.recognition_queued:
            label = tr("ai_statistics.queue.waiting", "Queued · {count} task(s) ahead").format(
                count=state.queue_position)
            for progress in (self._agent1_progress, self._agent2_progress, self._agent3_progress):
                progress.setRange(0, 1)
                progress.setValue(0)
                progress.setFormat(label)
        for index, page in enumerate(self.pages[:3]):
            enabled = state.confirm_enabled[index]
            if index == self._INFO_RECOGNITION_STAGE:
                enabled = enabled and (
                    not state.overall_site_extractions
                    or self.info_recognition_page.review_ready
                )
            page.confirm_button.setEnabled(enabled)

    def _update_agent3_progress_bar(self) -> None:
        state = self._view_model.state
        if not state.element_running:
            return
        if state.recognition_queued:
            self._agent3_progress.setRange(0, 1)
            self._agent3_progress.setValue(0)
            self._agent3_progress.setFormat(
                tr("ai_statistics.queue.waiting", "Queued · {count} task(s) ahead").format(count=state.queue_position))
            return
        labels = {
            "cab_tile": tr("ai_statistics.agent3_progress.cab_tile", "CAB tile inference"),
            "cluster_previews": tr("ai_statistics.agent3_progress.cluster_previews", "Cluster previews"),
            "lynx_geometry": tr("ai_statistics.agent3_progress.lynx_geometry", "LYNX geometry"),
            "node_ocr": tr("ai_statistics.agent3_progress.qwen_node_names", "Node names"),
            "lynx_regions": tr("ai_statistics.agent3_progress.lynx_regions", "LYNX regions"),
            "scale_recognition": tr("ai_statistics.agent3_progress.scale_recognition", "Scale recognition"),
            "cab_detection": tr("ai_statistics.agent3_progress.cab_detection", "CAB detection"),
            "rendering": tr(
                "ai_statistics.agent3_progress.rendering",
                "Render",
            ),
            "preparing": tr(
                "ai_statistics.agent3_progress.preparing",
                "Prepare",
            ),
            "table_recognition": tr(
                "ai_statistics.agent3_progress.table_recognition",
                "Table Recognition",
            ),
            "tracker_detection": tr(
                "ai_statistics.agent3_progress.tracker_detection",
                "Node YOLO",
            ),
            "box_detection": tr(
                "ai_statistics.agent3_progress.box_detection",
                "Box YOLO",
            ),
            "qwen_node_names": tr(
                "ai_statistics.agent3_progress.qwen_node_names",
                "Node names",
            ),
            "geometry": tr(
                "ai_statistics.agent3_progress.geometry",
                "Geometry",
            ),
            "finalizing": tr(
                "ai_statistics.agent3_progress.finalizing",
                "Finalize",
            ),
        }
        if state.element_progress_steps:
            percent = agent3_progress_percent(
                state.element_progress_steps, state.element_progress_active_tasks,
            )
        else:
            percent = 100 * state.progress_completed // max(1, state.progress_total)
        # The progress bar is hidden when the result has arrived and been committed.
        percent = min(percent, 99)
        elapsed = self._format_elapsed(
            monotonic() - self._agent3_started_at
            if self._agent3_started_at is not None
            else 0
        )
        elapsed_text = tr(
            "ai_statistics.agent3_progress.elapsed",
            "Time {elapsed}",
        ).format(elapsed=elapsed)
        self._agent3_progress.setRange(0, 100)
        self._agent3_progress.setValue(percent)
        # 只保留完成比例与耗时：当前任务明细在并行步骤间来回切换，文本宽度
        # 反复变化会让进度条跳动，而且这些明细已由悬浮提示（tooltip）给出。
        self._agent3_progress.setFormat(
            f"Agent3 · {percent}% · {elapsed_text}"
        )
        tooltip_text = progress_tooltip(state.element_progress_active_tasks, labels,
                                        state.element_progress_current_step)
        self._agent3_progress.setToolTip(tooltip_text)
        # Updating QWidget.toolTip() alone does not repaint an already-open
        # native tooltip. Re-show it while the pointer remains over the bar so
        # every Agent3 progress event is reflected immediately.
        if self._agent3_progress.underMouse():
            QToolTip.showText(
                QCursor.pos(),
                tooltip_text,
                self._agent3_progress,
                self._agent3_progress.rect(),
            )

    @staticmethod
    def _format_elapsed(seconds: float) -> str:
        total_seconds = max(0, int(seconds))
        hours, remainder = divmod(total_seconds, 3600)
        minutes, secs = divmod(remainder, 60)
        if hours:
            return f"{hours:d}:{minutes:02d}:{secs:02d}"
        return f"{minutes:02d}:{secs:02d}"

    def _save_information_review(self, results, checkpoint: bool) -> None:
        # Acknowledge the rendered draft without rebuilding/deleting the editor
        # that is currently emitting itemChanged. Keep original source metadata
        # and column mappings until a genuinely new result replaces the table.
        page = self.info_recognition_page
        previous = page._display_results
        page._display_results = tuple(results)
        try:
            self._view_model.update_overall_site_review(tuple(results), page.selected_orientation)
        except RuntimeError as exc:
            page._display_results = previous
            raise ValueError(str(exc)) from exc
        save_history = getattr(self._view_model, "save_history", None)
        if checkpoint and save_history is not None:
            try:
                save_history()
            except Exception as exc:
                QMessageBox.warning(self, tr("project_history.error", "Project History Error"), str(exc))

    def _is_confirm_enabled(
        self,
        index: int,
        stage: int,
        has_pdf: bool,
    ) -> bool:
        if not has_pdf or index != stage:
            return False
        if index == self._FIRST_RUN_STAGE:
            return self._stage_ai_completed[index]
        return True

    def _install_compatibility_aliases(self) -> None:
        """Keep the original phase-one attributes stable for callers/tests."""
        self._canvas_stack = self.page_classification_page.canvas_stack
        self._canvas_meta = self.page_classification_page.canvas_meta
        self._stage_titles = self._workflow_bar.stage_titles
        self._stage_badges = self._workflow_bar.stage_badges

    def set_current_stage(self, index: int) -> None:
        """Show one of the four workflow pages."""
        if not 0 <= index < len(self.pages):
            raise ValueError(f"Invalid workflow stage index: {index}")
        previous = self.current_stage
        self._view_model.set_current_stage(index)
        if index != previous:
            self.stage_changed.emit(index)
        state = self._view_model.state
        if (
            index == self._ELEMENT_RECOGNITION_STAGE
            and state.run_enabled
            and state.element_recognition_result is None
        ):
            self._run_ai_model()

    def _sync_workflow_navigation(self) -> None:
        self._workflow_bar.set_clickable_through(
            self._view_model.state.furthest_stage
        )

    def _on_workflow_stage_clicked(self, index: int) -> None:
        furthest_stage = self._view_model.state.furthest_stage
        if furthest_stage is None or index > furthest_stage:
            return
        try:
            self.set_current_stage(index)
        except RuntimeError as exc:
            QMessageBox.warning(self, tr("common.error", "Error"), str(exc))

    def _open_inv_in_agent3(self, comparison: ValidationInvComparison) -> None:
        """Return to Agent3 showing the INV page Agent4 compared."""

        self.set_current_stage(self._ELEMENT_RECOGNITION_STAGE)
        self.element_recognition_page.reveal_inv(
            comparison.inv_name,
            comparison.page,
            comparison.recognition_id,
        )

    def _open_node_in_agent3(self, comparison: ValidationNodeComparison) -> None:
        """Return to Agent3 selecting the Node Agent4 compared.

        A table-only comparison row has no structure Node; its page number
        still opens the drawing that produced the unmatched table row.
        """

        self.set_current_stage(self._ELEMENT_RECOGNITION_STAGE)
        self.element_recognition_page.reveal_node(
            comparison.inv_name,
            comparison.node_name,
            comparison.recognition_id,
            comparison.source.page_number,
        )

    def set_stage_status(
        self,
        index: int,
        translation_key: str,
        fallback: str,
    ) -> None:
        self._workflow_bar.set_status(index, translation_key, fallback)

    def _render_view_state(self) -> None:
        state = self._view_model.state
        self._pdf_path = state.pdf_path
        self._furthest_stage = state.furthest_stage
        self._stage_ai_completed = [
            status.fallback in {"result ready", "confirmed"}
            for status in state.stage_statuses
        ]
        if self._stage_stack.currentIndex() != state.current_stage:
            self._stage_stack.setCurrentIndex(state.current_stage)
        if state.active_stage is None:
            self._workflow_bar.clear_current_stage()
        else:
            self._workflow_bar.set_current_stage(state.active_stage)
        self._sync_workflow_navigation()
        for index, status in enumerate(state.stage_statuses):
            self.set_stage_status(index, status.translation_key, status.fallback)
        if state.page_classification is not None:
            self.page_classification_page.show_result(
                state.page_classification,
                state.pdf_path,
            )
            self._render_overall_preview(state)
        else:
            self._cancel_overall_preview_load()
            self.info_recognition_page.clear_results()
        # Metadata-only request: evaluating the full request here would render
        # every Array Layout page at high resolution on the GUI thread.
        self.element_recognition_page.set_request(
            self._view_model.workflow.element_recognition_request_metadata
        )
        self.element_recognition_page.set_result(
            state.element_recognition_result,
            (
                (
                    state.page_classification.page_images
                    if state.element_recognition_result is not None
                    else state.page_classification.cached_page_images()
                )
                if state.page_classification is not None
                else {}
            ),
            running=state.element_running,
        )
        self.validation_page.set_pdf_name(
            state.pdf_path.name if state.pdf_path is not None else None
        )
        self.validation_page.set_workflow_project_type(state.project_type)
        self.validation_page.set_report(
            self._view_model.workflow.snapshot.validation_report
        )
        self._update_page_title()
        self._update_stage_actions()

    @staticmethod
    def _overall_preview_images(state) -> dict[int, bytes]:
        classification = state.page_classification
        if classification is None:
            return {}
        page_type = DrawingPageType.OVERALL_LAYOUT.value
        images = classification.cached_images_for_type(page_type)
        if isinstance(classification.page_images, LazyPageImages):
            return images
        return classification.thumbnail_images_for_type(page_type) | images

    def _render_overall_preview(self, state) -> None:
        classification = state.page_classification
        if classification is None:
            return
        active = state.current_stage == self._INFO_RECOGNITION_STAGE
        load = self._overall_preview_load
        if load is not None and (
            not active or load.snapshot.page_classification is not classification
        ):
            self._cancel_overall_preview_load()
            load = None
        images = self._overall_preview_images(state) if active else None
        numbers = classification.available_page_numbers_for_type(
            DrawingPageType.OVERALL_LAYOUT.value
        )
        missing = images is not None and bool(numbers.difference(images))
        recognizing = self._starting_agent2 or state.information_recognition_running
        if missing and isinstance(classification.page_images, LazyPageImages):
            if load is None and not recognizing:
                workflow = self._view_model.workflow
                snapshot = workflow.snapshot
                if snapshot.page_classification is classification:
                    load = self._overall_preview_load = _OverallPreviewLoad(workflow, snapshot)
                    load.updated.connect(self._overall_preview_updated, Qt.ConnectionType.QueuedConnection)
                    QThreadPool.globalInstance().start(load.run)
        loading = missing and (
            recognizing or (load is not None and not load.finished)
        )
        self.info_recognition_page.show_results(
            images,
            state.overall_site_extractions,
            running=state.information_recognition_running,
            status=state.stage_statuses[1].fallback,
            orientation=state.overall_site_orientation,
            preview_loading=loading,
            preview_unavailable=missing and not loading,
        )

    @Slot(object)
    def _overall_preview_updated(self, load: _OverallPreviewLoad) -> None:
        if load is self._overall_preview_load:
            self._render_overall_preview(self._view_model.state)

    def _cancel_overall_preview_load(self) -> None:
        if self._overall_preview_load is not None:
            self._overall_preview_load.cancelled.set()
            self._overall_preview_load = None

    def _on_overall_site_orientation_changed(self, orientation: str | None) -> None:
        try:
            self._view_model.update_overall_site_orientation(orientation)
        except RuntimeError as exc:
            # Busy writes are deferred by the adapter. A non-retryable failure
            # restores the committed value without submitting another command.
            combo = self.info_recognition_page.orientation_combo
            with QSignalBlocker(combo):
                combo.setCurrentIndex(
                    combo.findData(self._view_model.state.overall_site_orientation)
                )
            QMessageBox.warning(self, tr("common.error", "Error"), str(exc))

    def _on_page_classification_changed(
        self,
        page_number: int,
        page_type: str,
    ) -> None:
        try:
            self._view_model.update_page_classification(page_number, page_type)
        except RuntimeError as exc:
            self.page_classification_page.restore_page_type(page_number)
            QMessageBox.warning(self, tr("common.error", "Error"), str(exc))

    def _choose_pdf(self, initial_path: str = "") -> None:
        if self._upload_in_progress or self._view_model.is_ai_running:
            return
        dialog = EorSelectionDialog(self, initial_path=initial_path)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self._pending_project_type = dialog.project_type
        self._pending_eor = dialog.eor
        if not self.load_pdf(dialog.file_path):
            self._clear_pending_drawing_context()

    def _show_upload_error(self, error: PdfUploadError) -> None:
        dialog = UploadFailedDialog(error, self)
        if dialog.exec() == UploadFailedDialog.DialogCode.Accepted:
            if dialog.retry_requested:
                self._choose_pdf()

    def _show_upload_ready(self, filename: str, page_count: int) -> None:
        dialog = UploadReadyDialog(filename, page_count, self)
        dialog.exec()

    def _open_upload_dialog(self, filename: str) -> None:
        self._close_upload_dialog()
        self._upload_dialog = UploadProgressDialog(filename, self)
        self._upload_dialog.cancelled.connect(self._cancel_upload)
        self._upload_dialog.show()

    def _close_upload_dialog(self) -> None:
        if self._upload_dialog is None:
            return
        dialog = self._upload_dialog
        self._upload_dialog = None
        dialog.cancelled.disconnect(self._cancel_upload)
        dialog.close_without_cancel()
        dialog.deleteLater()

    def _on_pdf_changed(self, path: str) -> None:
        """Reload the PDF preview when the workspace import changed the PDF.

        The upload path already loaded the document before calling
        ``load_pdf``; ``_loaded_pdf_path`` lets this handler skip that
        duplicate reload while still covering imports made by the bridge.
        """

        pdf_path = _pdf_identity(Path(path)) if path else None
        if pdf_path == self._loaded_pdf_path:
            if pdf_path is None:
                self.page_classification_page.show_empty()
            return
        if pdf_path is None:
            self._loaded_pdf_path = None
            self._pdf_document.close()
            self.page_classification_page.show_empty()
            return
        self._pdf_document.close()
        error, _page_count = load_pdf_document(self._pdf_document, pdf_path)
        if error is not None:
            # The gateway already validated the import; a Qt load failure is
            # a rendering problem, not a reason to show an upload dialog.
            self._loaded_pdf_path = None
            self.page_classification_page.show_empty()
            return
        self._loaded_pdf_path = pdf_path
        self.page_classification_page.set_pdf_loaded(pdf_path.name)

    def _adopt_history_pdf(self, document: QPdfDocument, path: Path) -> None:
        previous = self._pdf_document
        self._pdf_document = document
        self._loaded_pdf_path = _pdf_identity(path)
        self.page_classification_page.set_pdf_loaded(path.name, pdf_document=document)
        previous.close()
        previous.deleteLater()

    def _reset_pdf_state(self) -> None:
        self._view_model.clear_pdf()
        self._loaded_pdf_path = None
        self._pdf_document.close()
        self.page_classification_page.show_empty()
        self._render_view_state()

    def _restore_project_pdf_document(self) -> None:
        """A failed replacement must leave the committed project's preview usable."""
        self._pdf_document.close()
        path = self._view_model.workflow.snapshot.pdf_path
        self._loaded_pdf_path = _pdf_identity(path) if path is not None else None
        if path is not None:
            load_pdf_document(self._pdf_document, path)
        self._render_view_state()

    def _cancel_upload(self) -> None:
        if not self._upload_in_progress:
            return
        self._upload_cancelled = True
        if self._view_model.file_tasks.running:
            self._view_model.cancel_pdf_import()
            return
        self._upload_timer.stop()
        self._close_upload_dialog()
        self._upload_in_progress = False
        self._pending_upload_path = None
        self._clear_pending_drawing_context()
        if self._pdf_path is None:
            self.page_classification_page.show_empty()
        else:
            self.page_classification_page.set_pdf_loaded(self._pdf_path.name)
        self._update_stage_actions()
        self.upload_finished.emit()

    def _complete_upload(self) -> None:
        if self._upload_cancelled or self._pending_upload_path is None:
            return

        pdf_path = self._pending_upload_path
        project_type = self._pending_project_type
        eor = self._pending_eor
        self._clear_pending_drawing_context()
        try:
            self._view_model.load_pdf(
                pdf_path,
                0,
                project_type=project_type,
                eor=eor,
            )
        except Exception as exc:
            self._upload_in_progress = False
            self._pending_upload_path = None
            self._last_upload_success = False
            self._close_upload_dialog()
            self._update_stage_actions()
            if not self._upload_cancelled:
                QMessageBox.warning(self, tr("project_history.error", "Project History Error"), str(exc))
            self.upload_finished.emit()
            return
        self.page_classification_page.set_pdf_loaded(pdf_path.name)
        self._render_view_state()
        self._upload_in_progress = False
        self._pending_upload_path = None
        self._last_upload_success = True
        self._close_upload_dialog()
        self._update_page_title()
        self._update_stage_actions()
        self._show_upload_ready(pdf_path.name, self._view_model.state.page_count)
        self.pdf_loaded.emit(str(pdf_path))
        self.upload_finished.emit()

    def _start_upload(self, path: str | Path) -> bool:
        pdf_path = Path(path)
        pre_error = validate_pdf_path(pdf_path)
        if pre_error is not None:
            self._show_upload_error(pre_error)
            return False

        if self._upload_in_progress:
            project_type = self._pending_project_type
            eor = self._pending_eor
            self._cancel_upload()
            self._pending_project_type = project_type
            self._pending_eor = eor

        # Keep the committed project intact until the new import succeeds.
        self._upload_in_progress = True
        self._upload_cancelled = False
        self._pending_upload_path = pdf_path
        self._last_upload_success = False
        self._open_upload_dialog(pdf_path.name)
        self._update_stage_actions()
        self._upload_timer.start(0)
        return True

    def load_pdf(self, path: str | Path) -> bool:
        """Load *path* with uploading progress UI."""
        if not self._start_upload(path):
            return False
        loop = QEventLoop(self)
        self.upload_finished.connect(loop.quit, Qt.ConnectionType.QueuedConnection)
        try:
            if self._upload_in_progress:
                loop.exec()
        finally:
            self.upload_finished.disconnect(loop.quit)
            loop.deleteLater()
        return self._last_upload_success

    def load_pdf_for_tools(self, path: str | Path, *, project_type: str = "", eor: str = "") -> None:
        """Load through the shared ViewModel without modal upload dialogs."""
        if self._upload_in_progress or self._view_model.is_ai_running:
            raise RuntimeError("An upload or recognition task is already running.")
        if project_type not in PROJECT_TYPE_OPTIONS or eor not in EOR_OPTIONS:
            raise ValueError("Supply both a valid project_type and EOR when importing a PDF.")
        pdf_path = Path(path).resolve()
        error = validate_pdf_path(pdf_path)
        if error is not None:
            raise ValueError(str(error))
        self._view_model.load_pdf(pdf_path, 0, project_type=project_type, eor=eor)
        self.page_classification_page.set_pdf_loaded(pdf_path.name)
        self._render_view_state()
        self.pdf_loaded.emit(str(pdf_path))

    def _run_ai_model(self) -> None:
        """Run the AI implementation for the selected workflow stage."""
        state = self._view_model.state
        if not state.run_enabled or state.pdf_path is None:
            return
        if state.current_stage == self._FIRST_RUN_STAGE:
            self.page_classification_page.show_pdf(state.pdf_path.name)
        self._view_model.start_ai_model()

    def _show_repair_plan_notice(self, result: dict) -> None:
        blocked = result.get("blocked_batches") or [result.get("blocked_batch") or {}]
        pages = ", ".join(map(str, sorted({page for group in blocked for page in group.get("page_numbers", [])})))
        if pages:
            message = tr(
                "ai_statistics.repair_blocked_pages",
                "Repair paused on pages {pages}. This batch was not applied; details are available to the repair assistant.",
            ).format(pages=pages)
        else:
            message = tr(
                "ai_statistics.repair_paused",
                "Repair paused. Details are available to the repair assistant.",
            )
        logger.warning("Repair paused: %s", result.get("error", ""))
        notify = getattr(self.window(), "show_status_notice", None)
        if notify is not None:
            notify(message)

    def _show_agent1_error(self, message: str) -> None:
        if getattr(self, "_tool_session_active", False):
            return  # The workflow renders the error; the bridge reports it to Codex.
        QMessageBox.warning(
            self,
            tr("ai_statistics.ai_failed", "AI Recognition Failed"),
            message,
        )

    def _show_agent2_error(self, message: str) -> None:
        if getattr(self, "_tool_session_active", False):
            return
        dialog = QMessageBox(QMessageBox.Icon.Warning, tr(
            "ai_statistics.agent2_failed", "Information Recognition Failed",
        ), message, QMessageBox.StandardButton.Close, self)
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        dialog.setInformativeText(tr(
            "ai_statistics.agent2_partial_help",
            "Successful pages are kept. Review the classifications in Agent1 or retry the remaining pages.",
        ))
        review_button = dialog.addButton(
            tr("ai_statistics.agent2_review_classification", "Review Agent1 Classification"),
            QMessageBox.ButtonRole.ActionRole,
        )
        dialog.exec()
        if dialog.clickedButton() is review_button:
            self.set_current_stage(self._FIRST_RUN_STAGE)

    def _confirm_current_stage(self) -> None:
        try:
            self._confirm_reviewed_stage()
        except ValueError as exc:
            QMessageBox.warning(self,
                tr("ai_statistics.review_required", "Review Required"), str(exc))

    def _confirm_reviewed_stage(self) -> None:
        index = self.current_stage
        if index >= len(self.pages) - 1:
            return
        review_options = {}
        if index == self._FIRST_RUN_STAGE:
            review_options = prepare_classification_review(self, self._view_model)
            if review_options is None:
                return
        if (
            index == self._INFO_RECOGNITION_STAGE
            and self._view_model.state.overall_site_extractions
        ):
            page = self.info_recognition_page
            if page.selected_orientation is None:
                return
            editor = QApplication.focusWidget()
            if editor is not None and page.result_tree.isAncestorOf(editor):
                editor.clearFocus()
            tracker_edits = page.prepare_tracker_edit()
            results = tracker_edits if tracker_edits is not None else page.edited_extractions(
                include_tracker_edits=False,
            )
            if results != page._display_results:
                self._save_information_review(results, checkpoint=False)
            if tracker_edits is not None:
                page.finish_tracker_edit()
        self._starting_agent2 = index == self._FIRST_RUN_STAGE
        try:
            next_stage = self._view_model.confirm_current_stage(**review_options)
            if next_stage != index:
                self.stage_changed.emit(next_stage)
                state = self._view_model.state
                needs_result = (
                    (next_stage == self._INFO_RECOGNITION_STAGE and (
                        not state.overall_site_extractions or self._view_model.workflow.snapshot.overall_site_retry_pending
                    ))
                    or (
                        next_stage == self._ELEMENT_RECOGNITION_STAGE
                        and state.element_recognition_result is None
                    )
                )
                if needs_result and state.run_enabled:
                    self._run_ai_model()
        finally:
            self._starting_agent2 = False
        if index == self._FIRST_RUN_STAGE and next_stage == self._INFO_RECOGNITION_STAGE:
            self._render_overall_preview(self._view_model.state)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        urls = event.mimeData().urls()
        if len(urls) == 1:
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        path = event.mimeData().urls()[0].toLocalFile()
        event.acceptProposedAction()
        self._choose_pdf(path)

    def _update_lynx_plus_export_button(self) -> None:
        state = self._view_model.state
        visible = (
            state.current_stage == self._VALIDATION_STAGE
            and state.project_type == self._LYNX_PLUS_CLUSTER
        )
        self._export_lynx_plus_button.setVisible(visible)
        self._export_lynx_plus_button.setEnabled(
            visible
            and not self._upload_in_progress
            and self._view_model.workflow.snapshot.validation_report is not None
        )

    def _export_lynx_plus_statistics(self) -> None:
        self.validation_page.download_lynx_plus_statistics()

    def _clear_pending_drawing_context(self) -> None:
        self._pending_project_type = ""
        self._pending_eor = ""

    def _update_page_title(self) -> None:
        state = self._view_model.state
        if state.pdf_path is None:
            suffix = tr("ai_statistics.upload_button", "Upload PDF")
        elif state.active_stage is None:
            suffix = tr("ai_statistics.upload_button", "Upload PDF")
        else:
            key, fallback = WorkflowBar.STAGES[state.current_stage]
            suffix = tr(key, fallback)
        self._page_title.setText(
            f"{tr('tab.ai_statistics', 'AI Statistics')} / {suffix}"
        )

    def _retranslate(self) -> None:
        self._export_lynx_plus_button.setText(
            tr(
                "ai_statistics.validation.export_lynx_plus",
                "Export LYNX Plus Statistics",
            )
        )
        self._upload_button.setText(
            tr("ai_statistics.upload_button", "Upload PDF")
        )
        self._update_stage_actions()
        self._cancel_ai_button.setText(
            tr("ai_statistics.cancel_ai", "Cancel")
        )
        if self._view_model.state.element_running:
            self._update_agent3_progress_bar()
        self._workflow_bar.retranslate()
        for page in self.pages:
            page.retranslate()
        self._update_page_title()

    def closeEvent(self, event) -> None:
        if self._view_model.shutdown():
            self._cancel_overall_preview_load()
            event.accept()
        else:
            event.ignore()
