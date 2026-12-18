"""Upload dialog that collects Project Type, EOR, and a drawing PDF."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QDragEnterEvent, QDragLeaveEvent, QDropEvent
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .....application.ai_statistics.models import EOR_OPTIONS, PROJECT_TYPE_OPTIONS
from .....i18n import tr
from ...widgets import disable_combo_scroll


class EorSelectionDialog(QDialog):
    """Require Project Type and EOR, then accept one PDF."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        initial_path: str = "",
    ) -> None:
        super().__init__(parent)
        self._file_path = ""
        self._pressed_on_zone = False
        self.setModal(True)
        self.setMinimumSize(560, 360)
        self._setup_ui()
        self._apply_style()
        self.retranslate()
        if initial_path and _is_pdf(initial_path):
            self._set_file_path(initial_path)

    @property
    def project_type(self) -> str:
        return _combo_value(self._project_type_combo)

    @property
    def eor(self) -> str:
        return _combo_value(self._eor_combo)

    @property
    def file_path(self) -> str:
        return self._file_path

    def _setup_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 22, 28, 20)
        root.setSpacing(16)

        self._project_type_combo = self._choice_combo(PROJECT_TYPE_OPTIONS)
        self._eor_combo = self._choice_combo(EOR_OPTIONS)
        self._project_type_label = QLabel()
        self._eor_label = QLabel()
        self._project_type_label.setTextFormat(Qt.TextFormat.RichText)
        self._eor_label.setTextFormat(Qt.TextFormat.RichText)
        self._project_type_label.setMinimumWidth(130)
        self._eor_label.setMinimumWidth(130)

        project_row = QHBoxLayout()
        project_row.setSpacing(16)
        project_row.addWidget(self._project_type_label)
        project_row.addWidget(self._project_type_combo)
        project_row.addStretch()
        root.addLayout(project_row)

        eor_row = QHBoxLayout()
        eor_row.setSpacing(16)
        eor_row.addWidget(self._eor_label)
        eor_row.addWidget(self._eor_combo)
        eor_row.addStretch()
        root.addLayout(eor_row)

        self._drop_zone = QFrame()
        self._drop_zone.setObjectName("dropZone")
        self._drop_zone.setAcceptDrops(True)
        self._drop_zone.setMinimumHeight(150)
        self._drop_zone.installEventFilter(self)
        drop_layout = QVBoxLayout(self._drop_zone)
        drop_layout.setContentsMargins(16, 16, 16, 16)
        self._drop_label = QLabel()
        self._drop_label.setObjectName("dropHint")
        self._drop_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._drop_label.setWordWrap(True)
        self._drop_label.setTextFormat(Qt.TextFormat.RichText)
        self._drop_label.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents,
            True,
        )
        drop_layout.addWidget(self._drop_label)
        root.addWidget(self._drop_zone)

        self._error_label = QLabel()
        self._error_label.setObjectName("formError")
        self._error_label.setWordWrap(True)
        self._error_label.hide()
        root.addWidget(self._error_label)

        actions = QHBoxLayout()
        actions.addStretch()
        self._ok_button = QPushButton()
        self._ok_button.setObjectName("primaryButton")
        self._ok_button.setDefault(True)
        self._ok_button.clicked.connect(self._confirm)
        actions.addWidget(self._ok_button)
        root.addLayout(actions)

        self._project_type_combo.currentIndexChanged.connect(self._clear_error)
        self._eor_combo.currentIndexChanged.connect(self._clear_error)

    def eventFilter(self, watched, event) -> bool:
        if watched is self._drop_zone:
            if isinstance(event, QDragEnterEvent):
                self._drag_enter(event)
                return True
            if isinstance(event, QDragLeaveEvent):
                self._set_drop_active(False)
                return True
            if isinstance(event, QDropEvent):
                self._pressed_on_zone = False
                self._drop(event)
                return True
            if (
                event.type() == QEvent.Type.MouseButtonPress
                and event.button() == Qt.MouseButton.LeftButton
            ):
                self._pressed_on_zone = True
                return True
            if (
                event.type() == QEvent.Type.MouseButtonRelease
                and event.button() == Qt.MouseButton.LeftButton
            ):
                pressed = self._pressed_on_zone
                self._pressed_on_zone = False
                if pressed:
                    self._browse()
                return True
        return super().eventFilter(watched, event)

    def _choice_combo(self, options: tuple[str, ...]) -> QComboBox:
        combo = disable_combo_scroll(QComboBox())
        combo.setObjectName("choiceCombo")
        for option in options:
            combo.addItem(option, option)
        combo.setCurrentIndex(-1)
        return combo

    def _drag_enter(self, event: QDragEnterEvent) -> None:
        if _pdf_from_mime(event.mimeData()) is not None:
            event.acceptProposedAction()
            self._set_drop_active(True)
            return
        event.ignore()

    def _drop(self, event: QDropEvent) -> None:
        self._set_drop_active(False)
        path = _pdf_from_mime(event.mimeData())
        if path is None:
            event.ignore()
            return
        self._set_file_path(path)
        event.acceptProposedAction()

    def _browse(self) -> None:
        path, _selected_filter = QFileDialog.getOpenFileName(
            self,
            tr("ai_statistics.upload_dialog", "Select Drawing PDF"),
            "",
            tr("ai_statistics.pdf_filter", "PDF Files (*.pdf)"),
        )
        if path and _is_pdf(path):
            self._set_file_path(path)

    def _set_file_path(self, path: str) -> None:
        self._file_path = path
        self._drop_label.setText(Path(path).name)
        self._mark_invalid(self._drop_zone, False)
        self._clear_error()

    def _set_drop_active(self, active: bool) -> None:
        self._drop_zone.setProperty("drag", "true" if active else "false")
        _polish(self._drop_zone)

    def _confirm(self) -> None:
        missing_type = self.project_type not in PROJECT_TYPE_OPTIONS
        missing_eor = self.eor not in EOR_OPTIONS
        missing_file = not _is_pdf(self._file_path)
        self._mark_invalid(self._project_type_combo, missing_type)
        self._mark_invalid(self._eor_combo, missing_eor)
        self._mark_invalid(self._drop_zone, missing_file)
        messages: list[str] = []
        if missing_type or missing_eor:
            messages.append(
                tr(
                    "ai_statistics.eor_selection.required",
                    "Project Type and EOR are required.",
                )
            )
        if missing_file:
            messages.append(
                tr(
                    "ai_statistics.eor_selection.file_required",
                    "Choose a PDF file to upload.",
                )
            )
        if messages:
            self._error_label.setText(" ".join(messages))
            self._error_label.show()
            return
        self.accept()

    def _clear_error(self) -> None:
        self._error_label.hide()
        self._error_label.clear()

    def _mark_invalid(self, widget: QWidget, invalid: bool) -> None:
        widget.setProperty("invalid", "true" if invalid else "false")
        _polish(widget)

    def _empty_drop_text(self) -> str:
        action = (
            '<span style="color:#1677ff">'
            + tr("ai_statistics.eor_selection.click_to_upload", "click to upload")
            + "</span>"
        )
        return tr(
            "ai_statistics.eor_selection.drop_hint",
            "Drop files here or {action}",
        ).format(action=action)

    def _required_label(self, text: str) -> str:
        return f'<span style="color:#ff4d4f">*</span> {text}'

    def retranslate(self) -> None:
        self.setWindowTitle(
            tr("ai_statistics.eor_selection.title", "EOR Selection")
        )
        self._project_type_label.setText(
            self._required_label(
                tr("ai_statistics.eor_selection.project_type", "Project Type")
            )
        )
        self._eor_label.setText(
            self._required_label(tr("ai_statistics.eor_selection.eor", "EOR"))
        )
        placeholder = tr("ai_statistics.eor_selection.placeholder", "Select")
        self._project_type_combo.setPlaceholderText(placeholder)
        self._eor_combo.setPlaceholderText(placeholder)
        if not self._file_path:
            self._drop_label.setText(self._empty_drop_text())
        self._ok_button.setText(tr("common.ok", "OK"))

    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QDialog {
                background: #ffffff;
            }
            QLabel {
                color: #243447;
                font-size: 13px;
            }
            QComboBox#choiceCombo {
                min-width: 240px;
                min-height: 32px;
                padding: 0 8px;
                border: 1px solid #d9d9d9;
                border-radius: 4px;
                background: #ffffff;
                color: #243447;
            }
            QComboBox#choiceCombo[invalid="true"] {
                border: 1px solid #ff4d4f;
            }
            QFrame#dropZone {
                background: #fafafa;
                border: 1px dashed #d9d9d9;
                border-radius: 4px;
            }
            QFrame#dropZone[drag="true"] {
                background: #f2f6ff;
                border: 1px dashed #4676f2;
            }
            QFrame#dropZone[invalid="true"] {
                border: 1px dashed #ff4d4f;
            }
            QLabel#dropHint {
                color: #64748b;
                font-size: 13px;
            }
            QLabel#formError {
                color: #ff4d4f;
                font-size: 12px;
            }
            QPushButton#primaryButton {
                min-width: 72px;
                min-height: 32px;
                padding: 0 16px;
                border: 1px solid #3a66d8;
                border-radius: 4px;
                background: #4676f2;
                color: #ffffff;
                font-weight: 600;
            }
            QPushButton#primaryButton:hover {
                background: #3a66d8;
            }
            """
        )


def _combo_value(combo: QComboBox) -> str:
    if combo.currentIndex() < 0:
        return ""
    value = combo.currentData()
    return "" if value is None else str(value)


def _is_pdf(path: str) -> bool:
    return bool(path) and Path(path).suffix.lower() == ".pdf"


def _pdf_from_mime(mime) -> str | None:
    urls = mime.urls()
    if len(urls) != 1:
        return None
    path = urls[0].toLocalFile()
    if not _is_pdf(path):
        return None
    return path


def _polish(widget: QWidget) -> None:
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    widget.update()
