"""Searchable list of durable drawing projects."""
from datetime import datetime

from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QLineEdit, QTableWidget, QTableWidgetItem,
    QHeaderView, QPushButton, QMessageBox, QHBoxLayout, QLabel, QStackedWidget,
)
from ...i18n import tr


class ProjectHistoryTab(QWidget):
    PAGE_SIZE = 10
    _STYLE = """
        QWidget#projectHistoryTab { background: #ffffff; color: #334155; }
        QLineEdit#historySearch {
            background: #ffffff; color: #334155; border: 1px solid #dce1e7;
            border-radius: 4px; padding: 7px 12px; selection-background-color: #dbeafe;
        }
        QLineEdit#historySearch:focus { border-color: #5992ce; }
        QTableWidget#historyProjects {
            background: #ffffff; alternate-background-color: #ffffff;
            color: #334155; border: 1px solid #e2e5e9;
            gridline-color: #e8ebef; selection-background-color: #eff6ff;
            selection-color: #1e3a5f; font-size: 12px;
        }
        QTableWidget#historyProjects::item { padding: 0 12px; }
        QTableWidget#historyProjects QHeaderView::section {
            background: #f0f1f3; color: #374151; border: 0;
            border-right: 1px solid #e1e4e8; border-bottom: 1px solid #e1e4e8;
            padding: 12px 8px; font-weight: 600; font-size: 12px;
        }
        QWidget#historyActions { background: transparent; }
        QPushButton[historyAction="true"] {
            background: transparent; color: #2875bc; border: 0;
            padding: 6px 4px; font-size: 12px;
        }
        QPushButton[historyAction="true"]:hover { color: #165a98; text-decoration: underline; }
        QPushButton[historyAction="true"]:focus { border: 1px solid #93bce5; border-radius: 3px; }
        QPushButton#historyDelete:hover { color: #c24141; }
        QLabel#historyCount { color: #8a939f; font-size: 12px; }
        QLabel#historyEmpty { color: #7c8796; font-size: 13px; }
        QPushButton[historyPage="true"] {
            background: #ffffff; color: #64748b; border: 1px solid #e1e5ea;
            border-radius: 3px; min-width: 30px; min-height: 30px; padding: 0 3px;
        }
        QPushButton[historyPage="true"]:hover { background: #f1f6fb; border-color: #a8c6e3; }
        QPushButton[historyPage="true"]:checked { color: #2875bc; background: #eff6ff; border-color: #70a7d8; }
        QPushButton[historyPage="true"]:disabled { color: #c3c9d0; border-color: #edf0f3; }
    """

    def __init__(self, controller, return_to_project, parent=None):
        super().__init__(parent)
        self.controller = controller
        self.return_to_project = return_to_project
        self._page = 0
        self._rows = []
        self._rendered_project_id = None
        self.setObjectName("projectHistoryTab")
        self.setStyleSheet(self._STYLE)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 22)
        layout.setSpacing(18)
        self.search = QLineEdit()
        self.search.setObjectName("historySearch")
        self.search.setClearButtonEnabled(True)
        self.search.setMaximumWidth(380)
        self.search.setPlaceholderText(tr("project_history.search", "Search drawing filename..."))
        self.search.textChanged.connect(self._search_changed)
        layout.addWidget(self.search)
        self.table = QTableWidget(0, 6)
        self.table.setObjectName("historyProjects")
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.table.setWordWrap(False)
        self.table.setIconSize(QSize(20, 24))
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(52)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        header = self.table.horizontalHeader()
        header.setHighlightSections(False)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        for column, width in ((0, 128), (1, 164), (2, 164), (4, 108), (5, 212)):
            self.table.setColumnWidth(column, width)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        header.setMinimumSectionSize(100)

        self._content = QStackedWidget()
        self._content.addWidget(self.table)
        self.empty_label = QLabel()
        self.empty_label.setObjectName("historyEmpty")
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._content.addWidget(self.empty_label)
        layout.addWidget(self._content, 1)

        footer = QHBoxLayout()
        self.count_label = QLabel()
        self.count_label.setObjectName("historyCount")
        footer.addWidget(self.count_label)
        footer.addStretch()
        self._pager = QHBoxLayout()
        self._pager.setSpacing(6)
        footer.addLayout(self._pager)
        layout.addLayout(footer)
        self._pdf_icon = self._make_pdf_icon()
        self.retranslate()

    @staticmethod
    def _make_pdf_icon():
        pixmap = QPixmap(40, 48)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QColor("#d55b61"))
        painter.drawRoundedRect(5, 3, 29, 40, 3, 3)
        painter.fillRect(1, 22, 38, 17, QColor("#d55b61"))
        painter.setPen(Qt.GlobalColor.white)
        font = painter.font()
        font.setPixelSize(12)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(1, 22, 38, 17, Qt.AlignmentFlag.AlignCenter, "PDF")
        painter.end()
        return QIcon(pixmap)

    def retranslate(self):
        self.search.setPlaceholderText(tr("project_history.search", "Search drawing filename..."))
        self.table.setHorizontalHeaderLabels([
            "ID", tr("project_history.created", "Creation Date"),
            tr("project_history.updated", "Update Date"),
            tr("project_history.drawings", "Shop Drawings"),
            tr("project_history.status", "Status"), tr("project_history.action", "Action")])
        self.refresh()

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh(reuse_rows=True)

    def refresh(self, *_, reuse_rows=False):
        try:
            rows = self.controller.store.list(self.search.text())
            if (reuse_rows and rows == self._rows
                    and self.controller.project_id == self._rendered_project_id):
                return
            self._rows = rows
            self._page = min(self._page, max(0, (len(self._rows) - 1) // self.PAGE_SIZE))
            self._render_rows()
        except Exception as exc:
            self._error(exc)

    def _search_changed(self, *_):
        self._page = 0
        self.refresh()

    @staticmethod
    def _date(value):
        try:
            return datetime.fromisoformat(value).strftime("%Y-%m-%d %H:%M")
        except (TypeError, ValueError):
            return str(value)

    def _render_rows(self):
        self._rendered_project_id = self.controller.project_id
        start = self._page * self.PAGE_SIZE
        rows = self._rows[start:start + self.PAGE_SIZE]
        self.table.setUpdatesEnabled(False)
        try:
            self.table.clearContents()
            self.table.setRowCount(len(rows))
            for index, row in enumerate(rows):
                for column, key in enumerate(("id", "created_at", "updated_at", "drawing_name", "status")):
                    value = row[key]
                    if key.endswith("_at"):
                        value = self._date(value)
                    elif value == "Completed" and key == "status":
                        value = tr("project_history.completed", "Completed")
                    item = QTableWidgetItem(value)
                    item.setTextAlignment(Qt.AlignmentFlag.AlignVCenter | (
                        Qt.AlignmentFlag.AlignLeft if key == "drawing_name" else Qt.AlignmentFlag.AlignHCenter))
                    if key == "drawing_name":
                        item.setIcon(self._pdf_icon)
                        item.setToolTip(value)
                    elif key.endswith("_at"):
                        item.setToolTip(row[key][:19].replace("T", " "))
                    self.table.setItem(index, column, item)
                actions = QWidget()
                actions.setObjectName("historyActions")
                buttons = QHBoxLayout(actions)
                buttons.setContentsMargins(12, 0, 12, 0)
                buttons.setSpacing(16)
                buttons.setAlignment(Qt.AlignmentFlag.AlignCenter)
                current = row["id"] == self.controller.project_id
                view = QPushButton(tr("project_history.continue", "Continue Project") if current else tr("project_history.view", "View"))
                view.setObjectName("historyView")
                view.clicked.connect(lambda _=False, pid=row["id"]: self._resume(pid))
                delete = QPushButton(tr("project_history.delete", "Delete"))
                delete.setObjectName("historyDelete")
                delete.clicked.connect(lambda _=False, pid=row["id"]: self._delete(pid))
                for button in (view, delete):
                    button.setProperty("historyAction", True)
                    button.setCursor(Qt.CursorShape.PointingHandCursor)
                    buttons.addWidget(button)
                self.table.setCellWidget(index, 5, actions)
        finally:
            self.table.setUpdatesEnabled(True)
        self._content.setCurrentIndex(0 if rows else 1)
        self.empty_label.setText(
            tr("project_history.no_matches", "No drawings match your search.") if self.search.text()
            else tr("project_history.empty", "No saved projects yet. Import a drawing to get started."))
        self.count_label.setText(tr("project_history.range", "{first}\u2013{last} of {total} projects").format(
            first=start + 1 if rows else 0, last=start + len(rows), total=len(self._rows)))
        self._render_pager()

    def _render_pager(self):
        while self._pager.count():
            widget = self._pager.takeAt(0).widget()
            widget.hide()
            widget.deleteLater()
        pages = max(1, (len(self._rows) + self.PAGE_SIZE - 1) // self.PAGE_SIZE)

        def add(text, target, label, *, enabled=True, current=False):
            button = QPushButton(text)
            button.setProperty("historyPage", True)
            button.setAccessibleName(label)
            button.setToolTip(label)
            button.setEnabled(enabled)
            button.setCheckable(current)
            button.setChecked(current)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(lambda _=False, page=target: self._change_page(page))
            self._pager.addWidget(button)

        add("\u00ab", 0, tr("project_history.first_page", "First page"), enabled=self._page > 0)
        add("\u2039", self._page - 1, tr("project_history.previous_page", "Previous page"), enabled=self._page > 0)
        first = max(0, min(self._page - 2, pages - 5))
        for page in range(first, min(pages, first + 5)):
            add(str(page + 1), page, tr("project_history.page", "Page {page}").format(page=page + 1),
                current=page == self._page)
        add("\u203a", self._page + 1, tr("project_history.next_page", "Next page"), enabled=self._page < pages - 1)
        add("\u00bb", pages - 1, tr("project_history.last_page", "Last page"), enabled=self._page < pages - 1)

    def _change_page(self, page):
        pages = max(1, (len(self._rows) + self.PAGE_SIZE - 1) // self.PAGE_SIZE)
        self._page = max(0, min(page, pages - 1))
        self._render_rows()
        self.table.scrollToTop()

    def _resume(self, project_id):
        if project_id == self.controller.project_id:
            self.return_to_project()
            return
        if self.controller.ai.is_ai_running:
            answer = QMessageBox.question(self, tr("project_history.title", "History Projects"), tr(
                "project_history.switch_prompt",
                "Another project is currently running. To continue, the current process must be stopped. "
                "Any unsaved progress from the current process will be discarded. Do you want to proceed?"),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                return
        try:
            self.controller.resume(project_id)
            self.return_to_project()
        except Exception as exc:
            self._error(exc)

    def _delete(self, project_id):
        if QMessageBox.question(self, tr("project_history.delete", "Delete"), tr(
                "project_history.delete_prompt", "This will be deleted forever. Do you want to proceed?"),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        try:
            self.controller.delete(project_id)
            self.refresh()
        except Exception as exc:
            self._error(exc)

    def _error(self, exc):
        QMessageBox.warning(self, tr("project_history.error", "Project History Error"), str(exc))
