"""Page-classification stage view."""

from __future__ import annotations

from collections import Counter

from PySide6.QtCore import QPoint, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtPdf import QPdfDocument
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLayout,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .....application.ai_statistics import (
    DrawingPageType,
    PageClassification,
    PageClassificationResult,
    render_pdf_page_with_thumbnail,
)
from .....i18n import tr
from ...widgets import disable_combo_scroll
from ..widgets import PageImagePreview, WorkflowStagePage, panel_header


_PAGE_TYPES = tuple(item.value for item in DrawingPageType)
_PAGE_TYPE_TRANSLATIONS = {
    DrawingPageType.ARRAY_LAYOUT.value: (
        "ai_statistics.page_type.array_layout",
        "Array Layout",
    ),
    DrawingPageType.OVERALL_LAYOUT.value: (
        "ai_statistics.page_type.overall_layout",
        "Overall Layout",
    ),
    DrawingPageType.OTHER.value: (
        "ai_statistics.page_type.other",
        "Other",
    ),
    DrawingPageType.TYPICAL_DC_WIRING.value: (
        "ai_statistics.page_type.typical_dc_wiring",
        "Typical DC Wiring",
    ),
}


def _page_type_label(page_type: str) -> str:
    key, fallback = _PAGE_TYPE_TRANSLATIONS[page_type]
    return tr(key, fallback)


class ClickableThumbnailLabel(QLabel):
    """Thumbnail label that opens a larger page preview when clicked."""

    clicked = Signal()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


class PagePreviewDialog(QDialog):
    """Maximized PDF page preview with wheel zoom and left-button panning."""

    def __init__(
        self,
        page_number: int,
        pixmap: QPixmap,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(
            tr("ai_statistics.page_preview", "Page {number} Preview").format(
                number=page_number
            )
        )
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.resize(1100, 760)
        self.canvas = PageImagePreview(pixmap)
        self.canvas.setToolTip(
            tr(
                "ai_statistics.preview_interaction_tip",
                "Use the mouse wheel to zoom and drag with the left button to pan",
            )
        )
        QVBoxLayout(self).addWidget(self.canvas)


class SourceCategoryLabel(QLabel):
    """Compact source name with the full category available on hover."""

    def __init__(self, category: str) -> None:
        super().__init__()
        self._category_name = category.split("+", 1)[-1]
        self.setToolTip(category)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setStyleSheet("font-size: 9px; color: #94a3b8;")
        self.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(70)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.setText(self.fontMetrics().elidedText(
            self._category_name, Qt.TextElideMode.ElideRight, max(0, self.width())
        ))


class PageClassificationCard(QFrame):
    """One rendered PDF page and its editable Agent1 category."""

    category_changed = Signal(int, str)
    preview_requested = Signal(int)

    def __init__(
        self,
        page: PageClassification,
        thumbnail: QPixmap,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.page_number = page.page_number
        self._confidence = page.source.confidence
        self._source_category = str(
            page.source.raw.get("matched_category") or page.purpose or ""
        )
        self.setObjectName("classificationCard")
        self.setFixedWidth(180)
        self.setStyleSheet(
            "QFrame#classificationCard {"
            " background: #ffffff; border: 1px solid #dfe4ea;"
            " border-radius: 4px; }"
            "QFrame#classificationCard:hover { border-color: #4676f2; }"
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(5)

        preview = ClickableThumbnailLabel()
        preview.setObjectName("pageThumbnail")
        preview.setFixedSize(162, 112)
        preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        preview.setCursor(Qt.CursorShape.PointingHandCursor)
        preview.setToolTip(
            tr("ai_statistics.open_page_preview", "Click to enlarge")
        )
        preview.clicked.connect(
            lambda: self.preview_requested.emit(self.page_number)
        )
        preview.setStyleSheet(
            "background: #f8fafc; border: 1px solid #e2e8f0;"
        )
        if thumbnail.isNull():
            preview.setText(tr("ai_statistics.thumbnail_failed", "Preview unavailable"))
        else:
            preview.setPixmap(
                thumbnail.scaled(
                    preview.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        root.addWidget(preview)

        self.page_label = QLabel()
        self.page_label.setStyleSheet("font-weight: 600; color: #243447;")
        root.addWidget(self.page_label)

        self.category_combo = disable_combo_scroll(QComboBox())
        for page_type in _PAGE_TYPES:
            self.category_combo.addItem(_page_type_label(page_type), page_type)
        self.set_page_type(page.page_type)
        self.category_combo.currentIndexChanged.connect(
            lambda _index: self.category_changed.emit(
                self.page_number,
                str(self.category_combo.currentData()),
            )
        )
        root.addWidget(self.category_combo)

        self.meta = QLabel()
        self.meta.setObjectName("muted")
        self.meta.setStyleSheet("font-size: 10px; color: #94a3b8;")
        metadata_row = QHBoxLayout()
        metadata_row.setSpacing(6)
        metadata_row.addWidget(self.meta)
        self.source_category = SourceCategoryLabel(self._source_category)
        self.source_category.setObjectName("sourceCategory")
        metadata_row.addWidget(self.source_category, 1)
        root.addLayout(metadata_row)
        self.retranslate()

    def set_page_type(self, page_type: str) -> None:
        if self.category_combo.currentData() != page_type:
            with QSignalBlocker(self.category_combo):
                self.category_combo.setCurrentIndex(self.category_combo.findData(page_type))

    def retranslate(self) -> None:
        self.page_label.setText(
            tr("ai_statistics.page_number", "Page {number}").format(
                number=self.page_number
            )
        )
        current_page_type = self.category_combo.currentData()
        self.category_combo.blockSignals(True)
        for index in range(self.category_combo.count()):
            page_type = str(self.category_combo.itemData(index))
            self.category_combo.setItemText(index, _page_type_label(page_type))
        self.category_combo.setCurrentIndex(
            self.category_combo.findData(current_page_type)
        )
        self.category_combo.blockSignals(False)
        confidence_text = (
            f"{self._confidence:.0%}" if self._confidence is not None else "—"
        )
        self.meta.setText(
            tr(
                "ai_statistics.classification_confidence",
                "Confidence: {confidence}",
            ).format(confidence=confidence_text)
        )


class ResponsiveCardGrid(QWidget):
    """Reflow cards to use all available horizontal space."""

    CARD_WIDTH = 180
    SPACING = 10

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Preferred,
        )
        self._layout = QGridLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setHorizontalSpacing(self.SPACING)
        self._layout.setVerticalSpacing(self.SPACING)
        self._layout.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
        )
        self._cards: list[PageClassificationCard] = []
        self._column_count = 1

    @property
    def column_count(self) -> int:
        return self._column_count

    def set_cards(self, cards: list[PageClassificationCard]) -> None:
        if self._cards == cards:
            return
        self._cards = cards
        self._reflow(force=True)

    def _reflow(self, *, force: bool = False) -> None:
        available = max(self.CARD_WIDTH, self.width())
        columns = max(
            1,
            (available + self.SPACING)
            // (self.CARD_WIDTH + self.SPACING),
        )
        if not force and columns == self._column_count:
            return
        self._column_count = columns
        while self._layout.count():
            self._layout.takeAt(0)
        for index, card in enumerate(self._cards):
            moved = card.parentWidget() is not self
            self._layout.addWidget(
                card,
                index // columns,
                index % columns,
            )
            if moved:
                card.show()
        self.updateGeometry()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._reflow()


class CategoryCountsPanel(QFrame):
    """Right-hand summary that follows the reviewed classifications."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("panel")
        self.setFixedWidth(220)
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(9)

        self.title_label = QLabel()
        self.title_label.setObjectName("panelTitle")
        root.addWidget(self.title_label)

        self._value_labels: dict[str, QLabel] = {}
        self._name_labels: dict[str, QLabel] = {}
        for key in ("Total Pages", *_PAGE_TYPES):
            row = QFrame()
            row.setStyleSheet(
                "background: #f8fafc; border: 1px solid #edf1f5;"
                "border-radius: 4px;"
            )
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(10, 8, 10, 8)
            label = QLabel()
            label.setStyleSheet("color: #64748b; border: none;")
            value = QLabel("0")
            value.setStyleSheet(
                "font-weight: 700; color: #243447; border: none;"
            )
            row_layout.addWidget(label)
            row_layout.addStretch()
            row_layout.addWidget(value)
            root.addWidget(row)
            self._value_labels[key] = value
            self._name_labels[key] = label
        root.addStretch()
        self.retranslate()

    def set_counts(self, pages: tuple[PageClassification, ...]) -> None:
        counts = Counter(page.page_type for page in pages)
        self._value_labels["Total Pages"].setText(str(len(pages)))
        for page_type in _PAGE_TYPES:
            self._value_labels[page_type].setText(str(counts[page_type]))

    def retranslate(self) -> None:
        self.title_label.setText(
            tr("ai_statistics.category_counts", "Category Counts")
        )
        self._name_labels["Total Pages"].setText(
            tr("ai_statistics.total_pages", "Total Pages")
        )
        for page_type in _PAGE_TYPES:
            if page_type == DrawingPageType.OTHER.value:
                label = tr("ai_statistics.other_pages", "Other Pages")
            else:
                label = _page_type_label(page_type)
            self._name_labels[page_type].setText(label)


class PageClassificationPage(WorkflowStagePage):
    """Grouped Agent1 results with editable categories and PDF thumbnails."""

    CANVAS_EMPTY = 0
    CANVAS_PREVIEW = 1
    classification_changed = Signal(int, str)

    def __init__(
        self,
        pdf_document: QPdfDocument,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            "PageClassificationPage",
            "ai_statistics.page_classification.confirm",
            "Confirm Classification",
            parent,
        )
        self._pdf_document = pdf_document
        self._pdf_name: str | None = None
        self._pdf_path = None
        self._result: PageClassificationResult | None = None
        self._cards: dict[int, PageClassificationCard] = {}
        self._groups: dict[str, tuple[QFrame, QLabel, ResponsiveCardGrid]] = {}
        self._preview_dialog: PagePreviewDialog | None = None
        self._scroll_restore: tuple[int, tuple[int, int] | None] | None = None
        self._group_layout = None
        self._setup_ui()
        self.retranslate()

    def _setup_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        panel = QFrame()
        panel.setObjectName("panel")
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(0, 0, 0, 0)
        panel_layout.setSpacing(0)
        header, self.canvas_title, self.canvas_meta = panel_header()
        panel_layout.addWidget(header)

        self.canvas_stack = QStackedWidget()
        self.canvas_stack.addWidget(self._build_empty_state())
        self.canvas_stack.addWidget(self._build_result_view())
        panel_layout.addWidget(self.canvas_stack, 1)
        root.addWidget(panel, 1)
        self.append_confirm_footer(root)

    def _build_empty_state(self) -> QWidget:
        placeholder = QWidget()
        layout = QVBoxLayout(placeholder)
        self.canvas_empty = QLabel()
        self.canvas_empty.setObjectName("emptyHint")
        self.canvas_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.canvas_empty)
        return placeholder

    def _build_result_view(self) -> QWidget:
        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)

        self.results_scroll = QScrollArea()
        self.results_scroll.setWidgetResizable(True)
        self.results_scroll.setFrameShape(QFrame.Shape.NoFrame)
        scrollbar = self.results_scroll.verticalScrollBar()
        scrollbar.rangeChanged.connect(self._schedule_scroll_restore)
        scrollbar.actionTriggered.connect(self._clear_scroll_restore)
        scrollbar.sliderPressed.connect(self._clear_scroll_restore)
        self._groups_widget = QWidget()
        self._group_layout = QVBoxLayout(self._groups_widget)
        self._group_layout.setSizeConstraint(QLayout.SizeConstraint.SetMinAndMaxSize)
        self._group_layout.setContentsMargins(0, 0, 0, 0)
        self._group_layout.setSpacing(10)
        self._group_layout.addStretch()
        self.results_scroll.setWidget(self._groups_widget)
        layout.addWidget(self.results_scroll, 1)

        self.counts_panel = CategoryCountsPanel()
        layout.addWidget(self.counts_panel)
        return container

    def _clear_scroll_restore(self, *_args) -> None:
        self._scroll_restore = None

    def _schedule_scroll_restore(self, *_args) -> None:
        if self._scroll_restore is not None:
            QTimer.singleShot(0, self, self._restore_scroll_position)

    def _restore_scroll_position(self) -> None:
        if self._scroll_restore is None:
            return
        position, anchor = self._scroll_restore
        self._group_layout.activate()
        if anchor is not None:
            offset, page_number = anchor
            card = self._cards.get(page_number)
            if card is not None and card.isVisibleTo(self._groups_widget):
                position = card.mapTo(self._groups_widget, QPoint()).y() - offset
        self.results_scroll.verticalScrollBar().setValue(position)

    def _visible_scroll_anchor(
        self, old_types: dict[int, str], new_types: dict[int, str],
    ) -> tuple[int, int] | None:
        viewport = self.results_scroll.viewport()
        candidates = []
        for number, card in self._cards.items():
            if not card.isVisible() or old_types.get(number) != new_types.get(number):
                continue
            offset = card.mapTo(viewport, QPoint()).y()
            if offset + card.height() > 0:
                candidates.append((offset, number))
        return min(candidates, default=None)

    def _clear_groups(self) -> None:
        self._cards.clear()
        self._groups.clear()
        while self._group_layout.count():
            item = self._group_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()

    def _render_thumbnail(self, page_number: int) -> QPixmap:
        """Load the thumbnail Agent1 already produced for this page.

        Rasterizing a drawing page costs over a second, so the review grid
        never renders: a missing thumbnail shows the placeholder instead.
        """

        if self._result is None:
            return QPixmap()
        data = self._result.thumbnails.get(page_number)
        if not data:
            return QPixmap()
        pixmap = QPixmap()
        pixmap.loadFromData(data, "PNG")
        return pixmap

    def show_result(
        self,
        result: PageClassificationResult,
        pdf_path=None,
    ) -> None:
        pdf_path = self._pdf_path if pdf_path is None else pdf_path
        previous = self._result
        same_pdf = self._pdf_path == pdf_path
        if same_pdf and previous is result:
            return
        self._clear_scroll_restore()
        reuse_cards = (
            same_pdf
            and previous is not None
            and previous.thumbnails is result.thumbnails
            and len(previous.pages) == len(result.pages)
            and all(
                old is new or (
                    old.page_number == new.page_number
                    and old.source is new.source
                    and old.purpose == new.purpose
                    and old.page_type in _PAGE_TYPES
                    and new.page_type in _PAGE_TYPES
                )
                for old, new in zip(previous.pages, result.pages)
            )
        )
        scrollbar = self.results_scroll.verticalScrollBar()
        if same_pdf and previous is not None:
            old_types = {page.page_number: page.page_type for page in previous.pages}
            new_types = {page.page_number: page.page_type for page in result.pages}
            if old_types and old_types.keys() == new_types.keys():
                anchor = None
                if not reuse_cards or any(card.category_combo.hasFocus() for card in self._cards.values()):
                    # Keep the neighboring pages in view when the edited card moves.
                    anchor = self._visible_scroll_anchor(old_types, new_types)
                    self.results_scroll.setFocus(Qt.FocusReason.OtherFocusReason)
                self._scroll_restore = (scrollbar.value(), anchor)
        self._pdf_path = pdf_path
        self._result = result
        if not reuse_cards:
            self._clear_groups()
            self._build_groups()

        grouped = {page_type: [] for page_type in _PAGE_TYPES}
        for page in result.pages:
            if page.page_type not in grouped:
                continue
            card = self._cards.get(page.page_number)
            if card is None:
                card = PageClassificationCard(page, self._render_thumbnail(page.page_number))
                card.category_changed.connect(self.classification_changed)
                card.preview_requested.connect(self._open_page_preview)
                self._cards[page.page_number] = card
            else:
                card.set_page_type(page.page_type)
            grouped[page.page_type].append(card)

        for page_type, cards in grouped.items():
            group, count, grid = self._groups[page_type]
            grid.set_cards(cards)
            if count.property("pageCount") != len(cards):
                count.setProperty("pageCount", len(cards))
                count.setText(
                    tr("ai_statistics.pages_count", "{count} pages").format(count=len(cards))
                )
            group.setVisible(bool(cards))
        self.counts_panel.set_counts(result.pages)
        self.canvas_stack.setCurrentIndex(self.CANVAS_PREVIEW)
        if self._scroll_restore is None:
            scrollbar.setValue(0)
        else:
            self._restore_scroll_position()
            self._schedule_scroll_restore()

    def _build_groups(self) -> None:
        for page_type in _PAGE_TYPES:
            group = QFrame()
            group.setObjectName("classificationGroup")
            group.setStyleSheet(
                "QFrame#classificationGroup {"
                " background: #fbfcfe; border: 1px solid #e2e8f0;"
                " border-radius: 4px; }"
            )
            group_layout = QVBoxLayout(group)
            group_layout.setContentsMargins(10, 8, 10, 10)
            title_row = QHBoxLayout()
            title = QLabel(_page_type_label(page_type))
            title.setObjectName("classificationGroupTitle")
            title.setProperty("pageType", page_type)
            title.setStyleSheet("font-weight: 600; color: #334155;")
            count = QLabel()
            count.setObjectName("muted")
            title_row.addWidget(title)
            title_row.addStretch()
            title_row.addWidget(count)
            group_layout.addLayout(title_row)

            cards = ResponsiveCardGrid()
            margins = group_layout.contentsMargins()
            available_width = self._groups_widget.width() - margins.left() - margins.right()
            cards.resize(max(cards.CARD_WIDTH, available_width), cards.height())
            group_layout.addWidget(cards)
            self._group_layout.addWidget(group)
            self._groups[page_type] = (group, count, cards)
        self._group_layout.addStretch()

    def restore_page_type(self, page_number: int) -> None:
        if self._result is None:
            return
        card = self._cards.get(page_number)
        if card is not None:
            for page in self._result.pages:
                if page.page_number == page_number:
                    card.set_page_type(page.page_type)
                    break

    def _open_page_preview(self, page_number: int) -> None:
        pixmap = QPixmap()
        if self._result is not None:
            cached = self._result.page_images.get(page_number)
            if cached:
                pixmap.loadFromData(cached, "PNG")
        if pixmap.isNull() and self._pdf_path is not None:
            try:
                full, _thumbnail = render_pdf_page_with_thumbnail(
                    self._pdf_path,
                    page_number - 1,
                )
                pixmap.loadFromData(full, "PNG")
            except Exception:
                pixmap = QPixmap()
        if pixmap.isNull():
            pixmap = self._render_thumbnail(page_number)
        if pixmap.isNull():
            return
        dialog = PagePreviewDialog(page_number, pixmap, self)
        self._preview_dialog = dialog
        dialog.setWindowState(
            dialog.windowState() | Qt.WindowState.WindowMaximized
        )
        dialog.exec()
        self._preview_dialog = None

    def show_empty(self) -> None:
        self._clear_scroll_restore()
        self._pdf_name = None
        self._pdf_path = None
        self._result = None
        self.canvas_meta.setText(tr("ai_statistics.no_pdf", "No PDF loaded"))
        self.canvas_stack.setCurrentIndex(self.CANVAS_EMPTY)
        self.counts_panel.set_counts(())

    def set_pdf_loaded(self, filename: str, *, pdf_document: QPdfDocument | None = None) -> None:
        self._clear_scroll_restore()
        if pdf_document is not None:
            self._pdf_document = pdf_document
        self._pdf_name = filename
        self._result = None
        self.canvas_meta.setText(filename)
        self.canvas_stack.setCurrentIndex(self.CANVAS_EMPTY)

    def show_pdf(self, filename: str) -> None:
        self._pdf_name = filename
        self.canvas_meta.setText(filename)
        if self._result is not None:
            self.canvas_stack.setCurrentIndex(self.CANVAS_PREVIEW)

    def retranslate(self) -> None:
        self.canvas_title.setText(
            tr("ai_statistics.classification_preview", "Classification Preview")
        )
        self.canvas_empty.setText(
            tr("ai_statistics.empty_canvas", "Upload PDF to start")
        )
        if self._pdf_name is None:
            self.canvas_meta.setText(
                tr("ai_statistics.no_pdf", "No PDF loaded")
            )
        self.counts_panel.retranslate()
        for card in self.findChildren(PageClassificationCard):
            card.retranslate()
        for title in self.findChildren(QLabel, "classificationGroupTitle"):
            title.setText(_page_type_label(str(title.property("pageType"))))
        for count in self.findChildren(QLabel, "muted"):
            page_count = count.property("pageCount")
            if page_count is not None:
                count.setText(
                    tr("ai_statistics.pages_count", "{count} pages").format(
                        count=page_count
                    )
                )
        self.retranslate_confirm()
