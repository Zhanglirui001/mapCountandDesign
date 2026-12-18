"""Shared widgets for AI statistics workflow pages."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollBar,
    QVBoxLayout,
    QWidget,
)

from ....i18n import tr


class _DrawingScrollBar(QScrollBar):
    def wheelEvent(self, event) -> None:
        event.accept()


class DrawingPreview(QGraphicsView):
    """Drawing canvas with wheel zoom and left-button panning."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setHorizontalScrollBar(_DrawingScrollBar(Qt.Orientation.Horizontal, self))
        self.setVerticalScrollBar(_DrawingScrollBar(Qt.Orientation.Vertical, self))
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setBackgroundBrush(QBrush(QColor("#20242a")))

    def fit_page(self) -> None:
        if not self.sceneRect().isEmpty():
            self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y() or event.pixelDelta().y()
        if delta:
            factor = 1.2 if delta > 0 else 1 / 1.2
            self.scale(factor, factor)
        event.accept()


class PageImagePreview(DrawingPreview):
    """A page image that fits the viewport until the user starts zooming."""

    def __init__(self, pixmap: QPixmap, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._fit_on_resize = True
        policy = Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        self.setHorizontalScrollBarPolicy(policy)
        self.setVerticalScrollBarPolicy(policy)
        self.setFrameShape(QFrame.Shape.NoFrame)
        image = self._scene.addPixmap(pixmap)
        image.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self._scene.setSceneRect(image.boundingRect())
        self.fit_page()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._fit_on_resize:
            self.fit_page()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._fit_on_resize:
            self.fit_page()

    def wheelEvent(self, event) -> None:
        if self._fit_on_resize and (event.angleDelta().y() or event.pixelDelta().y()):
            self._fit_on_resize = False
            policy = Qt.ScrollBarPolicy.ScrollBarAsNeeded
            self.setHorizontalScrollBarPolicy(policy)
            self.setVerticalScrollBarPolicy(policy)
        super().wheelEvent(event)


def panel_header() -> tuple[QFrame, QLabel, QLabel]:
    """Build a standard panel header and return its title/meta labels."""
    header = QFrame()
    header.setObjectName("panelHeader")
    header.setFixedHeight(34)
    layout = QHBoxLayout(header)
    layout.setContentsMargins(10, 0, 10, 0)
    title = QLabel()
    title.setObjectName("panelTitle")
    meta = QLabel()
    meta.setObjectName("panelMeta")
    layout.addWidget(title)
    layout.addStretch()
    layout.addWidget(meta)
    return header, title, meta


def empty_panel() -> tuple[QFrame, QLabel, QLabel, QLabel]:
    """Build a standard panel containing a centered empty-state label."""
    panel = QFrame()
    panel.setObjectName("panel")
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(0)
    header, title, meta = panel_header()
    layout.addWidget(header)
    hint = QLabel()
    hint.setObjectName("emptyHint")
    hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
    layout.addWidget(hint, 1)
    return panel, title, meta, hint


class WorkflowStagePage(QWidget):
    """Workflow page with a bottom-right confirm action."""

    confirm_clicked = Signal()

    def __init__(
        self,
        object_name: str,
        confirm_key: str,
        confirm_fallback: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName(object_name)
        self._confirm_key = confirm_key
        self._confirm_fallback = confirm_fallback
        self.confirm_button = QPushButton()
        self.confirm_button.setObjectName("confirmButton")
        self.confirm_button.clicked.connect(self.confirm_clicked.emit)

    def append_confirm_footer(self, root: QVBoxLayout) -> None:
        footer = QHBoxLayout()
        footer.setContentsMargins(0, 8, 0, 0)
        footer.addStretch()
        footer.addWidget(self.confirm_button)
        root.addLayout(footer)

    def retranslate_confirm(self) -> None:
        self.confirm_button.setText(
            tr(self._confirm_key, self._confirm_fallback)
        )


class StagePlaceholder(QWidget):
    """Simple distinct placeholder used until a stage receives real results."""

    def __init__(self, object_name: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName(object_name)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.panel, self.title_label, self.meta_label, self.hint_label = (
            empty_panel()
        )
        layout.addWidget(self.panel)
