"""Node-Box relation and measured CAB editors used by the Agent3 review page."""

from __future__ import annotations

from dataclasses import replace
from math import isclose, isfinite
from uuid import uuid4

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .....application.ai_statistics.models import (
    BoxDraft,
    ClusterDraft,
    SourceReference,
)
from .....application.formatting import format_measurement, quantize_measurement
from .....models.length import Length, LengthError
from .....i18n import tr
from ...widgets import disable_combo_scroll


def text(key, fallback):
    return tr("ai_statistics.lynx." + key, fallback)


def _field_text(value):
    """Show a measured field with bounded decimals; lengths stay expressions."""

    if value is None:
        return ""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return format_measurement(value)
    return str(value)


class LynxRelationEditor(QWidget):
    saved = Signal(int, object, object)
    entity_selected = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.inv = None
        self.inv_index = -1
        self._clusters = []
        self._tables = []
        layout = QVBoxLayout(self)
        self.hint = QLabel()
        # Same empty-state type style as Node Properties (`QLabel#emptyHint`).
        self.hint.setObjectName("emptyHint")
        self.hint.setWordWrap(True)
        self.hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.hint, 1)
        self.tabs = QTabWidget()
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.tabs, 1)
        layout.addWidget(self.summary)
        actions = QHBoxLayout()
        self.add_cluster = QPushButton()
        self.add_box = QPushButton()
        self.save_button = QPushButton()
        for button in (self.add_cluster, self.add_box, self.save_button):
            actions.addWidget(button)
        layout.addLayout(actions)
        self.add_cluster.clicked.connect(self._add_cluster)
        self.add_box.clicked.connect(self._add_box)
        self.save_button.clicked.connect(self._save)
        self.tabs.currentChanged.connect(self._select_cluster)
        self.retranslate()
        self._update_hint()

    def retranslate(self):
        self.hint.setText(
            text(
                "select_relation_node",
                "Select a node to view Node–Box relation information.",
            )
        )
        self.add_cluster.setText(text("add_cluster", "Add Cluster"))
        self.add_box.setText(text("add_box", "Add Box"))
        self.save_button.setText(text("save", "Save"))
        for table in self._tables:
            table.setHorizontalHeaderLabels(
                ["#", "Node", "Box", text("action", "Action")]
            )

    def set_context(self, inv_index, inv):
        if self.inv is inv and self.inv_index == inv_index:
            return
        self.inv, self.inv_index = inv, inv_index
        self._clusters = list(inv.clusters) if inv else []
        self._update_hint()
        self._render()

    def _update_hint(self):
        has_context = self.inv is not None
        self.hint.setVisible(not has_context)
        self.tabs.setVisible(has_context)
        self.summary.setVisible(has_context)
        # Keep the placeholder enabled so it uses the same type style as the
        # Node Properties empty hint. Only the editors are inert without a node.
        for button in (self.add_cluster, self.add_box, self.save_button):
            button.setEnabled(has_context)

    def _render(self, mapping=None):
        current = self.tabs.currentIndex()
        self.tabs.blockSignals(True)
        while self.tabs.count():
            widget = self.tabs.widget(0)
            self.tabs.removeTab(0)
            widget.deleteLater()
        self._tables = []
        if self.inv is None:
            self.summary.setText("")
            self.tabs.blockSignals(False)
            return
        if mapping is None:
            mapping = {
                node.associated_box_id: i
                for i, node in enumerate(self.inv.nodes)
                if node.associated_box_id
            }
        for cluster in self._clusters:
            table = QTableWidget(len(cluster.boxes), 4)
            table.setHorizontalHeaderLabels(
                ["#", "Node", "Box", text("action", "Action")]
            )
            table.horizontalHeader().setSectionResizeMode(
                QHeaderView.ResizeMode.Stretch
            )
            table.verticalHeader().setVisible(False)
            for column in (0, 2, 3):
                table.horizontalHeader().setSectionResizeMode(
                    column, QHeaderView.ResizeMode.ResizeToContents
                )
            for row, box in enumerate(cluster.boxes):
                number = QTableWidgetItem(str(row + 1))
                number.setFlags(number.flags() & ~Qt.ItemFlag.ItemIsEditable)
                table.setItem(row, 0, number)
                combo = disable_combo_scroll(QComboBox())
                combo.setEditable(True)
                combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
                combo.addItem(text("no_linked_node", "No linked Node"), None)
                for i, node in enumerate(self.inv.nodes):
                    combo.addItem(node.name, i)
                combo.setCurrentIndex(combo.findData(mapping.get(box.recognition_id)))
                combo.setProperty("acceptedIndex", combo.currentIndex())
                combo.currentIndexChanged.connect(
                    lambda _index, combo=combo: self._node_selection_changed(combo)
                )
                table.setCellWidget(row, 1, combo)
                table.setItem(row, 2, QTableWidgetItem(box.name))
                actions = QWidget()
                buttons = QHBoxLayout(actions)
                buttons.setContentsMargins(0, 0, 0, 0)
                unlink = QPushButton(text("unlink", "Unlink"))
                delete = QPushButton(text("delete_box", "Delete Box"))
                unlink.clicked.connect(
                    lambda _checked=False, combo=combo: combo.setCurrentIndex(0)
                )
                delete.clicked.connect(
                    lambda _checked=False, box_id=box.recognition_id: self._delete_box(
                        box_id
                    )
                )
                buttons.addWidget(unlink)
                buttons.addWidget(delete)
                table.setCellWidget(row, 3, actions)
            table.cellClicked.connect(
                lambda row, _column, cluster=cluster: self.entity_selected.emit(
                    cluster.boxes[row].recognition_id
                )
            )
            self._tables.append(table)
            self.tabs.addTab(table, cluster.name)
        self.tabs.setCurrentIndex(max(0, min(current, self.tabs.count() - 1)))
        self.tabs.blockSignals(False)
        names = [
            node.name
            for i, node in enumerate(self.inv.nodes)
            if i not in mapping.values()
        ]
        self.summary.setText(
            text("unmatched_nodes", "Unmatched Nodes")
            + ": "
            + (", ".join(names) if names else "—")
        )

    def _node_selection_changed(self, selected):
        value = selected.currentData()
        if value is None:
            selected.setProperty("acceptedIndex", selected.currentIndex())
            return
        others = [
            table.cellWidget(row, 1)
            for table in self._tables
            for row in range(table.rowCount())
            if table.cellWidget(row, 1) is not selected
            and table.cellWidget(row, 1).currentData() == value
        ]
        if others:
            answer = QMessageBox.question(
                self,
                text("relation", "Node–Box Relation"),
                text(
                    "replace_relation",
                    "This Node already has a Box. Move its relation to this Box?",
                ),
            )
            if answer != QMessageBox.StandardButton.Yes:
                with QSignalBlocker(selected):
                    selected.setCurrentIndex(selected.property("acceptedIndex"))
                return
            for combo in others:
                combo.setCurrentIndex(0)
        selected.setProperty("acceptedIndex", selected.currentIndex())

    def _collect(self, validate=True):
        clusters = []
        mapping = {}
        for cluster, table in zip(self._clusters, self._tables):
            boxes = []
            names = set()
            for row, box in enumerate(cluster.boxes):
                name = table.item(row, 2).text().strip()
                if validate and (not name or name.casefold() in names):
                    raise ValueError(
                        text(
                            "unique_box_names",
                            "Box names must be non-empty and unique within a Cluster.",
                        )
                    )
                names.add(name.casefold())
                boxes.append(replace(box, name=name))
                combo = table.cellWidget(row, 1)
                ni = combo.currentData()
                if ni is not None:
                    if validate and ni in mapping.values():
                        raise ValueError(
                            text(
                                "one_box_per_node",
                                "Each Node can be related to only one Box.",
                            )
                        )
                    if validate and combo.currentText() != self.inv.nodes[ni].name:
                        raise ValueError(text("select_node", "Select a node"))
                    mapping[box.recognition_id] = ni
            clusters.append(replace(cluster, boxes=tuple(boxes)))
        return clusters, mapping

    def _add_cluster(self):
        if self.inv is None:
            return
        self._clusters, mapping = self._collect(False)
        number = 1
        while f"Cluster{number}" in {cluster.name for cluster in self._clusters}:
            number += 1
        self._clusters.append(
            ClusterDraft(
                f"Cluster{number}",
                f"manual:cluster:{uuid4().hex}",
                source=SourceReference(page_number=self.inv.page),
            )
        )
        self._render(mapping)
        self.tabs.setCurrentIndex(self.tabs.count() - 1)

    def _add_box(self):
        if not self._clusters:
            self._add_cluster()
        if self.inv is None:
            return
        self._clusters, mapping = self._collect(False)
        index = max(0, self.tabs.currentIndex())
        cluster = self._clusters[index]
        number = 1
        while f"Box{number}" in {box.name for box in cluster.boxes}:
            number += 1
        box = BoxDraft(
            f"Box{number}",
            f"manual:box:{uuid4().hex}",
            SourceReference(page_number=self.inv.page, source="manual"),
            manual=True,
        )
        self._clusters[index] = replace(cluster, boxes=(*cluster.boxes, box))
        self._render(mapping)

    def _delete_box(self, box_id):
        self._clusters, mapping = self._collect(False)
        self._clusters = [
            replace(
                cluster,
                boxes=tuple(
                    box for box in cluster.boxes if box.recognition_id != box_id
                ),
            )
            for cluster in self._clusters
        ]
        mapping.pop(box_id, None)
        self._render(mapping)

    def _select_cluster(self, index):
        if 0 <= index < len(self._clusters):
            self.entity_selected.emit(self._clusters[index].recognition_id)

    def _save(self):
        try:
            clusters, mapping = self._collect()
        except ValueError as exc:
            QMessageBox.warning(self, text("relation", "Node–Box Relation"), str(exc))
            return
        self.saved.emit(self.inv_index, tuple(clusters), mapping)


class CabRouteEditor(QWidget):
    saved = Signal(object)
    FIELDS = (
        ("total_cab_length", "Total CAB Length"),
        ("total_horizontal_cab_length", "Total Horizontal CAB Length"),
        ("total_vertical_cab_length", "Total Vertical CAB Length"),
        ("rows_crossed", "Rows Crossed (Reference)"),
        ("special_row", "Special Row"),
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self.node = None
        layout = QVBoxLayout(self)
        self.context = QLabel()
        self.context.setWordWrap(True)
        layout.addWidget(self.context)
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        layout.addLayout(form)
        self.fields = {}
        self.badges = {}
        self.labels = {}
        for name, label in self.FIELDS:
            container = QWidget()
            row = QHBoxLayout(container)
            row.setContentsMargins(0, 0, 0, 0)
            edit = QLineEdit()
            edit.setObjectName("agent3Cab_" + name)
            badge = QLabel("Auto")
            row.addWidget(edit, 1)
            row.addWidget(badge)
            title = QLabel()
            title.setWordWrap(False)
            form.addRow(title, container)
            self.fields[name] = edit
            self.badges[name] = badge
            self.labels[name] = title
        self.save_button = QPushButton()
        layout.addWidget(self.save_button)
        layout.addStretch()
        self.save_button.clicked.connect(self._save)
        self.retranslate()
        self.set_context(None)

    def retranslate(self):
        for name, label in self.FIELDS:
            self.labels[name].setText(text(name, label))
        self.save_button.setText(text("save", "Save"))

    def set_context(self, node):
        self.node = node
        self.setEnabled(node is not None)
        self.context.setText(
            f"{node.name} → {node.associated_box or '—'}"
            if node
            else text("select_cab_node", "Select a node to view CAB information.")
        )
        for name, _label in self.FIELDS:
            value = getattr(node, name, None) if node else None
            if node and node.cab_status == "manual" and name not in node.manual_fields:
                value = None
            self.fields[name].setText(_field_text(value))
            self.badges[name].setVisible(
                bool(
                    node
                    and node.cab_path
                    and name not in node.manual_fields
                    and value not in (None, "")
                )
            )

    def _save(self):
        if self.node is None:
            return
        updates = {}
        manual = set(self.node.manual_fields)
        try:
            for name, _label in self.FIELDS:
                value = self.fields[name].text().strip()
                old = getattr(self.node, name)
                if name.endswith("length"):
                    parsed = Length(value) if value else None
                    if parsed is not None and parsed.to_ft() < 0:
                        raise ValueError(
                            text(
                                "nonnegative", "Values must be finite and non-negative."
                            )
                        )
                    # Values that agree at display precision are the same
                    # measurement, so showing a rounded field never turns it
                    # into a manual edit the user did not make.
                    equal = quantize_measurement(
                        parsed.to_ft() if parsed is not None else None
                    ) == quantize_measurement(
                        Length(old).to_ft() if old else None
                    )
                    new = value
                else:
                    new = (
                        float(value)
                        if value
                        else (0.0 if name == "special_row" else None)
                    )
                    if new is not None and (not isfinite(new) or new < 0):
                        raise ValueError(
                            text(
                                "nonnegative", "Values must be finite and non-negative."
                            )
                        )
                    equal = quantize_measurement(new) == quantize_measurement(old)
                if not equal:
                    updates[name] = new
                    manual.add(name)
            values = {
                name: updates.get(name, getattr(self.node, name))
                for name, _ in self.FIELDS
                if name.endswith("length")
            }
            if all(values.values()):
                total_mm = Length(values["total_cab_length"]).to_mm()
                parts_mm = (
                    Length(values["total_horizontal_cab_length"]).to_mm()
                    + Length(values["total_vertical_cab_length"]).to_mm()
                )
                # Measurements are rounded once, on acquisition, so the fields
                # literally add up. Only floating-point conversion noise is
                # ignored here; a display-visible difference is rejected.
                if not isclose(
                    total_mm, parts_mm, rel_tol=1e-12, abs_tol=1e-9
                ):
                    raise ValueError(
                        text(
                            "length_sum",
                            "Total CAB length must equal horizontal plus vertical length.",
                        )
                    )
            updates["manual_fields"] = tuple(sorted(manual))
        except (ValueError, LengthError) as exc:
            QMessageBox.warning(self, text("cab_route", "CAB Route"), str(exc))
            return
        self.saved.emit(updates)
