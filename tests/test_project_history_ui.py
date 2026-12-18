"""History browsing keeps project identity across paging, search and deletion."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PySide6.QtWidgets import QMessageBox, QPushButton

from count_and_design.gui.views.project_history import ProjectHistoryTab
from count_and_design.i18n import TranslationManager, tr

pytestmark = pytest.mark.integration


@pytest.fixture
def history(qapp):
    rows = [dict(id=f"20261116{number:03d}",
                 created_at="2026-11-16T15:18:45.123456",
                 updated_at="2026-11-16T15:26:20.654321",
                 drawing_name=f"Drawing {number:02d}.pdf", status="Agent3")
            for number in range(1, 24)]
    store = SimpleNamespace(list=lambda query: [row for row in rows
                                               if query.lower() in row["drawing_name"].lower()])
    controller = SimpleNamespace(store=store, project_id=rows[0]["id"],
                                 ai=SimpleNamespace(is_ai_running=False), resume=Mock(),
                                 delete=lambda project_id: rows.__setitem__(
                                     slice(None), [row for row in rows if row["id"] != project_id]))
    returned = Mock()
    widget = ProjectHistoryTab(controller, returned)
    yield widget, controller, returned
    widget.close()
    widget.deleteLater()


def test_history_page_actions_target_visible_project_and_delete_clamps_page(history, monkeypatch):
    widget, controller, returned = history
    widget._pager.itemAt(widget._pager.count() - 1).widget().click()
    assert widget.table.rowCount() == 3
    actions = widget.table.cellWidget(0, 5)
    actions.findChild(QPushButton, "historyView").click()
    controller.resume.assert_called_once_with("20261116021")
    returned.assert_called_once()
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.Yes)
    for _ in range(3):
        widget.table.cellWidget(0, 5).findChild(QPushButton, "historyDelete").click()
    assert widget.table.rowCount() == 10
    assert widget.table.item(0, 0).text() == "20261116011"
    assert widget._page == 1


def test_history_search_from_later_page_resets_and_handles_no_matches(history):
    widget, controller, returned = history
    widget._change_page(2)
    widget.search.setText("drawing 01")
    assert widget._page == 0
    assert widget.table.rowCount() == 1
    widget.table.cellWidget(0, 5).findChild(QPushButton, "historyView").click()
    controller.resume.assert_not_called()  # Current project returns directly.
    returned.assert_called_once()
    widget.search.setText("missing")
    assert widget.table.rowCount() == 0
    assert widget._content.currentWidget() is widget.empty_label
    assert not widget._pager.itemAt(widget._pager.count() - 1).widget().isEnabled()
    widget.search.clear()
    assert widget.table.rowCount() == 10
    assert widget._content.currentWidget() is widget.table


@pytest.mark.parametrize("locale", ["en_US", "zh_CN", "pl_PL"])
def test_history_retranslation_keeps_date_order_and_localizes_paging(history, locale):
    widget, _, _ = history
    manager = TranslationManager.instance()
    previous = manager.locale
    try:
        manager.locale = locale
        widget.retranslate()
        assert widget.table.horizontalHeaderItem(1).text() == tr("project_history.created")
        assert widget.table.horizontalHeaderItem(2).text() == tr("project_history.updated")
        assert widget.count_label.text() == tr("project_history.range").format(first=1, last=10, total=23)
        assert widget._pager.itemAt(0).widget().accessibleName() == tr("project_history.first_page")
    finally:
        manager.locale = previous


@pytest.mark.parametrize("answer", [QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No])
def test_view_running_project_requires_confirmation_before_switch(history, monkeypatch, answer):
    widget, controller, returned = history
    controller.ai.is_ai_running = True
    question = Mock(return_value=answer)
    monkeypatch.setattr(QMessageBox, "question", question)
    widget.table.cellWidget(1, 5).findChild(QPushButton, "historyView").click()
    question.assert_called_once()
    assert question.call_args.args[2] == tr("project_history.switch_prompt")
    assert question.call_args.args[-1] == QMessageBox.StandardButton.No
    if answer == QMessageBox.StandardButton.Yes:
        controller.resume.assert_called_once_with("20261116002")
        returned.assert_called_once()
    else:
        controller.resume.assert_not_called()
        returned.assert_not_called()


def test_view_failed_switch_stays_on_history_and_reports_error(history, monkeypatch):
    widget, controller, returned = history
    controller.resume.side_effect = OSError("disk unavailable")
    warning = Mock()
    monkeypatch.setattr(QMessageBox, "warning", warning)
    widget.table.cellWidget(1, 5).findChild(QPushButton, "historyView").click()
    returned.assert_not_called()
    warning.assert_called_once()
    assert "disk unavailable" in warning.call_args.args[2]


def test_continue_current_running_project_never_stops_it(history, monkeypatch):
    widget, controller, returned = history
    controller.ai.is_ai_running = True
    question = Mock()
    monkeypatch.setattr(QMessageBox, "question", question)
    widget.table.cellWidget(0, 5).findChild(QPushButton, "historyView").click()
    question.assert_not_called()
    controller.resume.assert_not_called()
    returned.assert_called_once()
