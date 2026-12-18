"""Durability, restore, and lifecycle contracts for local drawing projects."""
from dataclasses import replace
from pathlib import Path
import sqlite3
from unittest.mock import Mock

import pytest
from PySide6.QtGui import QPainter, QPdfWriter

from count_and_design.application.project_history import ProjectHistoryStore, encode, decode
from count_and_design.application.ai_statistics import AIStatisticsWorkflow, ElementRecognitionResult
from count_and_design.application.ai_statistics.models import (
    AIStatisticsStage, AIStatisticsStageStatus, PageClassification,
    PageClassificationResult, LazyPageImages, SourceReference,
)
from count_and_design.gui.controllers.project_history import ProjectHistoryController
from count_and_design.gui.viewmodels import AppViewModel
from count_and_design.gui.views.ai_statistics.tab import AIStatisticsTab
from conftest import (sample_agent2_extraction, sample_agent3_reviewed_tree,
                      sample_agent2_validation_payload, sample_agent3_validation_payload)

pytestmark = pytest.mark.integration


@pytest.fixture
def history_project(qapp, tmp_path):
    app = AppViewModel()
    tab = _workspace_tab(tmp_path)
    controller = ProjectHistoryController(app, tab, store=ProjectHistoryStore(tmp_path / "history"))
    source = drawing(tmp_path / "drawing.pdf")
    tab.load_pdf_for_tools(source, project_type="Harness or IBEX", eor="EVS")
    yield app, tab, controller, source
    tab._pdf_document.close()
    tab.close()


def drawing(path):
    writer = QPdfWriter(str(path))
    painter = QPainter(writer)
    painter.drawText(100, 100, "History project")
    painter.end()
    return path


def test_store_reopen_sort_search_delete_and_no_id_reuse(tmp_path):
    source = tmp_path / "same-name.pdf"
    source.write_bytes(b"drawing")
    store = ProjectHistoryStore(tmp_path / "store")
    first = store.create(source, {"value": 1})
    second = store.create(source, {"value": 2})
    assert first != second
    assert len(first) == 11
    store.save(first, {"value": 3}, "Agent3")
    reopened = ProjectHistoryStore(tmp_path / "store")
    # Updating an older project must not move it ahead of a newer import.
    assert [row["id"] for row in reopened.list("SAME-NAME")] == [second, first]
    assert reopened.list("absent") == []
    source.unlink()
    payload, local = reopened.load(first)
    assert local.name == f"{first}_same-name.pdf"
    assert payload == {"value": 3}
    assert local.read_bytes() == b"drawing"
    local.unlink()
    assert reopened.load(first)[1].read_bytes() == b"drawing"
    reopened.delete(first)
    with pytest.raises(ValueError):
        reopened.load(first)
    assert [row["id"] for row in reopened.list()] == [second]
    assert local.exists()  # The second execution still references this PDF.
    assert reopened.create(reopened.load(second)[1], {}) > second


def test_named_pdf_cache_migrates_legacy_name_and_delete_cleans_both(tmp_path):
    source = tmp_path / "原项目图纸.PDF"
    source.write_bytes(b"drawing")
    store = ProjectHistoryStore(tmp_path / "history")
    project_id = store.create(source, {})
    legacy = store.directory / f"{project_id}.pdf"
    legacy.write_bytes(b"drawing")
    _, named = store.load(project_id)
    assert named.name == f"{project_id}_原项目图纸.pdf"
    assert named.read_bytes() == b"drawing"
    assert not legacy.exists()
    legacy.write_bytes(b"old cache")
    store.delete(project_id)
    assert not named.exists()
    assert not legacy.exists()


@pytest.mark.parametrize("name", [r"..\..\outside.pdf", "bad:name?.pdf", "x" * 300 + ".pdf", "😀" * 100 + ".pdf"])
def test_cache_filename_stays_inside_history_directory(tmp_path, name):
    store = ProjectHistoryStore(tmp_path / "history")
    target = store._drawing_path("20261112001", name)
    assert target.parent == store.directory
    assert target.name.startswith("20261112001_")
    assert target.suffix == ".pdf"
    assert len(target.name.encode("utf-16-le")) <= 2 * (12 + 120 + 4)
    assert not any(c in target.name for c in '<>:"/\\|?*')


@pytest.mark.parametrize("table,column", [("history_projects", "snapshot"), ("history_pdf_assets", "content")])
def test_corrupt_content_is_rejected(tmp_path, table, column):
    source = tmp_path / "drawing.pdf"
    source.write_bytes(b"drawing")
    store = ProjectHistoryStore(tmp_path / "store")
    project_id = store.create(source, {})
    with sqlite3.connect(store.directory / "history.sqlite3") as db:
        db.execute(f"UPDATE {table} SET {column}=?", (b"corrupt",))
    with pytest.raises(ValueError, match="integrity"):
        store.load(project_id)


def test_save_failure_preserves_last_successful_snapshot(tmp_path):
    source = tmp_path / "drawing.pdf"
    source.write_bytes(b"drawing")
    store = ProjectHistoryStore(tmp_path / "store")
    project_id = store.create(source, {"value": "saved"})
    with pytest.raises(sqlite3.IntegrityError):
        store.save(project_id, {"value": "unsaved"}, "InvalidStage")
    assert store.load(project_id)[0] == {"value": "saved"}


def test_workflow_round_trip_preserves_all_agent_data_and_lazy_images():
    workflow = AIStatisticsWorkflow()
    workflow.load_pdf("original.pdf", 1, project_type="Harness or IBEX", eor="Revamp")
    result = ElementRecognitionResult(reviewed_tree=sample_agent3_reviewed_tree())
    from count_and_design.application.ai_statistics import Agent4ValidationService
    report = Agent4ValidationService().validate(sample_agent2_validation_payload(), sample_agent3_validation_payload())
    workflow._snapshot = replace(
        workflow.snapshot, selected_stage=AIStatisticsStage.ELEMENT_RECOGNITION,
        active_stage=AIStatisticsStage.ELEMENT_RECOGNITION,
        furthest_stage=AIStatisticsStage.ELEMENT_RECOGNITION,
        page_classification=PageClassificationResult(
            pages=(PageClassification(1, "Overall Layout"),), thumbnails={1: b"thumbnail"},
            page_images=LazyPageImages("original.pdf", 1, width=100, height=200)),
        overall_site_extractions=(sample_agent2_extraction(),),
        reviewed_tree=result.reviewed_tree, element_recognition_result=result,
        validation_report=report,
        stage_statuses=(AIStatisticsStageStatus.CONFIRMED, AIStatisticsStageStatus.CONFIRMED,
                        AIStatisticsStageStatus.RUNNING, AIStatisticsStageStatus.WAITING))
    restored = AIStatisticsWorkflow()
    restored.restore_history(workflow.history_payload(), Path("durable.pdf"))
    snapshot = restored.snapshot
    assert snapshot.pdf_path == Path("durable.pdf")
    assert snapshot.overall_site_extractions == workflow.snapshot.overall_site_extractions
    assert snapshot.element_recognition_result == result
    assert snapshot.validation_report == report
    assert snapshot.drawing_context == workflow.snapshot.drawing_context
    assert snapshot.selected_stage == AIStatisticsStage.ELEMENT_RECOGNITION
    assert snapshot.stage_statuses[2] == AIStatisticsStageStatus.WAITING
    assert snapshot.page_classification.thumbnails == {1: b"thumbnail"}
    assert snapshot.page_classification.page_images._pdf_path == Path("durable.pdf")
    assert not snapshot.page_classification.page_images._cache
    with pytest.raises(KeyError):
        decode({"type": "os.system", "fields": {}})


def test_history_serializers_resolve_lazy_images_once_per_walk(monkeypatch):
    """A per-value import made every save and restore seconds slower with Qt loaded.

    ``encode``/``decode`` visit every value of an Agent3 snapshot (hundreds of
    thousands for one drawing).  A function-local ``from ... import`` on each
    visit goes through PySide's import hook once the GUI is running, which is
    ~17x slower than the cached module lookup; closing the window paid that
    cost while flushing history.  The class must be resolved once per walk.
    """

    import count_and_design.application.project_history as serializer

    calls = []
    original = serializer._lazy_page_images_type

    def counting():
        calls.append(1)
        return original()

    monkeypatch.setattr(serializer, "_lazy_page_images_type", counting)
    monkeypatch.setattr(serializer, "_LAZY_PAGE_IMAGES", None)
    payload = serializer.encode({"a": [1, 2, {"b": (3, 4)}], "c": "d"})
    assert len(calls) == 1

    monkeypatch.setattr(serializer, "_LAZY_PAGE_IMAGES", None)
    assert serializer.decode(payload) == {"a": [1, 2, {"b": (3, 4)}], "c": "d"}
    assert len(calls) == 2


def test_restored_agent3_renders_only_selected_pdf_page(qapp, tmp_path):
    from PySide6.QtWidgets import QGraphicsPixmapItem
    from count_and_design.application.ai_statistics import ElementPageResult

    source = tmp_path / "drawing.pdf"
    writer = QPdfWriter(str(source))
    painter = QPainter(writer)
    for number in range(1, 4):
        if number > 1:
            writer.newPage()
        painter.drawText(100, 100, f"Page {number}")
    painter.end()
    del writer
    workflow = AIStatisticsWorkflow()
    workflow.load_pdf(source, 3)
    workflow._snapshot = replace(
        workflow.snapshot,
        selected_stage=AIStatisticsStage.ELEMENT_RECOGNITION,
        page_classification=PageClassificationResult(
            pages=(PageClassification(1, "Other"),
                   PageClassification(2, "Array Layout"),
                   PageClassification(3, "Array Layout")),
            page_images=LazyPageImages(source, 3, width=100, height=200)),
        element_recognition_result=ElementRecognitionResult(reviewed_tree=sample_agent3_reviewed_tree(), pages=(
            ElementPageResult(page_number=2, inv_name="INV2", image_width=100, image_height=200),
            ElementPageResult(page_number=3, inv_name="INV3", image_width=100, image_height=200),
        )),
    )
    tab = _workspace_tab(tmp_path)
    tab._view_model.workflow.restore_history(workflow.history_payload(), source)
    images = tab._view_model.workflow.snapshot.page_classification.page_images
    assert images.cached_items({1, 2, 3}) == {}
    tab._view_model._publish()
    page = tab.element_recognition_page
    assert set(images.cached_items({1, 2, 3})) == {2}
    assert any(isinstance(item, QGraphicsPixmapItem) for item in page.canvas.scene().items())
    page.page_combo.setCurrentIndex(page.page_combo.findData(3))
    assert set(images.cached_items({1, 2, 3})) == {2, 3}
    assert page.canvas._rendered_image == images[3]
    tab.close()


def test_restored_agent2_preview_uses_only_cached_recognition_images(qapp, tmp_path):
    from types import SimpleNamespace

    source = drawing(tmp_path / "drawing.pdf")
    classification = PageClassificationResult(
        pages=(PageClassification(1, "Overall Layout"),),
        thumbnails={1: b"thumbnail"},
        page_images=LazyPageImages(source, 1, width=100, height=200),
    )
    restored = decode(encode(classification), pdf_path=source)
    state = SimpleNamespace(page_classification=restored)
    assert AIStatisticsTab._overall_preview_images(state) == {}
    assert restored.cached_page_images() == {}
    restored.page_images.cache_page(1, b"recognition image")
    assert AIStatisticsTab._overall_preview_images(state) == {1: b"recognition image"}


def test_import_checkpoint_restart_resume_and_delete(qapp, tmp_path):
    path = drawing(tmp_path / "drawing.pdf")
    directory = tmp_path / "history"
    app = AppViewModel()
    tab = _workspace_tab(tmp_path)
    history = ProjectHistoryController(app, tab, store=ProjectHistoryStore(directory))
    tab.load_pdf_for_tools(path, project_type="Harness or IBEX", eor="EVS")
    first = history.project_id
    app.add_inv("Manual INV")
    tab._view_model.update_overall_site_orientation("P-N")
    _wait_for_history_saves(history, 1)
    payload, archived_path = history.store.load(first)
    snapshot, _ = AIStatisticsWorkflow.decode_history(payload["workflow"], archived_path)
    assert payload["project"]["invs"][0]["name"] == "Manual INV"
    assert snapshot.overall_site_orientation == "P-N"
    # Upload reset must flush, never replace the previous project's snapshot with empty state.
    tab._reset_pdf_state()
    tab.load_pdf_for_tools(path, project_type="Harness or IBEX", eor="EVS")
    second = history.project_id
    assert first != second
    assert history.store.load(first)[0]["project"]["invs"][0]["name"] == "Manual INV"
    # New objects simulate a fresh app process; original source is gone.
    from PySide6.QtCore import QCoreApplication, QEvent
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    path.unlink()
    new_app = AppViewModel()
    new_tab = _workspace_tab(tmp_path)
    restored = ProjectHistoryController(new_app, new_tab, store=ProjectHistoryStore(directory))
    restored.resume(first)
    assert restored.project_id == first
    assert new_app.project.invs[0].name == "Manual INV"
    assert new_tab._view_model.state.overall_site_orientation == "P-N"
    new_app.add_inv("After restart")
    restored.flush()
    assert len(restored.store.list()) == 2
    assert len(restored.store.load(first)[0]["project"]["invs"]) == 2
    restored.delete(first)
    new_app.add_inv("After delete")
    assert [row["id"] for row in restored.store.list()] == [second]
    tab._pdf_document.close()
    tab.close()
    new_tab.close()


def test_drawing_import_prepares_off_thread_and_publishes_on_qt(qapp, tmp_path, monkeypatch):
    from threading import get_ident
    from PySide6.QtCore import QThread
    from count_and_design.application.workspace.contracts import ClearPdf
    from count_and_design.gui.views.main_window import MainWindow

    monkeypatch.setenv("COUNT_DESIGN_HISTORY_DIR", str(tmp_path / "history"))
    window = MainWindow()
    window._view_model.add_inv("Current drawing")
    history = window._project_history
    main_thread = get_ident()
    create = history.store.create
    checked = []

    def checkpoint():
        assert QThread.currentThread() == qapp.thread()
        assert window._view_model.project.invs[0].name == "Current drawing"
        assert window._ai_statistics_tab.pdf_path is None
        result = window.gateway.execute(ClearPdf())
        assert not result.ok
        assert result.error.code == "busy"
        checked.append(True)

    def deferred_create(*args):
        assert get_ident() != main_thread
        window.workspace.call_on_owner(checkpoint)
        return create(*args)

    monkeypatch.setattr(history.store, "create", deferred_create)
    try:
        path = drawing(tmp_path / "new.pdf")
        window._ai_statistics_tab.load_pdf_for_tools(path, project_type="Harness or IBEX", eor="EVS")
        assert checked == [True]
        assert history.project_id is not None
        assert window._view_model.project.invs == []
        assert window._ai_statistics_tab.pdf_path.is_file()
    finally:
        window.close()


def test_cancel_drawing_import_preserves_existing_archive(history_project, monkeypatch):
    app, tab, history, _ = history_project
    vm = tab._view_model
    drawing_path = vm.state.pdf_path
    project_id = history.project_id
    source = drawing(history.store.directory.parent / "replacement.pdf")
    original_create = history.store.create

    def create(*args):
        vm._workspace.call_on_owner(vm.cancel_pdf_import)
        return original_create(*args)

    monkeypatch.setattr(history.store, "create", create)
    with pytest.raises(RuntimeError, match="Drawing import cancelled"):
        tab.load_pdf_for_tools(source, project_type="Harness or IBEX", eor="EVS")
    assert history.project_id == project_id
    assert [row["id"] for row in history.store.list()] == [project_id]
    assert vm.state.pdf_path == drawing_path


@pytest.mark.parametrize("source", ["GUI", "MCP"])
def test_agent1_confirms_near_threshold_result_without_approval(history_project, monkeypatch, source):
    from PySide6.QtWidgets import QMessageBox
    from count_and_design.application.workspace import CommandContext, Principal

    _, tab, _, _ = history_project
    vm = tab._view_model
    vm.workflow.complete_page_classification(PageClassificationResult(pages=(
        PageClassification(1, "Array Layout", source=SourceReference(
            confidence=.49, raw={"min_score": .5}
        )),
    )))
    vm._publish()
    workspace = vm._workspace
    status = workspace.review.status()
    assert workspace.review.classification_review()["optional_review_pages"] == [1]

    if source == "GUI":
        def unexpected_warning(*args):
            pytest.fail(f"Stage confirmation opened a warning: {args[-1]}")

        monkeypatch.setattr(QMessageBox, "warning", unexpected_warning)
        assert tab.page_classification_page.confirm_button.isEnabled()
        tab.page_classification_page.confirm_button.click()
        assert tab.current_stage == 1
    else:
        result = vm._gateway.execute_envelope(
            {"api_version": 1, "op": "confirm_stage_review", "args": {
                "project_id": status["project_id"], "base_revision": status["revision"],
                "stage": 0, "notes": "Result triage", "evidence_ids": [],
            }},
            CommandContext(principal=Principal(kind="agent", id=source)),
        )
        assert result.ok, result.error

    recorded = workspace.review.status()["stage_reviews"]["0"]
    assert recorded["threshold_review_decision"] is None
    assert recorded["inspected_pages"] == []
    assert vm.workflow.snapshot.stage_statuses[0] is AIStatisticsStageStatus.CONFIRMED


def test_concurrent_imports_allocate_unique_ids(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    source = tmp_path / "drawing.pdf"
    source.write_bytes(b"drawing")
    store = ProjectHistoryStore(tmp_path / "history")
    with ThreadPoolExecutor(max_workers=4) as executor:
        ids = list(executor.map(lambda _: store.create(source, {}), range(8)))
    assert len(set(ids)) == 8
    assert len(store.list()) == 8


def test_main_window_history_entry_and_close_save_failure(qapp, tmp_path, monkeypatch):
    from count_and_design.gui.views.main_window import MainWindow
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setenv("COUNT_DESIGN_HISTORY_DIR", str(tmp_path / "history"))
    window = MainWindow()
    assert window._tabs.count() == 8
    window._ai_statistics_tab.load_pdf_for_tools(drawing(tmp_path / "drawing.pdf"), project_type="Harness or IBEX", eor="EVS")
    window._tabs.setCurrentWidget(window._project_history_tab)
    window._project_history_tab.refresh()
    assert window._project_history_tab.table.rowCount() == 1
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: None)
    original = window._project_history.flush
    def fail():
        raise OSError("disk unavailable")
    monkeypatch.setattr(window._project_history, "flush", fail)
    assert window.close() is False
    monkeypatch.setattr(window._project_history, "flush", original)
    assert window.close() is True


def test_continue_completed_project_does_not_build_snapshot_and_keeps_edits(qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QPushButton
    from count_and_design.application.ai_statistics import Agent4ValidationService
    from count_and_design.gui.views.main_window import MainWindow

    monkeypatch.setenv("COUNT_DESIGN_HISTORY_DIR", str(tmp_path / "history"))
    window = MainWindow(runtime_dir=tmp_path / "runtime")
    history = window._project_history
    tab = window._ai_statistics_tab
    try:
        tab.load_pdf_for_tools(drawing(tmp_path / "drawing.pdf"), project_type="Harness or IBEX", eor="EVS")
        project_id = history.project_id
        report = Agent4ValidationService().validate(sample_agent2_validation_payload(), sample_agent3_validation_payload())
        workflow = tab._view_model.workflow
        workflow._snapshot = replace(
            workflow.snapshot,
            validation_report=report,
            stage_statuses=(AIStatisticsStageStatus.CONFIRMED,) * 3 + (AIStatisticsStageStatus.RESULT_READY,),
        )
        tab._view_model._publish()
        history.flush()
        assert history.store.list()[0]["status"] == "Completed"

        with monkeypatch.context() as patch:
            build_snapshot = Mock(wraps=history._history.payload)
            write_snapshot = Mock(wraps=history.store.save)
            patch.setattr(history._history, "payload", build_snapshot)
            patch.setattr(history.store, "save", write_snapshot)
            window._tabs.setCurrentWidget(window._project_history_tab)
            window._project_history_tab.refresh()
            actions = window._project_history_tab.table.cellWidget(0, 5)
            actions.findChild(QPushButton, "historyView").click()
            assert window._tabs.currentWidget() is tab
            assert history.project_id == project_id
            build_snapshot.assert_not_called()
            write_snapshot.assert_not_called()

        window._view_model.add_inv("Saved after Continue")
        history.flush()
        payload, path = history.store.load(project_id)
        assert payload["project"]["invs"][0]["name"] == "Saved after Continue"
        restored = AIStatisticsWorkflow()
        restored.restore_history(payload["workflow"], path)
        assert restored.snapshot.validation_report == report
    finally:
        window.close()


def test_invalid_restore_keeps_current_project(qapp, tmp_path):
    path = drawing(tmp_path / "drawing.pdf")
    app = AppViewModel()
    tab = _workspace_tab(tmp_path)
    history = ProjectHistoryController(app, tab, store=ProjectHistoryStore(tmp_path / "history"))
    tab.load_pdf_for_tools(path, project_type="Harness or IBEX", eor="EVS")
    current = history.project_id
    app.add_inv("Keep this work")
    invalid = history.store.create(path, {"format": 99})
    with pytest.raises(ValueError, match="format"):
        history.resume(invalid)
    assert history.project_id == current
    assert app.project.invs[0].name == "Keep this work"
    tab._pdf_document.close()
    tab.close()


def test_agent2_table_save_is_persisted_before_stage_confirmation(qapp, tmp_path):
    path = drawing(tmp_path / "drawing.pdf")
    app = AppViewModel()
    tab = _workspace_tab(tmp_path)
    history = ProjectHistoryController(app, tab, store=ProjectHistoryStore(tmp_path / "history"))
    tab.load_pdf_for_tools(path, project_type="Harness or IBEX", eor="EVS")
    ai = tab._view_model
    ai.workflow._snapshot = replace(ai.workflow.snapshot, overall_site_extractions=(sample_agent2_extraction(),),
                                    page_classification=PageClassificationResult(pages=(PageClassification(1, "Overall Layout"),)),
                                    selected_stage=AIStatisticsStage.INFO_RECOGNITION)
    ai._publish()
    page = tab.info_recognition_page
    page.show_results({}, (sample_agent2_extraction(),))
    page._begin_tracker_edit()
    page._tracker_table.item(2, 1).setText("17")
    page._tracker_save_button.click()
    expected = page.edited_extractions()
    payload, local = history.store.load(history.project_id)
    candidate = AIStatisticsWorkflow()
    candidate.restore_history(payload["workflow"], local)
    assert candidate.snapshot.overall_site_extractions == expected
    tab._pdf_document.close()
    tab.close()


@pytest.mark.parametrize("stage", [0, 3])
def test_resume_opens_latest_result_by_id_not_last_browsed_stage(history_project, stage):
    from count_and_design.application.ai_statistics import Agent4ValidationService

    app, tab, history, source = history_project
    candidate = AIStatisticsWorkflow()
    candidate.load_pdf(source, 1)
    tree = sample_agent3_reviewed_tree()
    candidate._snapshot = replace(
        candidate.snapshot,
        selected_stage=AIStatisticsStage.PAGE_CLASSIFICATION,
        furthest_stage=AIStatisticsStage.from_index(min(stage + 1, 3)),
        page_classification=PageClassificationResult(pages=(PageClassification(1, "Overall Layout"),)),
        overall_site_extractions=(sample_agent2_extraction(),) if stage >= 1 else (),
        element_recognition_result=ElementRecognitionResult(reviewed_tree=tree) if stage >= 2 else None,
        reviewed_tree=tree if stage >= 2 else None,
        validation_report=Agent4ValidationService().validate(
            sample_agent2_validation_payload(), sample_agent3_validation_payload()) if stage >= 3 else None,
    )
    app.add_inv("Target project")
    payload = {**history._payload(), "workflow": candidate.history_payload()}
    target_id = history.store.create(source, payload)
    app.add_inv("Current project only")
    previous_id = history.project_id
    history.resume(target_id)
    assert history.project_id == target_id
    assert tab._view_model.state.current_stage == stage
    assert [inv.name for inv in app.project.invs] == ["Target project"]
    assert len(history.store.load(previous_id)[0]["project"]["invs"]) == 2


def test_failed_checkpoint_never_emits_saved_and_can_be_retried(history_project, monkeypatch):
    app, _, history, _ = history_project
    saved = []
    history.saved.connect(saved.append)
    fingerprint = history._last_payload
    real_save = history.store.save

    def unavailable(*_):
        raise OSError("disk unavailable")

    monkeypatch.setattr(history.store, "save", unavailable)
    app.add_inv("Pending edit")
    with pytest.raises(OSError, match="disk unavailable"):
        history.flush()
    assert saved == []
    assert history._last_payload == fingerprint
    assert history.store.load(history.project_id)[0]["project"]["invs"] == []
    monkeypatch.setattr(history.store, "save", real_save)
    history.flush()
    assert saved == [history.project_id]
    assert history.store.load(history.project_id)[0]["project"]["invs"][0]["name"] == "Pending edit"


def _wait_for_history_saves(history, count, start=lambda: None):
    from PySide6.QtCore import QEventLoop, QTimer

    saved = []
    loop = QEventLoop()
    deadline = QTimer()
    deadline.setSingleShot(True)
    deadline.timeout.connect(loop.quit)

    def completed(project_id):
        saved.append(project_id)
        if len(saved) == count:
            loop.quit()

    history.saved.connect(completed)
    try:
        start()
        if len(saved) < count:
            deadline.start(4000)
            loop.exec()
        assert saved == [history.project_id] * count
    finally:
        history.saved.disconnect(completed)


@pytest.mark.parametrize("edit_during_save", [False, True])
def test_repeated_save_action_and_close_wait_for_latest_checkpoint(qapp, tmp_path, monkeypatch, edit_during_save):
    from threading import Event
    from PySide6.QtGui import QAction
    from count_and_design.gui.views.main_window import MainWindow

    window = MainWindow(runtime_dir=tmp_path / "runtime")
    history = window._project_history
    window._ai_statistics_tab.load_pdf_for_tools(
        drawing(tmp_path / "drawing.pdf"), project_type="Harness or IBEX", eor="EVS"
    )
    project_id = history.project_id
    save_action = next(action for action in window.findChildren(QAction)
                       if action.shortcut().toString() == "Ctrl+S")
    entered, release = Event(), Event()
    write = history.store.save
    captures = Mock(wraps=window._view_model._session.capture_recovery_document)
    monkeypatch.setattr(window._view_model._session, "capture_recovery_document", captures)
    errors = Mock()
    monkeypatch.setattr("count_and_design.gui.controllers.project_file.ErrorDialog.show_exception", errors)
    writes = []

    def hold_first_write(*args):
        writes.append(args)
        if len(writes) == 1:
            entered.set()
            assert release.wait(4)
        write(*args)

    monkeypatch.setattr(history.store, "save", hold_first_write)
    try:
        window._view_model.add_inv("First edit")
        save_action.trigger()
        qapp.processEvents()
        assert entered.wait(2)
        save_action.trigger()
        if edit_during_save:
            window._view_model.add_inv("Second edit")
            save_action.trigger()
        assert window.close() is False
        assert not window.workspace.closed
        _wait_for_history_saves(history, 2 if edit_during_save else 1, release.set)
        qapp.processEvents()
        assert window.workspace.closed
        errors.assert_not_called()
        assert captures.call_count == len(writes) == (2 if edit_during_save else 1)
        names = [inv["name"] for inv in history.store.load(project_id)[0]["project"]["invs"]]
        assert names == (["First edit", "Second edit"] if edit_during_save else ["First edit"])
    finally:
        release.set()
        if not window.workspace.closed:
            window.close()


@pytest.mark.parametrize("from_properties", [False, True])
def test_agent3_rename_projects_in_place_and_waits_for_explicit_save(qapp, history_project, monkeypatch, from_properties):
    from count_and_design.application.ai_statistics import InvDraft, NodeStringTableRow
    from count_and_design.application.ai_statistics.element_recognition import issue_review
    from test_agent3_workflow_ui import _result

    app, tab, history, _ = history_project
    workflow = tab._view_model.workflow
    initial = _result()
    inv = initial.reviewed_tree.invs[0]
    node = replace(inv.nodes[0], source=SourceReference(page_number=1), has_ocr_string_count=True)
    sibling = replace(node, name="CBX02", recognition_id="p1:node:2")
    affected = replace(initial.pages[0], table_rows=(NodeStringTableRow("CBX01", 2), NodeStringTableRow("CBX02", 7)))
    other = replace(affected, page_number=2, detections=(), issues=(), table_rows=())
    initial = replace(initial, pages=(affected, other), reviewed_tree=replace(
        initial.reviewed_tree, invs=(replace(inv, page=1, nodes=(node, sibling)), InvDraft("INV 2", page=2)),
    ))
    workflow.complete_element_recognition(initial)
    tab._view_model.set_current_stage(2)
    history.flush()

    editor = tab.element_recognition_page
    inv_item = editor.structure_tree.topLevelItem(0)
    target = inv_item.child(0)
    editor.structure_tree.setCurrentItem(target)
    editor.canvas.scale(2, 2)
    zoom = editor.canvas.transform()
    render_tree = Mock(wraps=editor._render_tree)
    writer = Mock(wraps=history.store.save)
    measure_pitch = Mock(side_effect=AssertionError("name-only review must not regroup geometry"))
    monkeypatch.setattr(editor, "_render_tree", render_tree)
    monkeypatch.setattr(history.store, "save", writer)
    monkeypatch.setattr(issue_review, "measured_row_pitch", measure_pitch)

    if from_properties:
        editor.name_edit.setText("CBX02")
        editor.name_edit.editingFinished.emit()
    else:
        target.setText(0, "CBX02")
    app.add_inv("Count edit while Agent3 is unsaved")
    qapp.processEvents()
    result = workflow.snapshot.element_recognition_result
    assert result.pages[1] is other
    assert result.reviewed_tree.invs[0].nodes[0].ocr_string_count == 7
    assert {issue.entity_id for issue in result.all_issues if issue.code == "duplicate_node_name"} == {
        node.recognition_id, sibling.recognition_id,
    }
    assert any(issue.code == "table_node_not_detected" and issue.params["name"] == "CBX01"
               for issue in result.all_issues)
    assert editor.structure_tree.currentItem() is target
    assert target.text(0) == "CBX02"
    assert editor.canvas.transform() == zoom
    assert history.has_agent3_draft
    render_tree.assert_not_called()
    measure_pitch.assert_not_called()
    writer.assert_not_called()

    _wait_for_history_saves(history, 1, history.request_save)
    assert not history.has_agent3_draft
    payload, pdf = history.store.load(history.project_id)
    restored, _ = workflow.decode_history(payload["workflow"], pdf)
    assert restored.reviewed_tree.invs[0].nodes[0].name == "CBX02"


@pytest.mark.parametrize("stage", [1, 2])
def test_confirm_and_navigation_continue_during_history_write(qapp, history_project, monkeypatch, stage):
    from threading import Event
    from PySide6.QtWidgets import QMessageBox
    from count_and_design.application.ai import BoundingBox
    from count_and_design.application.ai_statistics import ElementDetection, ElementPageResult

    app, tab, history, _ = history_project
    ai = tab._view_model
    workflow = ai.workflow
    tree = sample_agent3_reviewed_tree()
    page = ElementPageResult(1, "INV1", 1000, 1000, detections=(
        ElementDetection("node-1", "Node", 0.9, BoundingBox(10, 10, 200, 200), 1),
    ))
    workflow._snapshot = replace(
        workflow.snapshot,
        page_classification=PageClassificationResult(pages=(PageClassification(1, "Array Layout"),)),
        overall_site_extractions=(sample_agent2_extraction(),), overall_site_orientation="P-N",
        reviewed_tree=tree if stage == 2 else None,
        element_recognition_result=ElementRecognitionResult(tree, pages=(page,)) if stage == 2 else None,
        selected_stage=AIStatisticsStage.from_index(stage), active_stage=AIStatisticsStage.from_index(stage),
        furthest_stage=AIStatisticsStage.from_index(stage),
        stage_statuses=(AIStatisticsStageStatus.CONFIRMED,) * stage
        + (AIStatisticsStageStatus.NEEDS_CONFIRM,) + (AIStatisticsStageStatus.WAITING,) * (3 - stage),
    )
    # Keep the test on the two confirmation paths and out of subsequent recognition jobs.
    monkeypatch.setattr(workflow, "requires_validation_on_confirm", lambda: False)
    monkeypatch.setattr(tab, "_run_ai_model", Mock())
    warning = Mock()
    monkeypatch.setattr(QMessageBox, "warning", warning)
    ai._publish()
    history.flush()
    entered, release = Event(), Event()
    write = history.store.save
    written = []

    def hold_first_write(project_id, payload, status):
        written.append(payload)
        if len(written) == 1:
            entered.set()
            assert release.wait(4)
        write(project_id, payload, status)

    monkeypatch.setattr(history.store, "save", hold_first_write)
    try:
        app.add_inv("First edit")
        qapp.processEvents()
        assert entered.wait(2)
        if stage == 1:
            editor = tab.info_recognition_page
            editor._begin_tracker_edit()
            editor._tracker_table.item(2, 1).setText("17")
            confirm = editor.confirm_button
        else:
            editor = tab.element_recognition_page
            editor.structure_tree.setCurrentItem(editor.structure_tree.topLevelItem(0))
            editor.name_edit.setText("Edited INV")
            editor.name_edit.editingFinished.emit()
            confirm = editor.confirm_button
        assert confirm.isEnabled()
        confirm.click()
        assert workflow.snapshot.stage_statuses[stage] == AIStatisticsStageStatus.CONFIRMED
        tab._workflow_bar.stage_clicked.emit(0)
        assert tab.current_stage == 0
        app.add_inv("Second edit")
        warning.assert_not_called()
        assert len(written) == 1
        _wait_for_history_saves(history, 2, release.set)
    finally:
        release.set()

    payload, path = history.store.load(history.project_id)
    assert [inv["name"] for inv in payload["project"]["invs"]] == ["First edit", "Second edit"]
    restored, _ = workflow.decode_history(payload["workflow"], path)
    assert restored.stage_statuses[stage] == AIStatisticsStageStatus.CONFIRMED
    if stage == 1:
        assert restored.overall_site_extractions == editor.edited_extractions()
    else:
        assert restored.reviewed_tree.invs[0].name == "Edited INV"


def test_autosave_resumes_after_a_workspace_write_unlocks(qapp, history_project, monkeypatch):
    from threading import Event, Thread

    app, tab, history, _ = history_project
    lock = tab._view_model._workspace.write_lock
    entered, release = Event(), Event()
    write = Mock(wraps=history.store.save)
    monkeypatch.setattr(history.store, "save", write)

    def hold_workspace():
        with lock:
            entered.set()
            release.wait(4)

    worker = Thread(target=hold_workspace)
    worker.start()
    try:
        assert entered.wait(2)
        app.add_inv("Waiting to save")
        qapp.processEvents()
        write.assert_not_called()
        _wait_for_history_saves(history, 1, release.set)
        assert history.store.load(history.project_id)[0]["project"]["invs"][0]["name"] == "Waiting to save"
    finally:
        release.set()
        worker.join()


def test_switch_flushes_latest_edits_behind_in_flight_autosave(qapp, history_project, monkeypatch):
    from threading import Event
    from PySide6.QtCore import QTimer

    app, _, history, source = history_project
    current_id = history.project_id
    target_id = history.store.create(source, history._payload())
    entered, release = Event(), Event()
    write = history.store.save

    def hold_write(project_id, payload, status):
        entered.set()
        assert release.wait(4)
        write(project_id, payload, status)

    monkeypatch.setattr(history.store, "save", hold_write)
    try:
        app.add_inv("First edit")
        qapp.processEvents()
        assert entered.wait(2)
        app.add_inv("Latest edit")
        QTimer.singleShot(0, release.set)
        history.resume(target_id)
    finally:
        release.set()

    assert history.project_id == target_id
    assert [inv["name"] for inv in history.store.load(current_id)[0]["project"]["invs"]] == [
        "First edit", "Latest edit",
    ]
    assert history.store.load(target_id)[0]["project"]["invs"] == []


def test_stage_navigation_skips_snapshot_but_saves_project_and_workflow_edits(qapp, history_project, monkeypatch):
    app, tab, history, _ = history_project
    ai = tab._view_model
    workflow = ai.workflow
    workflow._snapshot = replace(workflow.snapshot, furthest_stage=AIStatisticsStage.INFO_RECOGNITION)
    history.flush()
    build_snapshot = Mock(wraps=app._session.capture_recovery_document)
    write_snapshot = Mock(wraps=history.store.save)
    monkeypatch.setattr(app._session, "capture_recovery_document", build_snapshot)
    monkeypatch.setattr(history.store, "save", write_snapshot)

    ai.set_current_stage(1)
    ai.set_current_stage(0)
    qapp.processEvents()
    build_snapshot.assert_not_called()
    write_snapshot.assert_not_called()

    workflow.update_overall_site_orientation("P-N")
    ai.set_current_stage(1)
    app.add_inv("Edited after navigation")
    _wait_for_history_saves(history, 1)
    build_snapshot.assert_called_once()
    write_snapshot.assert_called_once()
    saved, path = history.store.load(history.project_id)
    snapshot, _ = workflow.decode_history(saved["workflow"], path)
    assert snapshot.overall_site_orientation == "P-N"
    history.flush()
    build_snapshot.assert_called_once()
    write_snapshot.assert_called_once()
    assert saved["project"]["invs"][0]["name"] == "Edited after navigation"


def test_view_history_reuses_validated_workflow_and_pdf_without_saving(history_project, monkeypatch):
    from count_and_design.gui.views.ai_statistics import tab as tab_module
    from count_and_design.gui.views.ai_statistics.helpers import pdf_upload

    app, tab, history, source = history_project
    history.flush()
    target = history.store.create(source, history._payload())
    previous_document = tab._pdf_document
    saved_row = next(row for row in history.store.list() if row["id"] == target)
    decode_history = Mock(wraps=AIStatisticsWorkflow.decode_history)
    load_pdf = Mock(wraps=pdf_upload.load_pdf_document)
    render_report = Mock(wraps=tab.validation_page.set_report)
    save = Mock(wraps=history.store.save)
    monkeypatch.setattr(AIStatisticsWorkflow, "decode_history", decode_history)
    monkeypatch.setattr(pdf_upload, "load_pdf_document", load_pdf)
    monkeypatch.setattr(tab_module, "load_pdf_document", load_pdf)
    monkeypatch.setattr(tab.validation_page, "set_report", render_report)
    monkeypatch.setattr(history.store, "save", save)

    history.resume(target)

    decode_history.assert_called_once()
    load_pdf.assert_called_once_with(tab._pdf_document, tab._view_model.workflow.snapshot.pdf_path)
    render_report.assert_called_once()
    history.flush()
    save.assert_not_called()
    assert tab._pdf_document is not previous_document
    assert tab._pdf_document.pageCount() == 1
    assert tab.page_classification_page._pdf_document is tab._pdf_document
    assert next(row for row in history.store.list() if row["id"] == target) == saved_row

    app.add_inv("Saved after View")
    history.flush()
    assert save.call_args.args[0] == target
    assert history.store.load(target)[0]["project"]["invs"][0]["name"] == "Saved after View"


@pytest.mark.parametrize("failure", ["page count", "shutdown", "save"])
def test_failed_project_switch_preserves_current_project(history_project, monkeypatch, failure):
    app, tab, history, source = history_project
    payload = history._payload()
    if failure == "page count":
        payload["workflow"]["snapshot"]["fields"]["page_count"] = 2
    target = history.store.create(source, payload)
    current = history.project_id
    app.add_inv("Keep current project")
    snapshot = tab._view_model.workflow.snapshot
    document = tab._pdf_document
    if failure == "shutdown":
        monkeypatch.setattr(tab._view_model._recognition, "stop_for_project_switch", lambda: False)
    elif failure == "save":
        def unavailable(*_):
            raise OSError("disk unavailable")
        monkeypatch.setattr(history.store, "save", unavailable)
    else:
        stop = Mock()
        monkeypatch.setattr(tab._view_model._recognition, "stop_for_project_switch", stop)
    with pytest.raises((RuntimeError, OSError, ValueError)):
        history.resume(target)
    if failure == "page count":
        stop.assert_not_called()
    assert history.project_id == current
    assert app.project.invs[0].name == "Keep current project"
    assert tab._view_model.workflow.snapshot is snapshot
    assert tab._pdf_document is document
    assert tab._pdf_document.pageCount() == 1


@pytest.mark.parametrize("modern_field", [False, True])
def test_legacy_workflow_nodes_restore_after_upgrade_without_mutating_source(modern_field):
    from copy import deepcopy
    from count_and_design.application.ai_statistics.models import NodeDraft

    payload = encode(NodeDraft("Old node", special_row=2.5, total_cab_length="123ft"))
    payload["fields"]["box_position"] = 9 if modern_field else payload["fields"].pop("special_row")
    payload["fields"]["cluster_length"] = "999ft" if modern_field else payload["fields"].pop("total_cab_length")
    original = deepcopy(payload)
    restored = decode(payload)
    assert restored.special_row == 2.5
    assert restored.total_cab_length == "123ft"
    assert payload == original


def test_old_nested_workflow_snapshot_is_migrated_when_resuming_project(history_project):
    from count_and_design.application.ai_statistics.models import InvDraft, NodeDraft, ReviewedTree

    _, tab, history, source = history_project
    workflow = AIStatisticsWorkflow()
    workflow.load_pdf(source, 1)
    tree = ReviewedTree(invs=(InvDraft("INV1", nodes=(
        NodeDraft("Legacy node", special_row=2.5, total_cab_length="123ft"),)),))
    workflow._snapshot = replace(workflow.snapshot, reviewed_tree=tree,
                                 element_recognition_result=ElementRecognitionResult(reviewed_tree=tree))
    payload = {**history._payload(), "workflow": workflow.history_payload()}

    def legacy_fields(value):
        if isinstance(value, dict):
            if value.get("type") == "count_and_design.application.ai_statistics.models.NodeDraft":
                fields = value["fields"]
                fields["box_position"] = fields.pop("special_row")
                fields["cluster_length"] = fields.pop("total_cab_length")
            for child in value.values():
                legacy_fields(child)
        elif isinstance(value, list):
            for child in value:
                legacy_fields(child)

    legacy_fields(payload)
    project_id = history.store.create(source, payload)
    history.resume(project_id)
    actual = tab._view_model.workflow.snapshot
    assert actual.reviewed_tree.invs[0].nodes[0].special_row == 2.5
    assert actual.element_recognition_result.reviewed_tree.invs[0].nodes[0].total_cab_length == "123ft"
    assert tab._view_model.state.current_stage == 2


def test_restored_tracker_length_findings_are_grouped_by_node():
    from count_and_design.application.ai_statistics.element_recognition.issues import IssueCode, create_issue
    from test_agent3_tracker_lengths import DEFINITIONS, _node, _page, _result, _tracker

    reference = _node("CBX01", 1, 1, 1)
    target = _node("CBX02", 1, 4, 2)
    trackers = (
        _tracker(1, 1, reference.recognition_id, 100.0),
        _tracker(1, 2, target.recognition_id, 100.0),
        _tracker(1, 3, target.recognition_id, 100.0),
    )
    # Older history stored an issue for each original detection.
    summary = create_issue(IssueCode.TRACKER_LENGTH_OUTLIER, name=target.name, count=2, max_deviation=0.5)
    legacy_issues = tuple(
        replace(summary, page_number=1, entity_id=tracker.entity_id, bbox=tracker.bbox,
                params={"tracker_id": tracker.entity_id})
        for tracker in trackers[1:]
    )
    result = _result((reference, target), (replace(_page(1, trackers), issues=legacy_issues),))
    original = AIStatisticsWorkflow()
    original.load_pdf("old.pdf", 1)
    original.configure_element_recognition(DEFINITIONS)
    original._snapshot = replace(original.snapshot, element_recognition_result=result,
                                 reviewed_tree=result.reviewed_tree)

    restored = AIStatisticsWorkflow()
    restored.restore_history(original.history_payload(), Path("durable.pdf"))
    result = restored.snapshot.element_recognition_result
    issue, = result.all_issues
    assert issue.entity_id == target.recognition_id
    assert issue.params["count"] == 2
    assert restored.snapshot.reviewed_tree == result.reviewed_tree
    assert restored.snapshot.reviewed_tree.invs[0].nodes[1].issues == (issue.code,)


@pytest.mark.parametrize("legacy, reviewed", [(False, False), (True, False), (True, True)])
def test_restored_scale_metadata_does_not_depend_on_loading_pdf_first(legacy, reviewed):
    from count_and_design.application.ai_statistics.models import ReviewedTree
    from count_and_design.application.ai_statistics.element_recognition.contracts import TrackerDefinition
    from count_and_design.models.drawing_scale import DrawingScale

    scale = DrawingScale(1, 0.32, 6000, 9000, 250)
    workflow = AIStatisticsWorkflow()
    workflow.load_pdf("source.pdf", 1)
    workflow.configure_element_recognition((TrackerDefinition("3-STR", 3),), page_scales=(scale,))
    workflow._snapshot = replace(workflow.snapshot,
                                 page_classification=PageClassificationResult(
                                     pages=(PageClassification(1, "Array Layout"),)),
                                 reviewed_tree=ReviewedTree(page_scales=(scale,)) if reviewed else None)
    payload = workflow.history_payload()
    if legacy:
        payload["settings"].pop("_page_scales")
    restored = AIStatisticsWorkflow()
    # No load_pdf or configure call on the new instance: this is the history
    # restore path that previously raised AttributeError during rendering.
    restored.restore_history(payload, Path("durable.pdf"))
    request = restored.element_recognition_request_metadata
    assert request is not None
    assert request.page_scales == ((scale,) if not legacy or reviewed else ())
    assert request.pages[0].png_bytes == b""


def test_old_history_without_scales_clears_previous_project_scale_settings():
    from count_and_design.application.ai_statistics.element_recognition.contracts import TrackerDefinition
    from count_and_design.models.drawing_scale import DrawingScale

    original = AIStatisticsWorkflow()
    original.load_pdf("no-scale.pdf", 1)
    original.configure_element_recognition((TrackerDefinition("3-STR", 3),))
    original._snapshot = replace(original.snapshot, page_classification=PageClassificationResult(
        pages=(PageClassification(1, "Array Layout"),)))
    payload = original.history_payload()
    payload["settings"].pop("_page_scales")
    restored = AIStatisticsWorkflow()
    restored.configure_element_recognition((TrackerDefinition("3-STR", 3),),
                                           page_scales=(DrawingScale(1, 0.5),))
    restored.restore_history(payload, Path("durable.pdf"))
    assert restored.element_recognition_request_metadata.page_scales == ()


def test_history_stage_click_renders_agent3_metadata_with_restored_scales(history_project):
    from count_and_design.application.ai_statistics.element_recognition.contracts import TrackerDefinition
    from count_and_design.application.ai_statistics.models import ReviewedTree
    from count_and_design.models.drawing_scale import DrawingScale

    _, tab, history, source = history_project
    workflow = AIStatisticsWorkflow()
    workflow.load_pdf(source, 1)
    scale = DrawingScale(1, 0.32, 6000, 9000, 250)
    workflow.configure_element_recognition((TrackerDefinition("3-STR", 3),), page_scales=(scale,))
    tree = ReviewedTree(page_scales=(scale,))
    workflow._snapshot = replace(workflow.snapshot,
                                 page_classification=PageClassificationResult(
                                     pages=(PageClassification(1, "Array Layout"),)),
                                 furthest_stage=AIStatisticsStage.ELEMENT_RECOGNITION,
                                 reviewed_tree=tree,
                                 element_recognition_result=ElementRecognitionResult(reviewed_tree=tree))
    payload = {**history._payload(), "workflow": workflow.history_payload()}
    payload["workflow"]["settings"].pop("_page_scales")
    project_id = history.store.create(source, payload)
    history.resume(project_id)
    tab._on_workflow_stage_clicked(0)
    tab._on_workflow_stage_clicked(2)
    assert tab.current_stage == 2
    assert tab._view_model.workflow.element_recognition_request_metadata.page_scales == (scale,)


def _workspace_tab(tmp_path):
    from support_workspace import make_gui
    from count_and_design.application.ai_statistics import AIStatisticsWorkflow, FakePageClassificationProvider
    return make_gui(AIStatisticsWorkflow(FakePageClassificationProvider()), tmp_path / "runtime")[1]


@pytest.mark.parametrize("stage", [0, 1, 2])
def test_resumed_project_can_submit_recognition_and_receive_events(history_project, monkeypatch, stage):
    from threading import Event
    from count_and_design.application.ai_statistics import Agent2ElementContract

    _, tab, history, source = history_project
    ai = tab._view_model
    workflow = ai.workflow
    classification = PageClassificationResult(
        pages=(PageClassification(1, "Array Layout" if stage == 2 else "Overall Layout"),),
        page_images=LazyPageImages(source, 1, width=100, height=200),
    )
    workflow.configure_agent2_contract(Agent2ElementContract.from_overall_site((sample_agent2_extraction(),)))
    workflow.update_overall_site_review((sample_agent2_extraction(),), "P-N")
    workflow._snapshot = replace(
        workflow.snapshot,
        page_classification=classification if stage else None,
        overall_site_extractions=(sample_agent2_extraction(),) if stage == 2 else (),
        overall_site_orientation="P-N",
        furthest_stage=AIStatisticsStage.from_index(stage),
        stage_statuses=tuple(AIStatisticsStageStatus.CONFIRMED if i < stage
                             else AIStatisticsStageStatus.WAITING for i in range(4)),
    )
    target = history.store.create(source, history._payload())
    history.resume(target)
    ai.set_current_stage(stage)
    entered = Event()
    result = object()
    finished = []
    signals = (ai.classification_finished, ai.information_recognition_finished, ai.element_finished)
    signals[stage].connect(finished.append)

    def recognize(selected, ticket, context):
        assert selected.index == stage
        entered.set()
        return result

    monkeypatch.setattr(ai._recognition, "_run_stage", recognize)
    assert ai.start_ai_model()
    assert entered.wait(2)
    assert ai._recognition.jobs.wait(ai._recognition._last_job_id, 2).status == "succeeded"
    assert not ai._closed
    assert ai._timer.isActive()
    ai._drain()
    assert finished == [result]
    assert set(ai._workspace.review.stage_reviews) >= {str(i) for i in range(stage)}


def test_delete_current_history_project_allows_new_import_and_recognition(history_project):
    _, tab, history, source = history_project
    history.delete(history.project_id)
    tab.load_pdf_for_tools(source, project_type="Harness or IBEX", eor="EVS")
    assert not tab._view_model._closed
    assert not tab._view_model._recognition._shutdown
    assert tab._view_model.state.run_enabled


def test_history_preserves_export_path_after_workspace_migration(history_project, tmp_path):
    app, tab, history, source = history_project
    export_path = tmp_path / "reviewed.json"
    app._session._current_file = export_path
    history.flush()
    payload, _ = history.store.load(history.project_id)
    assert payload["export_path"] == str(export_path)
