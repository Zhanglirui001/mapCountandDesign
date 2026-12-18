"""Real-process recovery of acknowledged saves and interrupted SQLite writes."""

from dataclasses import replace
import hashlib
import multiprocessing
import os
from pathlib import Path

import pytest

from count_and_design.application.project_history import ProjectHistoryStore

pytestmark = [pytest.mark.integration, pytest.mark.slow]


def _history_writer(directory, connection):
    """Use the real GUI save signal, then pause inside an uncommitted write."""
    try:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        os.environ["COUNT_DESIGN_HISTORY_DIR"] = str(Path(directory) / "projects")
        from PySide6.QtGui import QPainter, QPdfWriter
        from PySide6.QtWidgets import QApplication
        from count_and_design.gui.views.main_window import MainWindow
        from count_and_design.application.ai_statistics.models import (
            AIStatisticsStage, AIStatisticsStageStatus,
        )

        _app = QApplication([])
        source = Path(directory) / "source.pdf"
        writer = QPdfWriter(str(source))
        painter = QPainter(writer)
        painter.drawText(100, 100, "Recover committed drawing after forced termination")
        painter.end()
        del writer
        window = MainWindow()
        acknowledged = []
        history = window._project_history
        history.saved.connect(acknowledged.append)
        window._ai_statistics_tab.load_pdf_for_tools(source, project_type="Harness or IBEX", eor="EVS")
        window._view_model.add_inv("Saved before crash")
        workflow = window._ai_statistics_tab._view_model.workflow
        workflow._snapshot = replace(workflow.snapshot,
                                     selected_stage=AIStatisticsStage.PAGE_CLASSIFICATION,
                                     stage_statuses=(AIStatisticsStageStatus.RUNNING,
                                                     *workflow.snapshot.stage_statuses[1:]))
        window._ai_statistics_tab._view_model._publish()
        history.flush()
        assert acknowledged[-1] == history.project_id
        payload, cached = history.store.load(history.project_id)
        connection.send(("saved", history.project_id, payload,
                         hashlib.sha256(source.read_bytes()).hexdigest(), str(source), str(cached),
                         window.statusBar().currentMessage()))
        connection.recv()
        pending, digest = history.store._pack({"unsaved": "must never replace acknowledged work"})
        with history.store._db() as db:
            db.execute("UPDATE history_projects SET snapshot=?, snapshot_sha256=? WHERE id=?",
                       (pending, digest, history.project_id))
            connection.send(("transaction_open",))
            connection.recv()  # Parent kills us here, so this cannot commit.
    except BaseException as exc:
        connection.send(("error", repr(exc)))
        raise
    finally:
        connection.close()


def test_killed_gui_recovers_last_saved_snapshot_and_pdf(tmp_path):
    from count_and_design.application.ai_statistics import AIStatisticsWorkflow
    from count_and_design.application.ai_statistics.models import AIStatisticsStageStatus

    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=_history_writer, args=(str(tmp_path), child))
    process.start()
    child.close()
    try:
        assert parent.poll(30), "GUI child did not acknowledge a save"
        message = parent.recv()
        assert message[0] == "saved", message
        _, project_id, expected, pdf_digest, source, cached, status = message
        assert status == "Saved"
        parent.send("begin_uncommitted_write")
        assert parent.poll(10), "GUI child did not open the transaction"
        assert parent.recv()[0] == "transaction_open"
        process.kill()
        process.join(10)
        assert not process.is_alive()
    finally:
        if process.is_alive():
            process.kill()
            process.join(10)
        parent.close()
        process.close()

    # The original drawing and its disposable cache must not be necessary.
    Path(source).unlink()
    Path(cached).unlink()
    reopened = ProjectHistoryStore(tmp_path / "projects")
    restored, pdf_path = reopened.load(project_id)
    assert restored == expected
    assert hashlib.sha256(pdf_path.read_bytes()).hexdigest() == pdf_digest
    workflow = AIStatisticsWorkflow()
    workflow.restore_history(restored["workflow"], pdf_path)
    assert workflow.snapshot.stage_statuses[0] is AIStatisticsStageStatus.WAITING
    assert restored["project"]["invs"][0]["name"] == "Saved before crash"


@pytest.fixture
def codex_history(qapp, tmp_path, monkeypatch):
    from PySide6.QtGui import QPainter, QPdfWriter
    from count_and_design.gui.views.main_window import MainWindow
    from support_workspace import BridgeHarness

    monkeypatch.setenv("COUNT_DESIGN_HISTORY_DIR", str(tmp_path / "projects"))
    source = tmp_path / "drawing.pdf"
    writer = QPdfWriter(str(source))
    painter = QPainter(writer)
    painter.drawText(100, 100, "Drawing reviewed through Codex")
    painter.end()
    del writer
    window = MainWindow()
    bridge = BridgeHarness(window.gateway, window.workspace, window.workspace.review)
    bridge.vm = window._ai_statistics_tab._view_model
    try:
        yield window, bridge, source
    finally:
        bridge.close()
        window.close()


def test_codex_imports_of_same_pdf_create_separate_durable_projects(codex_history):
    window, bridge, source = codex_history
    missing = bridge.dispatch("import_pdf", {"path": str(source)})
    assert missing["status"] == "requires_user_input" and missing["imported"] is False
    assert window._project_history.project_id is None
    assert bridge.vm.workflow.snapshot.pdf_path is None
    bridge.dispatch("import_pdf", {"path": str(source), "project_type": "Harness or IBEX", "eor": "EVS"})
    history = window._project_history
    first = history.project_id
    window._view_model.add_inv("First import only")
    bridge.dispatch("import_pdf", {"path": str(source), "replace_existing": True, "project_type": "Harness or IBEX", "eor": "EVS"})
    second = history.project_id
    assert first != second
    assert len(history.store.list()) == 2
    assert history.store.load(first)[0]["project"]["invs"][0]["name"] == "First import only"
    assert history.store.load(second)[0]["project"]["invs"] == []


def test_codex_context_correction_preserves_durable_project_and_pdf(codex_history):
    from count_and_design.application.project_history import decode
    window, bridge, source = codex_history
    imported = bridge.dispatch("import_pdf", {"path": str(source), "project_type": "Harness or IBEX", "eor": "EVS"})
    history = window._project_history
    project_id = history.project_id
    snapshot = bridge.vm.workflow.snapshot
    window._view_model.add_inv("Preserve this Count branch")
    preview = bridge.dispatch("preview_project_context", dict(project_id=imported["project_id"],
        base_revision=imported["revision"], project_type="LYNX Plus Cluster", eor="Revamp", reason="User confirmed the missing project context"))
    receipt = bridge.dispatch("apply_corrections", dict(project_id=imported["project_id"],
        base_revision=imported["revision"], preview_id=preview["preview_id"], request_id="context-history"))
    assert receipt["preview_matches_published"] and receipt["preserved_results"]
    assert history.project_id == project_id
    assert bridge.vm.workflow.snapshot.pdf_path == snapshot.pdf_path
    assert window._view_model.project.invs[0].name == "Preserve this Count branch"
    payload, cached = history.store.load(project_id)
    saved = decode(payload["workflow"]["snapshot"], pdf_path=cached)
    assert saved.drawing_context.project_type == "LYNX Plus Cluster"
    assert saved.drawing_context.eor == "Revamp" and saved.drawing_context_requires_review
    assert len(history.store.list()) == 1


@pytest.mark.parametrize("disk_failure", [False, True])
def test_codex_correction_success_requires_history_save(codex_history, monkeypatch, disk_failure):
    from count_and_design.application.ai_statistics import AIStatisticsWorkflow
    from count_and_design.application.ai_statistics.models import PageClassification, PageClassificationResult

    window, bridge, source = codex_history
    bridge.dispatch("import_pdf", {"path": str(source), "project_type": "Harness or IBEX", "eor": "EVS"})
    bridge.vm.workflow.complete_page_classification(PageClassificationResult(
        pages=(PageClassification(1, "Other"),)))
    bridge.vm._publish()
    evidence = bridge.dispatch("get_review_evidence", {"page_number": 1})["metadata"]
    session = bridge.session
    preview = bridge.dispatch("preview_stage_corrections", {
        "project_id": session.project_id, "base_revision": session.revision, "stage": 0,
        "changes": [{"page_number": 1, "page_type": "Array Layout"}],
        "evidence_ids": [evidence["evidence_id"]], "reason": "Reviewed source drawing",
    })
    args = {"project_id": session.project_id, "base_revision": session.revision,
            "preview_id": preview["preview_id"], "request_id": "durable-classification-correction"}
    history = window._project_history
    history.flush()
    saved = []
    history.saved.connect(saved.append)
    if disk_failure:
        def unavailable(*_):
            raise OSError("disk unavailable")
        with monkeypatch.context() as patch:
            patch.setattr(history.store, "save", unavailable)
            with pytest.raises(ValueError, match="disk unavailable"):
                bridge.dispatch("apply_corrections", args)
        assert saved == []
        assert args["request_id"] not in session._receipts
    else:
        receipt = bridge.dispatch("apply_corrections", args)
        assert receipt["request_id"] == args["request_id"]
        bridge.vm._publish()
        assert history.store.load(history.project_id)[0]
    payload, path = history.store.load(history.project_id)
    restored = AIStatisticsWorkflow()
    restored.restore_history(payload["workflow"], path)
    assert restored.snapshot.page_classification.pages[0].page_type == (
        "Other" if disk_failure else "Array Layout")


@pytest.mark.parametrize("disk_step", ["create", "load"])
def test_failed_bridge_import_preserves_current_project(codex_history, monkeypatch, disk_step):
    window, bridge, source = codex_history
    bridge.dispatch("import_pdf", {"path": str(source), "project_type": "Harness or IBEX", "eor": "EVS"})
    history = window._project_history
    previous_id = history.project_id
    previous_snapshot = bridge.vm.workflow.snapshot
    previous_review = bridge.dispatch("get_project_context")
    evidence = bridge.dispatch("get_review_evidence", {"page_number": 1})["metadata"]["evidence_id"]
    def unavailable(*args, **kwargs):
        raise OSError("history import unavailable")
    with monkeypatch.context() as patch:
        patch.setattr(history.store, disk_step, unavailable)
        with pytest.raises(ValueError, match="history import unavailable"):
            bridge.dispatch("import_pdf", {"path": str(source), "replace_existing": True,
                "project_type": "Harness or IBEX", "eor": "EVS"})
    assert history.project_id == previous_id
    assert bridge.vm.workflow.snapshot is previous_snapshot
    assert bridge.dispatch("get_project_context")["project_id"] == previous_review["project_id"]
    assert evidence in bridge.session._evidence
