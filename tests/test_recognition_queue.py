"""Agent3 admission is FIFO across windows; Agent1/2 remain independent."""

import os
import subprocess
import sys
import sqlite3
import time
from threading import Event
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from count_and_design.application.recognition_queue import RecognitionTicket
from count_and_design.application.ai_statistics import AIStatisticsWorkflow
from count_and_design.application.ai_statistics.models import PageClassification, PageClassificationResult
from count_and_design.application.workspace.errors import WorkspaceBusy
from count_and_design.application.workspace.recognition import RecognitionSession


pytestmark = [pytest.mark.integration, pytest.mark.slow]


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def isolated_queue(tmp_path, monkeypatch):
    monkeypatch.setenv("COUNT_DESIGN_QUEUE_DIR", str(tmp_path / "queue"))


def wait_for(condition):
    for _ in range(600):
        if condition():
            return
        QTest.qWait(10)
    pytest.fail("Recognition queue did not advance")


def test_fifo_cancellation_and_no_duplicate_admission():
    first, second, third = RecognitionTicket(), RecognitionTicket(), RecognitionTicket()
    try:
        assert first.poll() == (True, 0)
        assert second.poll() == (False, 1)
        assert third.poll() == (False, 2)
        second.close()
        assert third.poll() == (False, 1)
        first.close()
        assert third.poll() == (True, 0)
    finally:
        first.close()
        second.close()
        third.close()


def test_killed_process_cannot_leave_queue_blocked():
    code = ("from count_and_design.application.recognition_queue import RecognitionTicket; "
            "t=RecognitionTicket(); print(t.poll(), flush=True); input()")
    child = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    ticket = None
    try:
        assert child.stdout.readline().strip() == "(True, 0)"
        ticket = RecognitionTicket()
        assert ticket.poll() == (False, 1)
        child.terminate()
        child.wait(timeout=15)
        # Windows can signal process exit a few milliseconds before releasing
        # its byte-range locks. The UI already polls rather than blocking.
        wait_for(lambda: ticket.poll() == (True, 0))
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=15)
        if ticket is not None:
            ticket.close()


def start(rec, stage=None):
    """Submit one recognition stage; False when the session is already busy.

    ``stage=None`` runs the workflow's selected stage, like the old GUI
    view-model's ``start_ai_model()``.
    """

    target = rec.workflow.snapshot.selected_stage if stage is None else stage
    try:
        rec.start(target)
    except WorkspaceBusy:
        return False
    return True


def make_recognition(tmp_path, name, entered, release):
    def classify(*args, **kwargs):
        entered.set()
        assert release.wait(10), "test worker was not released"
        return PageClassificationResult(pages=(PageClassification(1, "Array Layout"),))
    rec = RecognitionSession(AIStatisticsWorkflow(SimpleNamespace(classify=classify)))
    rec.load_pdf(tmp_path / (name + ".pdf"), 1)
    return rec


@pytest.mark.parametrize("finish", ["success", "cancel"])
def test_two_windows_run_concurrently(tmp_path, app, finish):
    entered_a, entered_b, release_a, release_b = Event(), Event(), Event(), Event()
    a = make_recognition(tmp_path, "A", entered_a, release_a)
    b = make_recognition(tmp_path, "B", entered_b, release_b)
    try:
        assert start(a)
        wait_for(entered_a.is_set)
        assert start(b)
        wait_for(entered_b.is_set)
        assert a.is_running and b.is_running
        assert not a.recognition_queued and not b.recognition_queued
        assert a.recognition_ticket.directory != b.recognition_ticket.directory
        assert not start(a) and not start(b)
        with pytest.raises(WorkspaceBusy):
            b.load_pdf(tmp_path / "replacement.pdf", 1)
        if finish == "cancel":
            a.cancel()
            QTest.qWait(350)
            assert a.is_running  # Its own slot stays held until worker exit.
            assert b.is_running and not b.recognition_cancelled
        release_a.set()
        wait_for(lambda: not a.is_running)
        assert b.is_running
        release_b.set()
        wait_for(lambda: not b.is_running)
        assert b.workflow.snapshot.pdf_path.name == "B.pdf"
        assert b.workflow.snapshot.page_classification is not None
    finally:
        release_a.set()
        release_b.set()
        assert a.shutdown()
        assert b.shutdown()


def test_cancel_and_close_queued_window_without_starting_worker(tmp_path, app):
    entered, release = Event(), Event()
    rec = make_recognition(tmp_path, "waiting", entered, release)
    blocker = RecognitionTicket(rec.recognition_directory)
    try:
        assert start(rec)
        rec.cancel()
        assert rec.recognition_cancelled
        assert not rec.is_running and not rec.recognition_queued
        assert rec.workflow.is_run_enabled() or rec.workflow.is_overall_site_run_enabled()
        assert start(rec)
        assert rec.shutdown()
        assert not entered.is_set()
        assert not rec.is_running
    finally:
        release.set()
        rec.shutdown()
        blocker.close()


@pytest.mark.parametrize("action", ["resume", "cancel"])
def test_busy_database_retains_retry_and_allows_cancellation(tmp_path, app, action):
    entered, release = Event(), Event()
    rec = make_recognition(tmp_path, "busy-db", entered, release)
    blocker = RecognitionTicket(rec.recognition_directory)
    db = None
    try:
        assert start(rec)
        db = sqlite3.connect(rec.recognition_directory / "queue.sqlite3")
        db.execute("BEGIN EXCLUSIVE")
        QTest.qWait(800)  # Exercise real busy-DB retries while SQLite is locked.
        assert rec.recognition_queued
        status = rec.current_job_status()
        assert status is not None and status.status == "queued", status
        assert status.error is None and not entered.is_set()
        blocker.close()  # Completion also remains possible while DB is locked.
        if action == "cancel":
            started = time.monotonic()
            rec.cancel()
            # Cancel must not block on the worker; the bound only has to catch a
            # synchronous wait, not measure latency.
            assert time.monotonic() - started < 5
            assert not rec.is_running
        db.rollback()
        db.close()
        db = None
        if action == "resume":
            wait_for(entered.is_set)
            release.set()
            wait_for(lambda: not rec.is_running)
        else:
            QTest.qWait(350)
            assert not entered.is_set()
        following = RecognitionTicket()
        try:
            assert following.poll() == (True, 0)
        finally:
            following.close()
    finally:
        if db is not None:
            db.rollback()
            db.close()
        release.set()
        rec.shutdown()
        blocker.close()


def test_queued_navigation_browses_results_without_changing_task_stage(tmp_path, app):
    entered, release = Event(), Event()
    rec = make_recognition(tmp_path, "browse", entered, release)
    blocker = RecognitionTicket(rec.recognition_directory)
    try:
        rec.workflow.complete_page_classification(
            PageClassificationResult(pages=(PageClassification(1, "Array Layout"),)))
        rec.confirm_current_stage()
        rec.set_current_stage(0)
        assert start(rec)
        token = rec.recognition_ticket.token
        rec.set_current_stage(0)  # Clicking the current stage is harmless.
        rec.set_current_stage(1)  # Existing stages remain available for browsing.
        assert rec.workflow.snapshot.selected_stage.index == 1 and rec.recognition_queued
        assert rec.recognition_ticket.token == token
        assert not entered.is_set()
        blocker.close()
        wait_for(entered.is_set)
        # Run the originally submitted task.
        assert rec.workflow.snapshot.selected_stage.index == 0
        release.set()
        wait_for(lambda: not rec.is_running)
    finally:
        release.set()
        rec.shutdown()
        blocker.close()


def prepared_recognition(tmp_path, name, stage, entered, release):
    from conftest import sample_agent2_extraction
    rec = make_recognition(tmp_path, name, entered, release)
    if stage == 0:
        return rec

    def recognize(*args, **kwargs):
        entered.set()
        assert release.wait(10), "test worker was not released"
        raise RuntimeError("controlled recognition failure")

    rec.workflow._overall_site_recognizer = SimpleNamespace(recognize_pages=recognize)
    rec.workflow._element_recognizer = SimpleNamespace(recognize=recognize)
    rec.workflow._element_process_runner = None
    rec.load_pdf(tmp_path / (name + ".pdf"), 2)
    rec.workflow.complete_page_classification(PageClassificationResult(
        pages=(PageClassification(1, "Array Layout"), PageClassification(2, "Overall Layout")),
        page_images={1: b"cached image", 2: b"cached image"},
    ))
    rec.confirm_current_stage()
    if stage == 2:
        rec.workflow.complete_overall_site_recognition((sample_agent2_extraction(),))
        rec.workflow.update_overall_site_orientation("P-N")
        rec.confirm_current_stage()
    return rec


@pytest.mark.parametrize("stage_a,stage_b", [(1, 0), (2, 1)])
def test_agent_stages_overlap_across_windows(tmp_path, app, stage_a, stage_b):
    entered_a, entered_b, release_a, release_b = Event(), Event(), Event(), Event()
    a = prepared_recognition(tmp_path, "A", stage_a, entered_a, release_a)
    b = prepared_recognition(tmp_path, "B", stage_b, entered_b, release_b)
    try:
        assert start(a)
        wait_for(entered_a.is_set)
        assert start(b)
        wait_for(entered_b.is_set)
        assert a.is_running and b.is_running
        assert not a.recognition_queued and not b.recognition_queued
        assert a.queue_position == b.queue_position == 0
        a.cancel()
        release_a.set()
        wait_for(lambda: not a.is_running)
        assert b.is_running and not b.recognition_cancelled
    finally:
        release_a.set()
        release_b.set()
        assert a.shutdown()
        assert b.shutdown()


def test_synchronous_recognition_does_not_wait_for_other_window(tmp_path, app):
    entered, release = Event(), Event()
    a = make_recognition(tmp_path, "A", entered, release)
    released = Event()
    released.set()
    b = make_recognition(tmp_path, "B", Event(), released)
    try:
        assert start(a)
        wait_for(entered.is_set)
        assert b.run_ai_model().total_pages == 1
        assert a.is_running
    finally:
        release.set()
        assert a.shutdown()
        assert b.shutdown()


def test_agent3_fifo_waits_for_worker_exit_and_keeps_other_agents_free(tmp_path, app):
    from count_and_design.application.ai_statistics import ElementRecognitionResult, ReviewedTree

    entered = [Event() for _ in range(4)]
    release = [Event() for _ in range(4)]
    windows = [prepared_recognition(tmp_path, str(i), 2 if i < 3 else 0, entered[i], release[i])
               for i in range(4)]
    a, b, c, classifier = windows

    def recognize(*args, **kwargs):
        entered[0].set()
        assert release[0].wait(10)
        return ElementRecognitionResult(reviewed_tree=ReviewedTree())

    a.workflow._element_recognizer.recognize = recognize
    try:
        assert start(a)
        wait_for(entered[0].is_set)
        assert start(b) and start(c)
        assert b.recognition_queued and b.queue_position == 1
        assert c.recognition_queued and c.queue_position == 2
        assert not entered[1].is_set() and not entered[2].is_set()
        assert a.recognition_ticket.directory == b.recognition_ticket.directory
        assert start(classifier)
        wait_for(entered[3].is_set)
        assert not classifier.recognition_queued
        assert not start(b)
        with pytest.raises(WorkspaceBusy):
            b.load_pdf(tmp_path / "replacement.pdf", 1)
        a.cancel()
        QTest.qWait(350)
        assert not entered[1].is_set(), "Cancellation released a still-running worker"
        release[0].set()
        wait_for(entered[1].is_set)
        assert not a.is_running
        assert c.recognition_queued and not entered[2].is_set()
        release[1].set()
        wait_for(entered[2].is_set)
        assert not b.is_running
        assert not classifier.recognition_cancelled
    finally:
        for event in release:
            event.set()
        for rec in windows:
            assert rec.shutdown()


@pytest.mark.parametrize("action", ["cancel", "close"])
def test_removing_queued_agent3_preserves_fifo_for_following_window(tmp_path, app, action):
    entered = [Event() for _ in range(3)]
    release = [Event() for _ in range(3)]
    windows = [prepared_recognition(tmp_path, str(i), 2, entered[i], release[i]) for i in range(3)]
    a, b, c = windows
    try:
        assert start(a)
        wait_for(entered[0].is_set)
        assert start(b) and start(c)
        if action == "cancel":
            b.cancel()
        else:
            assert b.shutdown()
        assert not b.is_running and not entered[1].is_set()
        wait_for(lambda: c.queue_position == 1)
        assert not entered[2].is_set()
        release[0].set()
        wait_for(entered[2].is_set)
        assert not entered[1].is_set()
    finally:
        for event in release:
            event.set()
        for rec in windows:
            assert rec.shutdown()


def test_agent3_queues_across_independent_gui_processes(tmp_path):
    code = """
import sys
import time
from pathlib import Path
from threading import Event
sys.path.insert(0, str(Path.cwd() / 'tests'))
from test_recognition_queue import prepared_recognition, start
entered, release = Event(), Event()
rec = prepared_recognition(Path(sys.argv[1]), sys.argv[2], 2, entered, release)
try:
    assert start(rec)
    if sys.argv[2] == 'first':
        deadline = time.monotonic() + 8
        while not entered.is_set():
            assert time.monotonic() < deadline
            time.sleep(.01)
        print('running', flush=True)
        input()
    else:
        assert rec.recognition_queued and rec.queue_position == 1
        assert not entered.is_set()
        print('queued', flush=True)
        input()
        deadline = time.monotonic() + 8
        while not entered.is_set():
            assert time.monotonic() < deadline, 'Agent3 queue did not advance'
            time.sleep(.01)
        assert not rec.recognition_queued
        print('advanced', flush=True)
finally:
    release.set()
    assert rec.shutdown()
"""
    processes = []
    try:
        for name, expected in [("first", "running"), ("second", "queued")]:
            child = subprocess.Popen([sys.executable, "-c", code, str(tmp_path), name],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True)
            processes.append(child)
            assert child.stdout.readline().strip() == expected
        _, err = processes[0].communicate("finish\n", timeout=15)
        assert processes[0].returncode == 0, err
        out, err = processes[1].communicate("advance\n", timeout=15)
        assert processes[1].returncode == 0, err
        assert "advanced" in out
    finally:
        for child in processes:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=15)
