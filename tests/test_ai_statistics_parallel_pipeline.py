"""Regressions for provider starvation, early drafts and disposable preparation."""

from config_fixtures import config_fixture

import asyncio
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import threading
import time
from types import SimpleNamespace

import pytest
from PIL import Image

from conftest import png_bytes
from count_and_design.application.ai.types import BoundingBox, DetectionResult
from count_and_design.application.ai_statistics.element_recognition.contracts import (
    ArrayLayoutPageInput, ElementRecognitionRequest, ElementPageResult, TrackerDefinition,
)
from count_and_design.application.ai_statistics.element_recognition.cab_contracts import LynxPageEvidence
from count_and_design.application.ai_statistics.element_recognition.service import Agent3ElementRecognizer
from count_and_design.application.ai_statistics.models import InvDraft, NodeDraft
from count_and_design.application.ai_statistics.process_task import ProcessTask, TaskCancelled, watch_parent
from count_and_design.application.ai_statistics.preprocessing import (
    BackgroundPreprocessor, read_preprocessed, preparation_signature,
)


pytestmark = [pytest.mark.integration, pytest.mark.slow]


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("ENV_FILE", str(tmp_path / "empty.env"))
    monkeypatch.setenv("COUNT_DESIGN_QUEUE_DIR", str(tmp_path / "quota"))
    monkeypatch.setenv("ROBOFLOW_JOBS", "3")


def run_thread(function):
    result, errors = [], []
    def run():
        try:
            result.append(function())
        except BaseException as exc:
            errors.append(exc)
    thread = threading.Thread(target=run)
    thread.start()
    return thread, result, errors


def eventually(predicate, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.02)
    assert predicate()


def _heartbeat(path):
    watch_parent()
    for tick in range(600):
        Path(path).write_text(str(tick))
        time.sleep(.05)


def _blocked_preparation(payload, send):
    root = Path(payload[0])
    child = multiprocessing.get_context("spawn").Process(target=_heartbeat, args=(str(root / "heartbeat"),))
    child.start()
    (root / "pids.json").write_text(json.dumps([os.getpid(), child.pid]))
    time.sleep(30)


def pid_running(pid):
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x100000, False, pid)
        if not handle:
            return False
        try:
            return kernel.WaitForSingleObject(handle, 0) == 258
        finally:
            kernel.CloseHandle(handle)
    try:
        stat = Path(f"/proc/{pid}/stat")
        if stat.exists() and stat.read_text().split(")", 1)[1].split()[0] == "Z":
            return False
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def test_hidden_preparation_stop_kills_worker_and_render_descendant_and_can_restart(tmp_path):
    background = BackgroundPreprocessor(target=_blocked_preparation)
    directory = Path(background.directory)
    all_pids = []
    try:
        for _ in range(2):
            marker = tmp_path / "pids.json"
            marker.unlink(missing_ok=True)
            background.start(tmp_path, ((1, "Array Layout"),), "IBEX")
            eventually(marker.exists)
            pids = json.loads(marker.read_text())
            all_pids.extend(pids)
            eventually((tmp_path / "heartbeat").exists)
            start = time.monotonic()
            background.stop()
            # Guard is "stop does not wait for the 30 s worker", not a latency budget.
            assert time.monotonic() - start < 10
            eventually(lambda: all(not pid_running(pid) for pid in pids), timeout=3)
        assert all_pids[0] != all_pids[2]
    finally:
        background.close()
    assert not directory.exists()
    assert all(not pid_running(pid) for pid in all_pids)


def test_hidden_preparation_coalesces_edits_while_old_worker_exits(tmp_path, monkeypatch):
    started = threading.Event()
    release = threading.Event()
    latest_started = threading.Event()
    runs = []

    class Task:
        def __init__(self):
            self.cancelled = threading.Event()

        def run(self, target, payload):
            runs.append(payload[1])
            if len(runs) == 1:
                started.set()
                assert self.cancelled.wait(5)
                assert release.wait(5)
                raise TaskCancelled()
            latest_started.set()

    monkeypatch.setattr("count_and_design.application.ai_statistics.preprocessing.ProcessTask", Task)
    background = BackgroundPreprocessor()
    first = ((1, "Array Layout"),)
    latest = ((3, "Overall Layout"),)

    def reschedule():
        background.start(tmp_path, ((2, "Array Layout"),), "IBEX")
        background.start(tmp_path, latest, "IBEX")

    try:
        background.start(tmp_path, first, "IBEX")
        assert started.wait(5)
        worker, _result, errors = run_thread(reschedule)
        try:
            worker.join(2)
            assert not worker.is_alive(), "Classification edits must not wait for process cleanup"
            assert not errors
            assert runs == [first]
        finally:
            release.set()
            worker.join()
        assert latest_started.wait(5)
        assert runs == [first, latest]
    finally:
        release.set()
        background.close()


def _quota_child(payload, send):
    from count_and_design.application.ai.llm.providers.openrouter_runtime import OpenRouterRuntime
    runtime = OpenRouterRuntime(2, name="test-shared")
    async def operation(_client):
        send("entered", os.getpid())
        await asyncio.sleep(30)
    threads = [threading.Thread(target=lambda: runtime.run(operation, 40)) for _ in range(payload)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def test_provider_budget_is_shared_across_processes_and_killed_owner_releases_slots():
    first, second = ProcessTask(), ProcessTask()
    first_count, second_entered = [], threading.Event()
    a = run_thread(lambda: first.run(_quota_child, 2, on_event=lambda *_: first_count.append(1)))
    b = None
    try:
        eventually(lambda: len(first_count) == 2)
        b = run_thread(lambda: second.run(_quota_child, 1, on_event=lambda *_: second_entered.set()))
        assert not second_entered.wait(.3)
        first.cancel()
        assert second_entered.wait(10), "Killed process retained its provider slots"
    finally:
        first.cancel()
        second.cancel()
        a[0].join(3)
        if b:
            b[0].join(3)
    assert not a[0].is_alive() and not b[0].is_alive()
    assert isinstance(a[2][0], TaskCancelled)
    assert isinstance(b[2][0], TaskCancelled)


def test_preparation_cache_requires_same_pixels_settings_and_complete_write(tmp_path, monkeypatch):
    image = png_bytes(80, 60)
    target = tmp_path / "1.local"
    target.write_bytes(pickle.dumps({"image_digest": hashlib.sha256(image).digest(),
        "settings_digest": preparation_signature(), "tracker": "saved"}))
    assert read_preprocessed(tmp_path, 1, image)["tracker"] == "saved"
    assert read_preprocessed(tmp_path, 1, png_bytes(81, 60)) == {}
    monkeypatch.setenv("AGENT3_YOLO_MAX_SIDE", "2048")
    assert read_preprocessed(tmp_path, 1, image) == {}
    target.write_bytes(b"partial")
    assert read_preprocessed(tmp_path, 1, image) == {}


class LocalPages(Agent3ElementRecognizer):
    def _recognize_page(self, *args, **kwargs):
        page, pool = args[0], args[11]
        yield (pool.submit(self.local_done.set),)
        return (ElementPageResult(page.page_number, f"INV{page.page_number}", 80, 60),
            InvDraft(name=f"INV{page.page_number}", page=page.page_number,
                     nodes=(NodeDraft(name=f"N{page.page_number}"),)), "LBD", {})


def test_blocked_lynx_cannot_starve_local_yolo_and_later_ready_page_is_published():
    release = threading.Event()
    waiting = threading.Event()
    local_done = threading.Event()
    ready_page_two = threading.Event()
    def lynx(page):
        if page.page_number == 1:
            waiting.set()
            assert release.wait(10)
        return LynxPageEvidence(page.page_number, 80, 60)
    recognizer = LocalPages(yolo=object(), node_ocr=object(), page_workers=1,
        table_recognizer=SimpleNamespace(recognize=lambda _: None),
        lynx_provider=SimpleNamespace(recognize=lynx))
    recognizer.local_done = local_done
    request = ElementRecognitionRequest(tuple(ArrayLayoutPageInput(n, png_bytes(80, 60)) for n in (1, 2)),
        (TrackerDefinition("two", 2),), project_type="LYNX")
    def partial(result):
        if any(page.page_number == 2 for page in result.pages):
            ready_page_two.set()
    thread, results, errors = run_thread(lambda: recognizer.recognize_stream(request, request.pages, on_partial=partial))
    try:
        assert waiting.wait(5)
        assert local_done.wait(5)
        assert ready_page_two.wait(5), errors
        assert thread.is_alive(), "Test did not hold the first page"
    finally:
        release.set()
        thread.join(5)
    assert not errors
    assert [page.page_number for page in results[0].pages] == [1, 2]


def test_agent2_extracts_first_ready_page_while_second_locator_is_blocked(monkeypatch):
    from count_and_design.application.ai_statistics.info_recognition.overall_site import Agent2OverallSiteRecognizer, OverallSiteExtraction
    from count_and_design.application.config import OverallSiteExtractionConfig
    recognizer = Agent2OverallSiteRecognizer(mineru=object(), config=config_fixture(OverallSiteExtractionConfig))
    release, waiting, first_done = threading.Event(), threading.Event(), threading.Event()
    def locate(number, *_args, **_kwargs):
        if number == 2:
            waiting.set()
            assert release.wait(10)
        return [{"type": "table", "bbox": [0, 0, 1000, 1000]}], {}
    def extract(items, **_kwargs):
        if items[0].page_number == 1:
            first_done.set()
        return [OverallSiteExtraction(page_number=item.page_number) for item in items]
    monkeypatch.setattr(recognizer, "_locate_table_content", locate)
    monkeypatch.setattr(recognizer, "_extract_prepared_batch", extract)
    thread, result, errors = run_thread(lambda: recognizer.recognize_pages({1: png_bytes(80, 60), 2: png_bytes(80, 60)}))
    try:
        assert waiting.wait(5)
        assert first_done.wait(5), "First extraction waited for all locations"
    finally:
        release.set()
        thread.join(5)
    assert not errors
    assert [item.page_number for item in result[0]] == [1, 2]


def test_lynx_scale_and_cab_start_before_slow_label_boxes_finish():
    from count_and_design.application.ai_statistics.element_recognition.lynx_providers import CompositeLynxPageProvider
    release, boxes_started, scale_started, cab_started = (threading.Event() for _ in range(4))
    def boxes(page, **_):
        boxes_started.set()
        assert release.wait(5)
        return LynxPageEvidence(1, 80, 60)
    provider = CompositeLynxPageProvider(cluster_boxes=SimpleNamespace(recognize=boxes),
        scale=SimpleNamespace(recognize=lambda _: scale_started.set()),
        cab=SimpleNamespace(detect_page=lambda _: (cab_started.set() or ())))
    thread, result, errors = run_thread(lambda: provider.recognize(ArrayLayoutPageInput(1, png_bytes(80, 60))))
    try:
        assert boxes_started.wait(5)
        assert scale_started.wait(5) and cab_started.wait(5)
    finally:
        release.set()
        thread.join(5)
        provider.close()
    assert not errors


def test_agent1_starts_hidden_work_before_confirmation_and_document_changes_stop_it(tmp_path, monkeypatch):
    from count_and_design.application.ai_statistics import AIStatisticsWorkflow, PageClassification, PageClassificationResult
    from count_and_design.application.workspace.recognition import RecognitionSession
    events = []
    class Background:
        directory = str(tmp_path)
        def start(self, path, pages, project_type):
            events.append(("start", Path(path).name, pages))
        def stop(self):
            events.append(("stop",))
        def close(self):
            events.append(("close",))
    monkeypatch.setattr("count_and_design.application.ai_statistics.workflow.BackgroundPreprocessor", Background)
    result = PageClassificationResult(pages=(PageClassification(1, "Array Layout"),), page_images={1: png_bytes(80, 60)})
    workflow = AIStatisticsWorkflow(SimpleNamespace(classify=lambda *_a, **_k: result), auto_warm_element_runtime=True)
    workflow.load_pdf(tmp_path / "first.pdf", 1)
    workflow.run_page_classification()
    assert events == [("start", "first.pdf", [(1, "Array Layout")])]
    assert workflow.snapshot.selected_stage.index == 0
    rec = RecognitionSession(workflow)
    assert not rec.is_running, "Hidden preparation must not hold the UI recognition lane"
    workflow.load_pdf(tmp_path / "second.pdf", 1)
    assert events[-1] == ("close",)
    workflow.run_page_classification()
    assert rec.shutdown()
    assert events[-1] == ("close",)


def test_precomputed_yolo_and_node_crops_are_consumed_without_repeating_detection():
    from count_and_design.application.ai.yolo.result import YoloResult
    detection = DetectionResult("Node", .99, BoundingBox(4, 4, 140, 100), 0)
    class Yolo:
        def detect(self, *_a, **_k):
            raise AssertionError("YOLO was repeated despite a valid local result")
    crop = png_bytes(30, 20)
    cached = {"tracker": YoloResult("tracker", "", "", [detection]),
        "box": YoloResult("box", "", "", []), "scale_x": 1, "scale_y": 1,
        "tracker_size": (160, 120), "detect_size": (80, 60), "node_crops": (crop,)}
    calls = []
    def parse(image, **_):
        calls.append(image)
        return SimpleNamespace(markdown="INV1-CBX-01", raw={})
    recognizer = Agent3ElementRecognizer(yolo=Yolo(), table_recognizer=SimpleNamespace(recognize=lambda _: None),
        node_ocr=SimpleNamespace(parse_file=parse))
    request = ElementRecognitionRequest((ArrayLayoutPageInput(1, png_bytes(80, 60), preprocessed=cached),),
                                         (TrackerDefinition("two", 2),))
    result = recognizer.recognize(request)
    assert calls == [crop]
    assert result.has_output
    assert result.pages[0].detections[0].bbox == BoundingBox(2, 2, 70, 50)
    assert not any("DETECTION_FAILED" in issue.code for issue in result.all_issues)


def test_regions_finish_independently_publish_drafts_and_retry_only_failed_calls(tmp_path):
    from count_and_design.application.ai_statistics.element_recognition.lynx_cluster_adapter import RecognizedClusterBoxProvider
    from count_and_design.application.ai_statistics.element_recognition.drawing_ocr import png_bytes as encode
    from PIL import Image, ImageDraw
    image = Image.new("RGB", (80, 60), "white")
    ImageDraw.Draw(image).rectangle((45, 0, 79, 59), fill="black")
    page = ArrayLayoutPageInput(1, encode(image), preprocessed={"_cache_dir": str(tmp_path)})
    regions = (BoundingBox(0, 0, 30, 30), BoundingBox(50, 0, 79, 30))
    release, first_started, second_ready = threading.Event(), threading.Event(), threading.Event()
    counts = {"slow": 0, "fast": 0}
    class Recognizer:
        def recognize(self, data):
            from io import BytesIO
            with Image.open(BytesIO(data)) as crop:
                slow = crop.getpixel((0, 0))[0] > 128
                size = crop.size
            key = "slow" if slow else "fast"
            counts[key] += 1
            if slow and counts[key] == 1:
                first_started.set()
                assert release.wait(5)
                raise ValueError("one region failed")
            return {"model": {"image": {"width": size[0], "height": size[1]}},
                "detections": {"labels": [], "boxes": []}, "relations": []}
    provider = RecognizedClusterBoxProvider(object(), recognizer=Recognizer())
    partials = []
    def partial(evidence):
        partials.append(evidence)
        if evidence.debug["label_box_runs"][0]["region_index"] == 2:
            second_ready.set()
    provider.on_partial = partial
    thread, result, errors = run_thread(lambda: provider.recognize(page, regions=regions))
    try:
        assert first_started.wait(5)
        assert second_ready.wait(5), "Ready region was hidden behind the slow first region"
    finally:
        release.set()
        thread.join(5)
    try:
        assert not errors
        assert counts == {"slow": 1, "fast": 1}
        provider.recognize(page, regions=regions)
        assert counts == {"slow": 2, "fast": 1}
    finally:
        provider.close()


def test_request_deadline_includes_quota_wait_and_does_not_issue_expired_request():
    from count_and_design.application.ai.llm.providers.openrouter_runtime import OpenRouterRuntime
    from count_and_design.application.ai.llm.deadline import recognition_deadline
    from count_and_design.application.ai.llm.types import LlmServiceError
    entered, release = threading.Event(), threading.Event()
    runtime = OpenRouterRuntime(1, name="deadline-test")
    async def blocking(_client):
        entered.set()
        while not release.is_set():
            await asyncio.sleep(.01)
    thread, _, errors = run_thread(lambda: runtime.run(blocking, 10))
    assert entered.wait(5)
    sent = []
    async def expired(_client):
        sent.append(True)
    try:
        start = time.monotonic()
        with pytest.raises(LlmServiceError, match="time limit"), recognition_deadline(.1):
            runtime.run(expired, 60)
        # The deadline itself is 0.1 s; allow for a loaded machine without letting a
        # missing deadline (which would block for the 60 s budget) pass.
        assert time.monotonic() - start < 5
        assert sent == []
    finally:
        release.set()
        thread.join(3)
        runtime.close()
    assert not errors


def test_pending_render_and_mineru_release_the_only_agent2_local_worker(monkeypatch):
    from concurrent.futures import Future
    from count_and_design.application.ai_statistics.info_recognition.overall_site import (
        Agent2OverallSiteRecognizer, OverallSiteExtraction, _DeferredMineruLocation,
    )
    from count_and_design.application.config import OverallSiteExtractionConfig
    monkeypatch.setenv("AGENT2_PREPARE_WORKERS", "1")
    pending_render = Future()
    class Pages(dict):
        futures = {1: pending_render}
        def __getitem__(self, number):
            return pending_render.result() if number == 1 else super().__getitem__(number)
    pages = Pages({n: png_bytes(80, 60) for n in (1, 2, 3)})
    release, mineru_started, third_ready = threading.Event(), threading.Event(), threading.Event()
    content = [{"type": "table", "bbox": [0, 0, 1000, 1000]}]
    recognizer = Agent2OverallSiteRecognizer(mineru=object(), config=config_fixture(OverallSiteExtractionConfig))
    def locate(number, *_args, **_kwargs):
        return _DeferredMineruLocation({}) if number == 2 else (content, {})
    def mineru(*_args, **_kwargs):
        mineru_started.set()
        assert release.wait(5)
        return SimpleNamespace(content_list=content)
    def extract(items, **_kwargs):
        if any(item.page_number == 3 for item in items):
            third_ready.set()
        return [OverallSiteExtraction(page_number=item.page_number) for item in items]
    monkeypatch.setattr(recognizer, "_locate_table_content", locate)
    monkeypatch.setattr(recognizer, "_run_mineru", mineru)
    monkeypatch.setattr(recognizer, "_extract_prepared_batch", extract)
    thread, results, errors = run_thread(lambda: recognizer.recognize_pages(pages))
    try:
        assert mineru_started.wait(5)
        assert third_ready.wait(5), "A render/MinerU wait occupied the only local worker"
    finally:
        pending_render.set_result(png_bytes(80, 60))
        release.set()
        thread.join(5)
    assert not errors
    assert [item.page_number for item in results[0]] == [1, 2, 3]


def test_slow_label_ocr_does_not_occupy_the_only_roboflow_slot(monkeypatch):
    from count_and_design.application.ai_statistics.element_recognition.lynx_cluster_adapter import RecognizedClusterBoxProvider
    from count_and_design.application.ai_statistics.element_recognition.drawing_ocr import DrawingOcr
    monkeypatch.setenv("ROBOFLOW_JOBS", "1")
    ocr_started, second_requested, release = (threading.Event() for _ in range(3))
    class Recognizer:
        calls = 0
        def recognize(self, _data):
            self.calls += 1
            if self.calls == 2:
                assert ocr_started.wait(5)
                second_requested.set()
            return {"model": {"image": {"width": 30, "height": 30}},
                "detections": {"labels": [{"id": 1, "xyxy": [1, 1, 20, 8]}],
                               "boxes": [{"id": 2, "xyxy": [1, 10, 20, 25]}]},
                "relations": [{"status": "matched", "box_id": 2, "label_id": 1}]}
    class SlowOcr(DrawingOcr):
        def read_label_bytes(self, images, **_kwargs):
            ocr_started.set()
            assert release.wait(5)
            return tuple("INV1-CBX-01" for _ in images)
    provider = RecognizedClusterBoxProvider(SlowOcr(), recognizer=Recognizer())
    page = ArrayLayoutPageInput(1, png_bytes(80, 60))
    regions = (BoundingBox(0, 0, 30, 30), BoundingBox(50, 0, 79, 30))
    thread, results, errors = run_thread(lambda: provider.recognize(page, regions=regions))
    try:
        assert ocr_started.wait(5)
        assert second_requested.wait(5), "Label OCR retained the sole Roboflow worker"
        assert thread.is_alive()
    finally:
        release.set()
        thread.join(5)
        provider.close()
    assert not errors
    assert len(results[0].boxes) == 2


def test_hidden_preparation_uses_only_local_detectors_and_saves_reusable_node_crops(tmp_path, monkeypatch):
    monkeypatch.setenv("ENV_FILE", str(tmp_path / "unused.env"))
    monkeypatch.setenv("BACKGROUND_CPU_THREADS", "3")
    monkeypatch.setenv("AGENT3_CPU_THREADS", "7")
    from count_and_design.application.ai_statistics.preprocessing import _prepare_document
    from count_and_design.application.ai_statistics.info_recognition.overall_site import Agent2OverallSiteRecognizer
    from count_and_design.application.config import OverallSiteExtractionConfig
    from count_and_design.application.ai.yolo.result import YoloResult
    from count_and_design.application.ai.yolo.runtime import TRACKER_MODEL_TYPE
    image = png_bytes(80, 60)
    def unexpected(*_args, **_kwargs):
        raise AssertionError("Speculative preparation invoked a paid provider")
    class LocalYolo:
        def configure_parallelism(self, *_args, cpu_threads):
            assert cpu_threads == 3
        def detect(self, image, *, model_type, opencv_letterbox=False):
            assert model_type == TRACKER_MODEL_TYPE
            assert image.size == (160, 120) and opencv_letterbox
            return YoloResult("local", "", "", [DetectionResult("Node", .99, BoundingBox(4, 4, 140, 100), 0)])
    detector = SimpleNamespace(configure_parallelism=lambda *_args: None,
        detect=lambda *_args, **_kw: [DetectionResult("table", .99, BoundingBox(1, 1, 70, 40), 0)])
    table = SimpleNamespace(_schedule_detector=lambda: detector,
        _expand_yolo_bbox=lambda bbox: bbox,
        config=SimpleNamespace(yolo_detection_confidence=.2, yolo_fallback_confidence=.8, strategy="yolo_openrouter"))
    regions = (BoundingBox(0, 0, 30, 30),)
    content = [{"type": "table", "bbox": [0, 0, 1000, 1000]}]
    class OverallLocator:
        config = config_fixture(OverallSiteExtractionConfig)
        def __init__(self, **_kwargs):
            pass
        def _schedule_detector(self):
            return detector
        def _locate_table_content(self, *_args, **_kwargs):
            return content, {"table_bbox_source": "yolo"}
    monkeypatch.setattr("count_and_design.application.ai_statistics.pdf_rendering.render_high_resolution_page",
                        lambda *_args, **_kwargs: image)
    monkeypatch.setattr("count_and_design.application.ai_statistics.element_recognition.service.render_high_resolution_page_image",
                        lambda *_args, **_kwargs: Image.new("RGB", (160, 120)))
    monkeypatch.setattr("count_and_design.application.ai.yolo.YoloClient.from_defaults", lambda: LocalYolo())
    monkeypatch.setattr("count_and_design.application.ai_statistics.element_recognition.block_diagram_table.recognizer.BlockDiagramTableRecognizer.from_env",
                        lambda **_kwargs: table)
    monkeypatch.setattr("count_and_design.application.ai_statistics.element_recognition.page_regions.YoloPageRegionProvider",
                        lambda _path, *, label: SimpleNamespace(label=label, recognize=lambda _page: regions))
    monkeypatch.setattr("count_and_design.application.ai_statistics.info_recognition.overall_site.Agent2OverallSiteRecognizer", OverallLocator)
    monkeypatch.setattr("count_and_design.application.ai.roboflow.client.RoboflowClient.run_workflow", unexpected)
    _prepare_document(("drawing.pdf", ((1, "Array Layout"), (2, "Overall Layout")), "LYNX", str(tmp_path)), lambda *_args: None)
    saved = read_preprocessed(tmp_path, 1, (tmp_path / "1.png").read_bytes())
    assert os.environ["AGENT3_CPU_THREADS"] == "7"
    assert saved["tracker_size"] == (160, 120)
    assert len(saved["node_crops"]) == 1
    assert saved["regions:Cluster"] == regions
    assert saved["regions:Scale"] == regions
    assert (tmp_path / "2.overall.png").exists()
    foreground = Agent2OverallSiteRecognizer(mineru=object(), config=OverallLocator.config, preprocess_dir=str(tmp_path))
    monkeypatch.setattr(foreground, "_schedule_detector", unexpected)
    located, meta = foreground._locate_table_content(2, (tmp_path / "2.overall.png").read_bytes())
    assert located == content and meta["preprocessed"]


def test_page_deltas_preserve_other_ready_pages_and_new_runs_drop_old_drafts(tmp_path):
    from count_and_design.application.ai_statistics import AIStatisticsWorkflow, PageClassification, PageClassificationResult
    from count_and_design.application.ai_statistics.element_recognition.contracts import ElementRecognitionResult
    from count_and_design.application.ai_statistics.models import ReviewedTree
    from conftest import sample_agent2_extraction
    classification = PageClassificationResult(pages=(PageClassification(1, "Overall Layout"),
        PageClassification(2, "Array Layout"), PageClassification(3, "Array Layout")))
    workflow = AIStatisticsWorkflow(SimpleNamespace(classify=lambda *_args, **_kwargs: classification))
    workflow.load_pdf(tmp_path / "drawing.pdf", 3)
    workflow.run_page_classification()
    workflow.confirm_current_stage()
    workflow.complete_overall_site_recognition((sample_agent2_extraction(),))
    workflow.update_overall_site_orientation("P-N")
    workflow.confirm_current_stage()
    def delta(number, name):
        return ElementRecognitionResult(
            ReviewedTree(invs=(InvDraft(name, page=number, nodes=(NodeDraft(name="N1"),)),)),
            pages=(ElementPageResult(number, name, 80, 60),), raw={"partial": True, "page_delta": True})
    workflow.begin_element_recognition()
    workflow.update_element_partial(delta(3, "ready3"))
    workflow.update_element_partial(delta(2, "ready2"))
    workflow.update_element_partial(delta(3, "updated3"))
    partial = workflow.snapshot.element_recognition_result
    assert [page.inv_name for page in partial.pages] == ["ready2", "updated3"]
    assert [inv.name for inv in partial.reviewed_tree.invs] == ["ready2", "updated3"]
    workflow.complete_element_recognition(partial)
    workflow.begin_element_recognition()
    workflow.update_element_partial(delta(2, "new2"))
    assert [page.inv_name for page in workflow.snapshot.element_recognition_result.pages] == ["new2"]
    workflow.complete_element_recognition(delta(2, "new2"))
    workflow.confirm_current_stage(defer_validation=True)
    workflow.load_pdf(tmp_path / "another.pdf", 1)
    workflow.complete_validation(object())
    assert workflow.snapshot.validation_report is None


def test_background_mineru_wait_does_not_block_later_local_yolo_and_location_is_cached(tmp_path, monkeypatch):
    from count_and_design.application.ai_statistics.preprocessing import _prepare_document
    from count_and_design.application.ai_statistics.element_recognition.block_diagram_table.common import TableLocation
    from count_and_design.application.ai.yolo.result import YoloResult
    from count_and_design.application.ai.yolo.runtime import TRACKER_MODEL_TYPE
    first_waiting, second_detected, release = (threading.Event() for _ in range(3))
    class LocalYolo:
        calls = 0
        def configure_parallelism(self, *_args, cpu_threads):
            assert cpu_threads > 0
        def detect(self, _image, *, model_type, opencv_letterbox=False):
            if model_type == TRACKER_MODEL_TYPE:
                assert opencv_letterbox
                self.calls += 1
                if self.calls == 2:
                    second_detected.set()
            return YoloResult("local", "", "", [])
    class Locator:
        config = SimpleNamespace(yolo_detection_confidence=.2, yolo_fallback_confidence=.8, strategy="mineru_glm")
        def _schedule_detector(self):
            return SimpleNamespace(configure_parallelism=lambda *_args: None, detect=lambda *_args, **_kw: [])
        def locate(self, *_args):
            first_waiting.set()
            assert release.wait(5)
            return TableLocation(BoundingBox(0, 0, 1, 1), "mineru")
    monkeypatch.setattr("count_and_design.application.ai_statistics.pdf_rendering.render_high_resolution_page",
                        lambda *_args, **_kwargs: png_bytes(80, 60))
    monkeypatch.setattr("count_and_design.application.ai_statistics.element_recognition.service.render_high_resolution_page_image",
                        lambda *_args, **_kwargs: Image.new("RGB", (160, 120)))
    monkeypatch.setattr("count_and_design.application.ai.yolo.YoloClient.from_defaults", lambda: LocalYolo())
    monkeypatch.setattr("count_and_design.application.ai_statistics.element_recognition.block_diagram_table.recognizer.BlockDiagramTableRecognizer.from_env",
                        lambda **_kwargs: Locator())
    thread, _, errors = run_thread(lambda: _prepare_document(
        ("drawing.pdf", ((1, "Array Layout"), (2, "Array Layout")), "IBEX", str(tmp_path)), lambda *_args: None))
    try:
        assert first_waiting.wait(5)
        assert second_detected.wait(5), "Free MinerU blocked the local preparation lane"
    finally:
        release.set()
        thread.join(5)
    assert not errors
    for number in (1, 2):
        cached = read_preprocessed(tmp_path, number, (tmp_path / f"{number}.png").read_bytes())
        assert cached["complete"] and cached["table_location"].source == "mineru"


def test_background_overall_mineru_layout_is_reused_without_vision_or_roboflow(tmp_path, monkeypatch):
    from count_and_design.application.ai_statistics.preprocessing import _prepare_document
    from count_and_design.application.ai_statistics.info_recognition.overall_site import Agent2OverallSiteRecognizer
    from count_and_design.application.config import OverallSiteExtractionConfig
    monkeypatch.setenv("AGENT2_OVERALL_TABLE_STRATEGY", "mineru_glm")
    content = [{"type": "table", "bbox": [0, 0, 1000, 1000]}]
    calls = []
    class Mineru:
        def parse_file(self, image, **_kwargs):
            calls.append(image)
            return SimpleNamespace(content_list=content)
    def unexpected(*_args, **_kwargs):
        raise AssertionError("Free preparation invoked a paid provider")
    monkeypatch.setattr("count_and_design.application.ai_statistics.info_recognition.overall_site.MinerUOcrService", Mineru)
    monkeypatch.setattr(Agent2OverallSiteRecognizer, "_vision_llm", unexpected)
    monkeypatch.setattr("count_and_design.application.ai.roboflow.client.RoboflowClient.run_workflow", unexpected)
    monkeypatch.setattr("count_and_design.application.ai_statistics.pdf_rendering.render_high_resolution_page",
                        lambda *_args, **_kwargs: png_bytes(80, 60))
    _prepare_document(("drawing.pdf", ((1, "Overall Layout"),), "LYNX", str(tmp_path)), lambda *_args: None)
    assert len(calls) == 1
    foreground = Agent2OverallSiteRecognizer(config=OverallSiteExtractionConfig.from_env(), preprocess_dir=str(tmp_path))
    located, meta = foreground._locate_table_content(1, (tmp_path / "1.overall.png").read_bytes())
    assert located == content and meta["preprocessed"]
    assert len(calls) == 1
