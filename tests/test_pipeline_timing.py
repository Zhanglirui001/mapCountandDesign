"""Observable timing, CAB shared limits, and access-denial regression coverage."""

from config_fixtures import config_fixture

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from io import BytesIO
import json
from threading import Event, Lock
import asyncio
import httpx
from unittest.mock import Mock, patch

import pytest
from PIL import Image

from count_and_design.application.ai.roboflow import RoboflowClient, RoboflowServiceError
from count_and_design.application.config import RoboflowConfig
from count_and_design.application.ai_statistics import timing
from count_and_design.application.ai_statistics.element_recognition.contracts import Agent3ProgressUpdate
from count_and_design.application.ai_statistics.element_recognition.lynx_providers import TiledCabDetector

pytestmark = pytest.mark.unit


@pytest.fixture
def journal(tmp_path, monkeypatch):
    monkeypatch.setenv("COUNT_DESIGN_PIPELINE_LOG_DIR", str(tmp_path))
    monkeypatch.setattr(timing, "_journal_handler", None)
    yield tmp_path
    if timing._journal_handler is not None:
        timing._journal_handler.close()


def test_timing_persists_start_before_completion_and_failed_end(journal):
    records = []
    with pytest.raises(ValueError), timing.timed(records, "inference", page_number=3):
        lines = next(journal.glob("pipeline-*.jsonl")).read_text(encoding="utf-8").splitlines()
        assert json.loads(lines[-1])["event"] == "start"
        raise ValueError("failed")
    record = records[0]
    assert record["status"] == "failed"
    assert record["error_type"] == "ValueError"
    assert datetime.fromisoformat(record["started_at"]) <= datetime.fromisoformat(record["ended_at"])
    assert record["duration_ms"] >= 0
    assert json.loads(next(journal.glob("pipeline-*.jsonl")).read_text(encoding="utf-8").splitlines()[-1])["event"] == "end"


def test_stage_timeline_retains_quota_phases_and_distinct_node_tasks(journal):
    timeline = timing.StageTimeline()
    for identifier in ("node:1", "node:2"):
        for status, detail in (("running", ""), ("progress", "Waiting for provider quota"),
                               ("progress", "Calling provider"), ("completed", "")):
            timeline.observe(Agent3ProgressUpdate("node_ocr", status, 1, detail, task_id=identifier))
    rows = timeline.snapshot()
    assert len(rows) == 2
    assert all(row["status"] == "completed" and row["duration_ms"] >= 0 for row in rows)
    assert [event["detail"] for event in rows[0]["events"]] == ["Waiting for provider quota", "Calling provider"]
    assert all(row["thread_name"] and row["process_id"] for row in rows)


@pytest.mark.parametrize("workers", [4, 8])
def test_cab_shares_workers_across_pages_and_reports_each_tile(monkeypatch, journal, workers):
    monkeypatch.setenv("AGENT3_CAB_WORKERS", str(workers))
    monkeypatch.setenv("AGENT3_CAB_THREADS", str(workers * 2))
    lock, ready, release = Lock(), Event(), Event()
    class Detector:
        active = peak = 0
        def configure_parallelism(self, configured_workers, threads):
            assert (configured_workers, threads) == (workers, 2)
        def detect(self, image):
            assert image.width > 0
            with lock:
                self.active += 1
                self.peak = max(self.peak, self.active)
                if self.active == workers:
                    ready.set()
            try:
                assert release.wait(5)
                return []
            finally:
                with lock:
                    self.active -= 1
    source = BytesIO()
    Image.new("RGB", (100, 100), "white").save(source, format="PNG")
    detector = Detector()
    cab = TiledCabDetector("unused.onnx", columns=2, rows=2, detector=detector)
    debug = [{} for _ in range(4)]
    updates = [[] for _ in range(4)]
    try:
        with ThreadPoolExecutor(4) as pages:
            futures = [pages.submit(cab.detect, source.getvalue(), debug=debug[index],
                                   on_tile=lambda metadata, status, index=index: updates[index].append((metadata[:2], status)))
                       for index in range(4)]
            try:
                assert ready.wait(5), "CAB did not reach the configured inference concurrency"
            finally:
                release.set()
            assert [future.result(5) for future in futures] == [()] * 4
    finally:
        cab.close()
    assert detector.peak == workers
    for data, events in zip(debug, updates):
        assert [(tile["row"], tile["column"]) for tile in data["tiles"]] == [(0, 0), (0, 1), (1, 0), (1, 1)]
        assert sum(status == "completed" for _, status in events) == 4
        assert all(record["ended_at"] and record["duration_ms"] >= 0
                   for tile in data["tiles"] for record in tile["timings"])


@pytest.mark.parametrize("cpu_count,available_gib,expected", [
    (20, 16, (8, 2)),
    (8, 16, (4, 1)),
    (4, 16, (2, 1)),
    (1, 16, (1, 1)),
    (20, 4, (2, 2)),
    (20, None, (4, 2)),
])
def test_cab_auto_parallelism_scales_with_cpu_and_available_ram(monkeypatch, cpu_count, available_gib, expected):
    from count_and_design.application.ai_statistics.element_recognition import lynx_providers
    monkeypatch.delenv("AGENT3_CAB_WORKERS", raising=False)
    monkeypatch.delenv("AGENT3_CAB_THREADS", raising=False)
    monkeypatch.setattr(lynx_providers.os, "cpu_count", lambda: cpu_count)
    available = available_gib * 1024**3 if available_gib is not None else None
    monkeypatch.setattr(lynx_providers.memory_probe, "available_ram", lambda: available)
    backend = Mock()
    cab = TiledCabDetector("unused.onnx", detector=backend)
    try:
        assert (cab.workers, cab.intra_op_threads) == expected
        backend.configure_parallelism.assert_called_once_with(*expected)
    finally:
        cab.close()


@pytest.mark.parametrize("requested,expected", [(12, 12), (32, 16)])
def test_cab_explicit_workers_override_memory_estimate_but_obey_cpu_budget(monkeypatch, requested, expected):
    from count_and_design.application.ai_statistics.element_recognition import lynx_providers
    monkeypatch.setenv("AGENT3_CAB_THREADS", "16")
    monkeypatch.setenv("AGENT3_CAB_WORKERS", str(requested))
    monkeypatch.setattr(lynx_providers.memory_probe, "available_ram", lambda: 4 * 1024**3)
    backend = Mock()
    cab = TiledCabDetector("unused.onnx", detector=backend)
    try:
        assert (cab.workers, cab.intra_op_threads) == (expected, 1)
        backend.configure_parallelism.assert_called_once_with(expected, 1)
    finally:
        cab.close()


def test_roboflow_denial_stops_remaining_requests_and_redacts_key(journal):
    client = RoboflowClient(config_fixture(RoboflowConfig, api_key="private-key"))
    response = Mock(status_code=403, text="private-key Unauthorized access")
    with patch("count_and_design.application.ai.roboflow.client.httpx.AsyncClient.post", return_value=response) as post:
        errors = []
        for _ in range(3):
            with pytest.raises(RoboflowServiceError) as caught:
                client.run_workflow(specification={"version": "1"})
            errors.append(caught.value)
    assert post.call_count == 1
    assert [error.error_type for error in errors] == ["access_rejected", "access_rejected_cached", "access_rejected_cached"]
    assert all(error.status_code == 403 for error in errors)
    assert "private-key" not in str(errors) + repr(errors[0].diagnostics)
    assert len(errors[0].diagnostics["api_key_fingerprint"]) == 12
    # A new run gets a fresh client and may recover after credentials/scopes change.
    recovered = Mock(status_code=200)
    recovered.json.return_value = {"outputs": [{}]}
    with patch("count_and_design.application.ai.roboflow.client.httpx.AsyncClient.post", return_value=recovered):
        assert RoboflowClient(client.config).run_workflow(specification={"version": "1"}) == [{}]


def test_workflow_timings_cover_retry_and_cancellation(journal):
    from count_and_design.application.ai_statistics.models import AIStatisticsSnapshot, AIStatisticsStageStatus as Status
    from count_and_design.application.ai_statistics.workflow import _replace_snapshot
    snapshot = AIStatisticsSnapshot()
    for terminal in (Status.FAILED, Status.WAITING, Status.RESULT_READY):
        snapshot = _replace_snapshot(snapshot, stage_statuses=(Status.RUNNING, *snapshot.stage_statuses[1:]))
        snapshot = _replace_snapshot(snapshot, stage_statuses=(terminal, *snapshot.stage_statuses[1:]))
    assert [row["status"] for row in snapshot.execution_timeline] == ["failed", "cancelled", "completed"]
    assert all(row["ended_at"] and row["duration_ms"] >= 0 for row in snapshot.execution_timeline)


def test_roboflow_queued_requests_recheck_denial_after_admission(monkeypatch, journal):
    from count_and_design.application.ai.llm.providers.openrouter_runtime import OpenRouterRuntime
    runtime = OpenRouterRuntime(1, name="roboflow")
    monkeypatch.setattr("count_and_design.application.ai.roboflow.client._transport", lambda _jobs: runtime)
    started, release = Event(), Event()
    calls = []
    async def post(_client, _url, **_options):
        calls.append(1)
        started.set()
        while not release.is_set():
            await asyncio.sleep(.01)
        return httpx.Response(403, text="Unauthorized access")
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    client = RoboflowClient(config_fixture(RoboflowConfig, api_key="private-key", jobs=1))
    try:
        with ThreadPoolExecutor(6) as pool:
            futures = [pool.submit(client.run_workflow, specification={"version": "1"}) for _ in range(6)]
            try:
                assert started.wait(5)
            finally:
                release.set()
            for future in futures:
                with pytest.raises(RoboflowServiceError):
                    future.result(5)
        assert len(calls) == 1
    finally:
        runtime.close()


def test_roboflow_transport_timeout_does_not_latch_access_failure():
    client = RoboflowClient(config_fixture(RoboflowConfig, api_key="private-key"))
    recovered = Mock(status_code=200)
    recovered.json.return_value = {"outputs": [{}]}
    with patch("count_and_design.application.ai.roboflow.client.httpx.AsyncClient.post",
               side_effect=[httpx.ReadTimeout("timed out"), recovered]) as post:
        with pytest.raises(RoboflowServiceError) as caught:
            client.run_workflow(specification={"version": "1"})
        assert caught.value.error_type == "timeout"
        assert client.run_workflow(specification={"version": "1"}) == [{}]
    assert post.call_count == 2


@pytest.mark.parametrize("fail", [False, True])
def test_composite_cab_reports_tiles_and_failure_status(monkeypatch, journal, fail):
    from count_and_design.application.ai_statistics.element_recognition.contracts import ArrayLayoutPageInput
    from count_and_design.application.ai_statistics.element_recognition.lynx_providers import CompositeLynxPageProvider
    monkeypatch.setenv("AGENT3_CAB_WORKERS", "4")
    class Detector:
        def detect(self, _image):
            if fail:
                raise ValueError("CAB inference failed")
            return []
    stream = BytesIO()
    Image.new("RGB", (100, 100), "white").save(stream, format="PNG")
    provider = CompositeLynxPageProvider(cab=TiledCabDetector("unused.onnx", columns=2, rows=2, detector=Detector()))
    updates = []
    provider.on_step = updates.append
    try:
        result = provider.recognize(ArrayLayoutPageInput(3, stream.getvalue()))
    finally:
        provider.close()
    terminal = [update for update in updates if update.step == "cab_detection" and update.status in {"failed", "completed"}]
    assert [update.status for update in terminal] == ["failed" if fail else "completed"]
    tiles = [update for update in updates if update.step == "cab_tile"]
    assert len(tiles) == 8
    assert all(update.page_number == 3 and update.task_id and update.timestamp for update in tiles)
    if not fail:
        assert any(update.detail.startswith("4/4 tiles; 4 workers") for update in updates)
        assert len(result.debug["cab_detection"]["tiles"]) == 4


def test_ocr_submission_does_not_wait_for_later_page_decode():
    from concurrent.futures import Future
    from count_and_design.application.ai_statistics.element_recognition.pipeline import submit_page

    table = Future()
    submitted, busy, release = Event(), Event(), Event()

    def stages():
        yield (table,)
        submitted.set()
        yield ()

    def later_page():
        busy.set()
        release.wait(5)

    with ThreadPoolExecutor(1) as pages, ThreadPoolExecutor(1) as ocr:
        result = submit_page(pages, stages, first_resume_pool=ocr)
        pages.submit(later_page)
        try:
            assert busy.wait(5)
            table.set_result(None)
            assert submitted.wait(5)
        finally:
            release.set()
        result.result(timeout=5)


def test_cluster_preview_reuses_recognition_pixels_and_actual_bounds(monkeypatch):
    from types import SimpleNamespace
    from count_and_design.application.ai.types import BoundingBox
    from count_and_design.application.ai_statistics.element_recognition import lynx_cluster_adapter
    from count_and_design.application.ai_statistics.element_recognition.contracts import ArrayLayoutPageInput
    from count_and_design.application.ai_statistics.element_recognition.lynx_providers import CompositeLynxPageProvider

    bounds = BoundingBox(4, 6, 70, 90)
    stream = BytesIO()
    Image.new("RGB", (100, 100), "white").save(stream, format="PNG")
    provider = CompositeLynxPageProvider(
        regions=SimpleNamespace(recognize=lambda _: (bounds,)),
        cluster_boxes=lynx_cluster_adapter.RecognizedClusterBoxProvider(None, recognizer=object(), dpi=1200),
        region_dpi=600,
    )
    crop = SimpleNamespace(bounds=bounds, image=Image.new("RGB", (80, 40), "blue"))
    monkeypatch.setattr(lynx_cluster_adapter, "render_page_crop", lambda *args, **kwargs: crop)
    try:
        # Even a provider failure after crop encoding must leave a valid preview.
        result = provider.recognize(ArrayLayoutPageInput(1, stream.getvalue(), "unused.pdf"))
    finally:
        provider.close()
    assert result.debug["reused_preview_count"] == 1
    preview, = result.region_images
    assert preview.bounds == bounds
    with Image.open(BytesIO(preview.png_bytes)) as image:
        assert image.size == (40, 20)
        assert image.getpixel((0, 0)) == (0, 0, 255)


def test_cab_can_render_a_second_page_during_the_first_forward_pass():
    running, rendered = Event(), Event()
    inference = Lock()

    class Detector:
        device = "webgpu"
        supports_batching = True

        def detect_batch(self, images):
            assert inference.acquire(blocking=False)
            try:
                running.set()
                assert rendered.wait(5)
                return [[] for _ in images]
            finally:
                inference.release()

    def tiles(number):
        if number == 2:
            assert running.wait(5)
            rendered.set()
        yield (0, 0, (0, 0, 10, 10)), Image.new("RGB", (10, 10))

    cab = TiledCabDetector("unused.onnx", detector=Detector(), max_batch=2)
    try:
        with ThreadPoolExecutor(2) as pages:
            results = list(pages.map(lambda n: list(cab._detect_tiles(tiles(n))), (1, 2)))
        assert all(len(page) == 1 for page in results)
    finally:
        cab.close()
