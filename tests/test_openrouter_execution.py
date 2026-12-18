"""Offline checks for shared admission, total deadlines and socket cancellation."""

from config_fixtures import config_fixture

import asyncio
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Barrier, Event, Lock, Thread
from time import monotonic, sleep
from types import SimpleNamespace

import httpx
import pytest

from conftest import png_bytes
from count_and_design.application.ai import BoundingBox, DetectionResult
from count_and_design.application.ai.llm.providers import openrouter
from count_and_design.application.ai.llm.providers.openrouter_runtime import (
    OpenRouterRuntime,
    openrouter_concurrency,
)
from count_and_design.application.ai.llm.types import LlmCompletionResult, LlmServiceError
from count_and_design.application.ai_statistics.element_recognition.service import Agent3ElementRecognizer
from count_and_design.application.ai_statistics.element_recognition.contracts import (
    ArrayLayoutPageInput,
    ElementRecognitionRequest,
    TrackerDefinition,
)
from count_and_design.application.config import OpenRouterLlmConfig
from count_and_design.application.env import ConfigError

# Real sockets, deadlines and hundreds of worker threads need the heavy tier.
pytestmark = [pytest.mark.integration, pytest.mark.slow]


@pytest.fixture
def runtime(monkeypatch, tmp_path, request):
    monkeypatch.setenv("ENV_FILE", str(tmp_path / "missing.env"))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    transport = OpenRouterRuntime(getattr(request, "param", 2))
    monkeypatch.setattr(openrouter, "get_openrouter_runtime", lambda: transport)
    yield transport
    transport.close()
    assert not transport._thread.is_alive()


def provider(**kwargs):
    return openrouter.OpenRouterLlmProvider(
        config_fixture(OpenRouterLlmConfig, api_key="offline", model="primary", **kwargs)
    )


def response(content="INV1-CBX01"):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def test_default_budget_and_deadline_and_budget_validation(monkeypatch, tmp_path):
    monkeypatch.setenv("ENV_FILE", str(tmp_path / "missing.env"))
    monkeypatch.delenv("OPENROUTER_MAX_CONCURRENCY", raising=False)
    assert openrouter_concurrency() == 300
    assert config_fixture(OpenRouterLlmConfig, api_key="offline").timeout == 60
    monkeypatch.setenv("OPENROUTER_MAX_CONCURRENCY", "7")
    assert openrouter_concurrency() == 7
    monkeypatch.setenv("OPENROUTER_MAX_CONCURRENCY", "0")
    with pytest.raises(ConfigError, match="greater than zero"):
        openrouter_concurrency()


@pytest.mark.parametrize("runtime", [2, 300], indirect=True)
def test_separate_table_and_node_providers_share_admission(runtime, monkeypatch):
    started = Event()
    release = asyncio.Event()
    active = 0
    peak = 0
    calls = []

    async def post(_client, _url, *, json, **kwargs):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        calls.append(json["messages"][-1]["content"][-1]["text"])
        if active >= runtime.concurrency:
            started.set()
        try:
            await release.wait()
            # Keep the first exchanges active while already queued calls run.
            await asyncio.sleep(0)
            return response()
        finally:
            active -= 1

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    table, node = provider(), provider()
    request_count = runtime.concurrency + 4
    with ThreadPoolExecutor(request_count) as pool:
        futures = [
            pool.submit(reader.complete_with_image, label, b"image")
            for reader, label in [(table, "table"), (node, "node")] * (request_count // 2)
        ]
        try:
            assert started.wait(5), "Both kinds of request must overlap"
        finally:
            runtime._loop.call_soon_threadsafe(release.set)
        assert all(job.result(timeout=5).content for job in futures)
    assert peak == runtime.concurrency, "Another provider must not multiply the budget"
    assert calls.count("table") == calls.count("node") == request_count // 2
    assert active == 0


def test_fallback_uses_remaining_deadline_and_is_cancelled(runtime, monkeypatch):
    calls = []
    cancelled = Event()

    async def post(_client, _url, *, json, **kwargs):
        model = json["model"]
        calls.append(model)
        if model == "primary":
            await asyncio.sleep(0.2)
            return response("")
        try:
            # Fits a fresh 0.3-second allowance, but not the remaining 0.1s.
            await asyncio.sleep(0.2)
            return response()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    with pytest.raises(LlmServiceError, match="0.3s total time limit"):
        provider(timeout=0.3, fallback_model="backup").complete_with_image("table", b"image")
    assert calls == ["primary", "backup"]
    assert cancelled.is_set()


def test_deadline_closes_a_socket_despite_continuous_response_bytes(runtime):
    disconnected = Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Connection", "close")
            self.end_headers()
            if self.path == "/slow":
                try:
                    for _ in range(200):
                        self.wfile.write(b" ")
                        self.wfile.flush()
                        sleep(0.01)
                except ConnectionError:
                    disconnected.set()
            else:
                self.wfile.write(response().content)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        started = monotonic()
        with pytest.raises(LlmServiceError, match="total time limit"):
            provider(
                base_url=base_url, chat_completions_path="/slow",
                timeout=0.15, fallback_model="",
            ).complete_with_image("table", b"image")
        # The deadline is 1 s; the bound only has to catch a socket that is never
        # closed, so it stays far below the request timeout.
        assert monotonic() - started < 5
        assert disconnected.wait(2), "Timeout must close the underlying HTTP connection"
        assert provider(
            base_url=base_url, chat_completions_path="/fast", timeout=2,
        ).complete_with_image("node", b"image").content == "INV1-CBX01"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_agent3_openrouter_lanes_exceed_old_table_and_node_worker_limits(monkeypatch, tmp_path):
    monkeypatch.setenv("ENV_FILE", str(tmp_path / "missing.env"))
    monkeypatch.setenv("OPENROUTER_MAX_CONCURRENCY", "300")
    table_gate = Barrier(17, timeout=5)
    node_gate = Barrier(33, timeout=5)
    lock = Lock()
    node_calls = 0

    class Recognizer(Agent3ElementRecognizer):
        def _recognize_table(self, _page, _on_step):
            table_gate.wait()
            return None

    class Yolo:
        def detect(self, _image, *, model_type):
            return SimpleNamespace(detections=[
                DetectionResult("Node", 0.95, BoundingBox(x, 0, x + 100, 200))
                for x in (0, 120, 240)
            ] if model_type == "tracker" else [])

    def read_name(*args, **kwargs):
        nonlocal node_calls
        with lock:
            node_calls += 1
            index = node_calls
        if index <= 33:
            node_gate.wait()
        return LlmCompletionResult(content=f"INV1-CBX{index:02d}")

    reader = provider()
    monkeypatch.setattr(reader, "complete_with_image", read_name)
    recognizer = Recognizer(
        yolo=Yolo(),
        table_recognizer=SimpleNamespace(config=SimpleNamespace(strategy="yolo_glm")),
        node_qwen=reader,
        io_workers=32, page_workers=1,
    )
    image = png_bytes(480, 320)
    result = recognizer.recognize(ElementRecognitionRequest(
        pages=tuple(ArrayLayoutPageInput(n, image) for n in range(1, 18)),
        tracker_definitions=(TrackerDefinition("2-string", 2),),
    ))
    assert len(result.pages) == 17
    assert node_calls == 51
    assert not any(issue.code.endswith("_failed") for issue in result.all_issues)
