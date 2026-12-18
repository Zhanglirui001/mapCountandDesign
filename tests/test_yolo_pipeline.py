"""Bounded YOLO session ownership excludes CPU preparation and postprocessing."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from queue import LifoQueue
from threading import Barrier, Event, Lock
from types import SimpleNamespace

import pytest

from count_and_design.application.ai.yolo import runtime
from count_and_design.application.ai.yolo.runtime import (
    OnnxRuntimeYoloDetector,
    YoloDetectorError,
)

pytestmark = pytest.mark.unit


class CountingQueue(LifoQueue):
    def __init__(self, sessions):
        super().__init__(maxsize=len(sessions))
        self.calls_lock = Lock()
        self.get_calls = 0
        self.put_calls = 0
        for session in sessions:
            super().put(session)

    def get(self, *args, **kwargs):
        with self.calls_lock:
            self.get_calls += 1
        return super().get(*args, **kwargs)

    def put(self, *args, **kwargs):
        with self.calls_lock:
            self.put_calls += 1
        return super().put(*args, **kwargs)


class FakeSession:
    def __init__(self, backend="webgpu"):
        self.backend = backend

    def get_inputs(self):
        return [SimpleNamespace(name="images")]

    def run(self, output_names, feed):
        assert output_names is None
        return [feed["images"]]


def make_detector(monkeypatch, tmp_path, sessions=None):
    sessions = sessions or [FakeSession()]
    queue = CountingQueue(sessions)
    detector = OnnxRuntimeYoloDetector(
        tmp_path / "unused.onnx", device="cpu", max_det=2, confidence=0.3
    )

    def initialize():
        detector._input_size = (64, 32)
        detector._model_labels = {0: "CAB"}
        return queue

    def preprocess(image):
        assert detector._input_size == (64, 32)
        assert detector._model_labels == {0: "CAB"}
        return image, (64, 32), 1.0, (0, 0)

    def postprocess(raw, **kwargs):
        assert kwargs["source_size"] == (64, 32)
        assert kwargs["scale"] == 1.0
        assert kwargs["padding"] == (0, 0)
        return [raw]

    monkeypatch.setattr(detector, "_ensure_sessions", initialize)
    monkeypatch.setattr(detector, "_preprocess", preprocess)
    monkeypatch.setattr(detector, "_postprocess", postprocess)
    return detector, queue, sessions


def test_preprocess_failure_never_acquires_a_session(monkeypatch, tmp_path):
    detector, queue, _ = make_detector(monkeypatch, tmp_path)
    failure = ValueError("invalid pixels")

    def fail(_image):
        raise failure

    monkeypatch.setattr(detector, "_preprocess", fail)
    with pytest.raises(YoloDetectorError, match="YOLO inference failed: invalid pixels") as caught:
        detector.detect("broken")
    assert caught.value.__cause__ is failure
    assert queue.get_calls == queue.put_calls == 0
    assert queue.qsize() == 1


@pytest.mark.parametrize("phase", ["get_inputs", "run"])
def test_native_failure_immediately_returns_session(monkeypatch, tmp_path, phase):
    detector, queue, sessions = make_detector(monkeypatch, tmp_path)
    session = sessions[0]
    original = getattr(session, phase)
    failure = RuntimeError(f"failed {phase}")

    def fail(*_args, **_kwargs):
        raise failure

    monkeypatch.setattr(session, phase, fail)
    with pytest.raises(YoloDetectorError, match=f"YOLO inference failed: failed {phase}") as caught:
        detector.detect("broken")
    assert caught.value.__cause__ is failure
    assert queue.get_calls == queue.put_calls == 1
    assert queue.qsize() == 1
    monkeypatch.setattr(session, phase, original)
    assert detector.detect("next") == ["next"]
    assert queue.get_calls == queue.put_calls == 2


def test_postprocess_failure_happens_after_session_is_returned(monkeypatch, tmp_path):
    detector, queue, _ = make_detector(monkeypatch, tmp_path)
    original = detector._postprocess
    failure = ValueError("invalid output")

    def fail(_raw, **_kwargs):
        assert queue.qsize() == 1
        assert queue.get_calls == queue.put_calls == 1
        raise failure

    monkeypatch.setattr(detector, "_postprocess", fail)
    with pytest.raises(YoloDetectorError, match="YOLO inference failed: invalid output") as caught:
        detector.detect("broken")
    assert caught.value.__cause__ is failure
    assert queue.qsize() == 1
    monkeypatch.setattr(detector, "_postprocess", original)
    assert detector.detect("next") == ["next"]


@pytest.mark.parametrize("phase", ["_preprocess", "_postprocess"])
def test_existing_yolo_errors_are_not_rewrapped(monkeypatch, tmp_path, phase):
    detector, queue, _ = make_detector(monkeypatch, tmp_path)
    failure = YoloDetectorError("existing detail")

    def fail(*_args, **_kwargs):
        raise failure

    monkeypatch.setattr(detector, phase, fail)
    with pytest.raises(YoloDetectorError) as caught:
        detector.detect("broken")
    assert caught.value is failure
    assert queue.qsize() == 1
    assert queue.get_calls == queue.put_calls == (0 if phase == "_preprocess" else 1)


def test_next_preprocess_overlaps_current_single_session_run(monkeypatch, tmp_path):
    detector, queue, sessions = make_detector(monkeypatch, tmp_path)
    original_run, original_preprocess = sessions[0].run, detector._preprocess
    running, release_run, next_prepared = Event(), Event(), Event()

    def blocked_run(outputs, feed):
        if feed["images"] == "first":
            running.set()
            assert release_run.wait(timeout=5)
        return original_run(outputs, feed)

    def tracked_preprocess(image):
        prepared = original_preprocess(image)
        if image == "second":
            next_prepared.set()
        return prepared

    monkeypatch.setattr(sessions[0], "run", blocked_run)
    monkeypatch.setattr(detector, "_preprocess", tracked_preprocess)
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(detector.detect, "first")
        assert running.wait(timeout=2)
        second = executor.submit(detector.detect, "second")
        try:
            assert next_prepared.wait(timeout=2), "Preparation was blocked by the GPU session token"
            assert not first.done()
            assert queue.qsize() == 0
        finally:
            release_run.set()
        assert first.result(timeout=5) == ["first"]
        assert second.result(timeout=5) == ["second"]
    assert queue.qsize() == 1


def test_next_run_overlaps_previous_postprocess(monkeypatch, tmp_path):
    detector, queue, sessions = make_detector(monkeypatch, tmp_path)
    original_run, original_postprocess = sessions[0].run, detector._postprocess
    postprocessing, release_postprocess, next_ran = Event(), Event(), Event()

    def tracked_run(outputs, feed):
        if feed["images"] == "second":
            next_ran.set()
        return original_run(outputs, feed)

    def blocked_postprocess(raw, **kwargs):
        if raw == "first":
            postprocessing.set()
            assert release_postprocess.wait(timeout=5)
        return original_postprocess(raw, **kwargs)

    monkeypatch.setattr(sessions[0], "run", tracked_run)
    monkeypatch.setattr(detector, "_postprocess", blocked_postprocess)
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(detector.detect, "first")
        assert postprocessing.wait(timeout=2)
        assert queue.qsize() == 1
        second = executor.submit(detector.detect, "second")
        try:
            assert next_ran.wait(timeout=2), "Postprocessing retained the GPU session token"
            assert second.result(timeout=2) == ["second"]
            assert not first.done()
        finally:
            release_postprocess.set()
        assert first.result(timeout=5) == ["first"]
    assert queue.qsize() == 1


def test_cpu_pool_native_concurrency_remains_bounded(monkeypatch, tmp_path):
    detector, queue, sessions = make_detector(
        monkeypatch, tmp_path, [FakeSession("cpu"), FakeSession("cpu")]
    )
    prepared = Barrier(7)  # Six existing bounded callers plus the test thread.
    two_running, release_runs, state_lock = Event(), Event(), Lock()
    original_preprocess = detector._preprocess
    active = peak = 0

    def preprocess(image):
        value = original_preprocess(image)
        prepared.wait(timeout=5)
        return value

    def run(_outputs, feed):
        nonlocal active, peak
        with state_lock:
            active += 1
            peak = max(peak, active)
            if active == 2:
                two_running.set()
        try:
            assert release_runs.wait(timeout=5)
            return [feed["images"]]
        finally:
            with state_lock:
                active -= 1

    monkeypatch.setattr(detector, "_preprocess", preprocess)
    for session in sessions:
        monkeypatch.setattr(session, "run", run)
    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = [executor.submit(detector.detect, index) for index in range(6)]
        try:
            prepared.wait(timeout=5)
            assert two_running.wait(timeout=2)
            assert queue.qsize() == 0
        finally:
            release_runs.set()
        assert [future.result(timeout=5) for future in futures] == [[index] for index in range(6)]
    assert peak == 2
    assert queue.get_calls == queue.put_calls == 6
    assert queue.qsize() == queue.maxsize == 2


def test_pipeline_still_uses_the_cross_model_gpu_context_lock(monkeypatch, tmp_path):
    from count_and_design.application.ai.yolo import onnx_backend

    original_gate = onnx_backend._webgpu_context_lock
    running, release_run, other_attempted, other_native_ran = Event(), Event(), Event(), Event()
    attempts_lock = Lock()
    attempts = 0

    class ObservedGate:
        def __enter__(self):
            nonlocal attempts
            with attempts_lock:
                attempts += 1
                if attempts == 2:
                    other_attempted.set()
            original_gate.acquire()

        def __exit__(self, *_args):
            original_gate.release()

    class NativeSession(FakeSession):
        def run(self, outputs, feed):
            if feed["images"] == "first":
                running.set()
                assert release_run.wait(timeout=5)
            else:
                other_native_ran.set()
            return super().run(outputs, feed)

    monkeypatch.setattr(onnx_backend, "_webgpu_context_lock", ObservedGate())
    factory = SimpleNamespace(allow_cpu_fallback=False)
    first_session = onnx_backend.OnnxSession(NativeSession(), "webgpu", factory, "first.onnx")
    second_session = onnx_backend.OnnxSession(NativeSession(), "webgpu", factory, "second.onnx")
    first_detector, first_queue, _ = make_detector(monkeypatch, tmp_path, [first_session])
    second_detector, second_queue, _ = make_detector(monkeypatch, tmp_path, [second_session])
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(first_detector.detect, "first")
        assert running.wait(timeout=2)
        second = executor.submit(second_detector.detect, "second")
        try:
            assert other_attempted.wait(timeout=2)
            assert not other_native_ran.is_set(), "Pipeline bypassed the global GPU context gate"
        finally:
            release_run.set()
        assert first.result(timeout=5) == ["first"]
        assert second.result(timeout=5) == ["second"]
    assert other_native_ran.is_set()
    assert first_queue.qsize() == second_queue.qsize() == 1


def test_stage_metrics_separate_initialization_preprocess_pool_infer_and_postprocess(
    monkeypatch, tmp_path, caplog
):
    detector, _, _ = make_detector(monkeypatch, tmp_path)
    ticks = iter([0.0, 1.0, 3.0, 7.0, 12.0, 13.0, 17.0])
    monkeypatch.setattr(runtime, "perf_counter", lambda: next(ticks))
    with caplog.at_level(logging.INFO, logger=runtime.__name__):
        assert detector.detect("input") == ["input"]
    message = next(record.getMessage() for record in caplog.records if "yolo.detect" in record.getMessage())
    assert "session=1.000 preprocess=2.000 pool_wait=4.000 infer=5.000 postprocess=4.000" in message
    assert "backend=webgpu" in message


def test_threshold_and_postprocess_contract_are_preserved(monkeypatch, tmp_path):
    detector, _, _ = make_detector(monkeypatch, tmp_path)
    calls = []

    def postprocess(raw, **kwargs):
        calls.append((raw, kwargs, detector._labels.copy(), detector._max_det))
        return [raw]

    detector._labels = {0: "CUSTOM"}
    monkeypatch.setattr(detector, "_postprocess", postprocess)
    assert detector.detect("default") == ["default"]
    assert detector.detect("override", confidence=0.7) == ["override"]
    assert [call[1]["threshold"] for call in calls] == [0.3, 0.7]
    assert all(call[2] == {0: "CUSTOM"} and call[3] == 2 for call in calls)
    assert all(call[1]["source_size"] == (64, 32) for call in calls)
