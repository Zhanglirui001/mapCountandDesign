"""WebGPU backend contracts, without native ORT, a GPU, or real ONNX models.

The fake modules exercise the public factory/session API and the detector/router
integration. Each case loads an isolated backend module so process-wide plugin
registration in one case cannot conceal missing registration in another.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event, Lock
from types import ModuleType, SimpleNamespace

import pytest
from PIL import Image

pytestmark = pytest.mark.integration


_BACKEND_MODULE = "count_and_design.application.ai.yolo.onnx_backend"
_PLUGIN_MODULE = "onnxruntime_ep_webgpu"
_EP_NAME = "WebGpuExecutionProvider"
_CPU_NAME = "CPUExecutionProvider"


class _FakeOrt:
    """Record native API boundaries; fail only at explicitly selected stages."""

    def __init__(self) -> None:
        self.lock = Lock()
        self.registration_calls: list[tuple[str, str]] = []
        self.library_calls = 0
        self.device_calls = 0
        self.options: list[object] = []
        self.attempts: list[SimpleNamespace] = []
        self.sessions: list[object] = []
        self.registration_error: Exception | None = None
        self.gpu_creation_error: Exception | None = None
        self.cpu_creation_error: Exception | None = None
        self.gpu_run_error: Exception | None = None
        self.cpu_run_error: Exception | None = None
        self.gpu_providers = [_EP_NAME, _CPU_NAME]
        self.devices = [
            SimpleNamespace(ep_name="UnrelatedExecutionProvider"),
            SimpleNamespace(ep_name=_EP_NAME, device_id=1),
            SimpleNamespace(ep_name=_EP_NAME, device_id=2),
        ]
        state = self

        class Options:
            def __init__(self) -> None:
                self.intra_op_num_threads = 0
                self.inter_op_num_threads = 0
                self.execution_mode = None
                self.provider_calls: list[tuple[list, dict]] = []
                self.config_entries: dict[str, str] = {}
                state.options.append(self)

            def add_provider_for_devices(self, devices, provider_options) -> None:
                self.provider_calls.append((list(devices), dict(provider_options)))

            def add_session_config_entry(self, name, value) -> None:
                self.config_entries[name] = value

        class Session:
            def __init__(self, model_path, sess_options=None, providers=None, **kwargs):
                self.model_path = str(model_path)
                self.options = sess_options
                self.providers_arg = providers
                self.kwargs = kwargs
                self.backend = "webgpu" if sess_options.provider_calls else "cpu"
                self.disabled_fallback = False
                self.run_calls: list[tuple[tuple, dict]] = []
                self.inputs = [SimpleNamespace(name="images", shape=[1, 3, 32, 32])]
                self.metadata = SimpleNamespace(custom_metadata_map={"names": "{0: 'Box'}"})
                with state.lock:
                    state.attempts.append(
                        SimpleNamespace(backend=self.backend, model_path=self.model_path)
                    )
                error = (
                    state.gpu_creation_error
                    if self.backend == "webgpu"
                    else state.cpu_creation_error
                )
                if error is not None:
                    raise error
                with state.lock:
                    state.sessions.append(self)

            def get_inputs(self):
                return self.inputs

            def get_modelmeta(self):
                return self.metadata

            def get_providers(self):
                return list(state.gpu_providers) if self.backend == "webgpu" else [_CPU_NAME]

            def disable_fallback(self) -> None:
                self.disabled_fallback = True

            def run(self, *args, **kwargs):
                self.run_calls.append((args, kwargs))
                error = state.gpu_run_error if self.backend == "webgpu" else state.cpu_run_error
                if error is not None:
                    raise error
                import numpy as np

                return [np.array([[[8.0, 8.0, 24.0, 24.0, 0.9, 0.0]]], dtype=np.float32)]

        self.ort = ModuleType("onnxruntime")
        self.ort.SessionOptions = Options
        self.ort.InferenceSession = Session
        self.ort.ExecutionMode = SimpleNamespace(ORT_SEQUENTIAL="sequential")
        self.ort.register_execution_provider_library = self.register
        self.ort.get_ep_devices = self.get_devices
        self.plugin = ModuleType(_PLUGIN_MODULE)
        self.plugin.get_library_path = self.get_library_path
        self.plugin.get_ep_name = lambda: _EP_NAME

    def register(self, name: str, library_path: str) -> None:
        with self.lock:
            self.registration_calls.append((name, library_path))
        if self.registration_error is not None:
            raise self.registration_error

    def get_devices(self):
        self.device_calls += 1
        return list(self.devices)

    def get_library_path(self) -> str:
        self.library_calls += 1
        return "fake-webgpu-plugin.dll"

    def sessions_for(self, backend: str):
        return [session for session in self.sessions if session.backend == backend]


@pytest.fixture
def backend_case(monkeypatch, tmp_path):
    """Install fakes before loading the backend, including eager imports."""
    from count_and_design.application import env

    state = _FakeOrt()
    monkeypatch.setitem(sys.modules, "onnxruntime", state.ort)
    monkeypatch.setitem(sys.modules, _PLUGIN_MODULE, state.plugin)
    monkeypatch.delenv("YOLO_DEVICE", raising=False)
    monkeypatch.delenv("YOLO_GPU_FALLBACK", raising=False)
    monkeypatch.delenv("YOLO_WEBGPU_ADAPTER", raising=False)
    monkeypatch.setenv("ENV_FILE", str(tmp_path / "unused.env"))
    monkeypatch.setattr(env, "load_env_file", lambda: None)
    path = (
        Path(__file__).resolve().parents[1]
        / "src/count_and_design/application/ai/yolo/onnx_backend.py"
    )
    spec = importlib.util.spec_from_file_location(_BACKEND_MODULE, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, _BACKEND_MODULE, module)
    package = importlib.import_module("count_and_design.application.ai.yolo")
    monkeypatch.setattr(package, "onnx_backend", module, raising=False)
    spec.loader.exec_module(module)
    runtime = importlib.import_module("count_and_design.application.ai.yolo.runtime")
    return SimpleNamespace(module=module, state=state, runtime=runtime, env=env)


@pytest.fixture
def model_path(tmp_path: Path) -> Path:
    path = tmp_path / "model.onnx"
    path.write_bytes(b"fake-model")
    return path


def _factory(case, *, device="webgpu", allow_cpu_fallback=True, threads=2):
    return case.module.OnnxSessionFactory(
        intra_op_threads=threads,
        device=device,
        allow_cpu_fallback=allow_cpu_fallback,
    )


def _assert_cpu_fallback_warning(caplog) -> None:
    assert any(
        record.levelno >= logging.WARNING and "cpu" in record.getMessage().lower()
        for record in caplog.records
    ), "Fallback must emit a warning identifying the CPU backend"


@pytest.mark.parametrize("device", ["auto", "gpu", "webgpu"])
def test_resolve_device_gpu_aliases(backend_case, device) -> None:
    assert backend_case.module.resolve_device(device) == "webgpu"
    assert _factory(backend_case, device=device).device == "webgpu"


def test_resolve_device_cpu(backend_case) -> None:
    assert backend_case.module.resolve_device("cpu") == "cpu"
    assert _factory(backend_case, device="cpu").device == "cpu"


@pytest.mark.parametrize("device", ["cuda:0", ""])
def test_resolve_device_rejects_unsupported_values(backend_case, device) -> None:
    with pytest.raises(ValueError):
        backend_case.module.resolve_device(device)
    with pytest.raises(ValueError):
        _factory(backend_case, device=device)


def test_resolve_device_reads_snapshot_without_reloading(backend_case, monkeypatch) -> None:
    calls = []

    def load():
        calls.append("load")
        monkeypatch.setenv("YOLO_DEVICE", "cpu")

    monkeypatch.setenv("YOLO_DEVICE", "webgpu")
    monkeypatch.setattr(backend_case.env, "load_env_file", load)
    # Support both qualified access and ``from ...env import load_env_file``.
    if hasattr(backend_case.module, "load_env_file"):
        monkeypatch.setattr(backend_case.module, "load_env_file", load)
    assert backend_case.module.resolve_device(None) == "webgpu"
    assert not calls


def test_explicit_device_overrides_env(backend_case, monkeypatch) -> None:
    monkeypatch.setenv("YOLO_DEVICE", "cpu")
    assert backend_case.module.resolve_device("gpu") == "webgpu"
    monkeypatch.setenv("YOLO_DEVICE", "webgpu")
    assert backend_case.module.resolve_device("cpu") == "cpu"


@pytest.mark.parametrize("fallback", [True, False])
def test_explicit_fallback_overrides_env(backend_case, monkeypatch, model_path, fallback) -> None:
    monkeypatch.setenv("YOLO_GPU_FALLBACK", "false" if fallback else "true")
    backend_case.state.gpu_creation_error = RuntimeError("explicit-fallback-test")
    factory = _factory(backend_case, allow_cpu_fallback=fallback)
    if fallback:
        assert factory.create(model_path).backend == "cpu"
    else:
        with pytest.raises(Exception, match="explicit-fallback-test"):
            factory.create(model_path)
        assert not backend_case.state.sessions_for("cpu")


def test_cpu_session_never_loads_or_registers_plugin(backend_case, monkeypatch, model_path) -> None:
    monkeypatch.setitem(sys.modules, _PLUGIN_MODULE, None)
    session = _factory(backend_case, device="cpu", threads=3).create(model_path)
    state = backend_case.state
    assert session.backend == "cpu"
    assert session.get_providers() == [_CPU_NAME]
    assert state.registration_calls == []
    assert state.library_calls == state.device_calls == 0
    raw = state.sessions_for("cpu")[0]
    assert raw.providers_arg == [_CPU_NAME]
    assert raw.options.provider_calls == []
    assert raw.options.intra_op_num_threads == 3
    assert raw.options.inter_op_num_threads == 1
    assert raw.options.execution_mode == "sequential"


def test_gpu_uses_first_matching_device_and_disables_ort_fallback(backend_case, model_path) -> None:
    session = _factory(backend_case, threads=4).create(model_path)
    state = backend_case.state
    assert session.backend == "webgpu"
    assert state.registration_calls == [("count_and_design_webgpu", "fake-webgpu-plugin.dll")]
    raw = state.sessions_for("webgpu")[0]
    devices, options = raw.options.provider_calls[0]
    assert len(raw.options.provider_calls) == 1
    assert len(devices) == 1 and devices[0] is state.devices[1]
    assert options == {"preferredLayout": "NHWC", "powerPreference": "high-performance"}
    assert raw.options.intra_op_num_threads == 4
    assert raw.disabled_fallback is True
    # disable_fallback() runs too late to affect ORT's constructor retry path.
    assert raw.kwargs.get("enable_fallback") is False
    assert _EP_NAME in session.get_providers()
    assert not any("graph_capture" in key.lower() for key in options)
    assert not any("graph_capture" in key.lower() for key in raw.options.config_entries)


@pytest.mark.parametrize("failure", ["missing_plugin", "no_devices", "registration", "create", "missing_provider"])
@pytest.mark.parametrize("fallback", [True, False])
def test_gpu_initialization_failure_respects_fallback(
    backend_case, monkeypatch, model_path, caplog, failure, fallback
) -> None:
    state = backend_case.state
    if failure == "missing_plugin":
        monkeypatch.setitem(sys.modules, _PLUGIN_MODULE, None)
    elif failure == "no_devices":
        state.devices = [SimpleNamespace(ep_name="UnrelatedExecutionProvider")]
    elif failure == "registration":
        state.registration_error = RuntimeError("plugin-registration-failed")
    elif failure == "create":
        state.gpu_creation_error = RuntimeError("gpu-create-failed")
    else:
        # ORT can construct a session yet silently leave only CPU providers.
        state.gpu_providers = [_CPU_NAME]
    factory = _factory(backend_case, allow_cpu_fallback=fallback)
    if fallback:
        with caplog.at_level(logging.WARNING):
            session = factory.create(model_path)
        assert session.backend == "cpu"
        assert session.get_providers() == [_CPU_NAME]
        assert len(state.sessions_for("cpu")) == 1
        _assert_cpu_fallback_warning(caplog)
    else:
        with pytest.raises(Exception):
            factory.create(model_path)
        assert not state.sessions_for("cpu")


def test_gpu_run_failure_retries_same_call_once_and_stays_cpu(backend_case, model_path, caplog) -> None:
    session = _factory(backend_case).create(model_path)
    state = backend_case.state
    gpu = state.sessions_for("webgpu")[0]
    state.gpu_run_error = RuntimeError("gpu-run-failed")
    outputs, feed = ["output0"], {"images": object()}
    with caplog.at_level(logging.WARNING):
        result = session.run(outputs, feed)
    assert session.backend == "cpu"
    assert session.get_providers() == [_CPU_NAME]
    assert len(result) == 1
    cpu = state.sessions_for("cpu")[0]
    assert len(gpu.run_calls) == len(cpu.run_calls) == 1
    args, kwargs = cpu.run_calls[0]
    assert args == (outputs, feed)
    assert args[1] is feed and kwargs == {}
    assert cpu.model_path == str(model_path)
    assert session.get_inputs() is cpu.inputs
    assert session.get_modelmeta() is cpu.metadata
    session.run(outputs, feed)
    assert len(gpu.run_calls) == 1
    assert len(cpu.run_calls) == 2
    assert len(state.sessions_for("cpu")) == 1
    _assert_cpu_fallback_warning(caplog)


def test_strict_gpu_run_error_does_not_create_cpu(backend_case, model_path) -> None:
    session = _factory(backend_case, allow_cpu_fallback=False).create(model_path)
    state = backend_case.state
    state.gpu_run_error = RuntimeError("strict-gpu-run-failed")
    with pytest.raises(Exception, match="strict-gpu-run-failed"):
        session.run(None, {"images": object()})
    assert session.backend == "webgpu"
    assert len(state.sessions_for("webgpu")[0].run_calls) == 1
    assert not state.sessions_for("cpu")


def test_cpu_retry_error_is_propagated_without_another_retry(backend_case, model_path) -> None:
    session = _factory(backend_case).create(model_path)
    state = backend_case.state
    state.gpu_run_error = RuntimeError("gpu-run-failed")
    state.cpu_run_error = RuntimeError("cpu-retry-failed")
    with pytest.raises(Exception, match="cpu-retry-failed"):
        session.run(None, {"images": object()})
    assert session.backend == "cpu"
    assert len(state.sessions_for("webgpu")[0].run_calls) == 1
    assert len(state.sessions_for("cpu")[0].run_calls) == 1
    assert [attempt.backend for attempt in state.attempts] == ["webgpu", "cpu"]


def test_cpu_run_error_never_recreates_cpu_session(backend_case, model_path) -> None:
    session = _factory(backend_case, device="cpu").create(model_path)
    state = backend_case.state
    state.cpu_run_error = RuntimeError("cpu-run-failed")
    with pytest.raises(Exception, match="cpu-run-failed"):
        session.run(None, {})
    assert session.backend == "cpu"
    assert len(state.attempts) == len(state.sessions_for("cpu")[0].run_calls) == 1


def test_failed_cpu_creation_is_not_retried(backend_case, model_path) -> None:
    state = backend_case.state
    state.gpu_creation_error = RuntimeError("gpu-create-failed")
    state.cpu_creation_error = RuntimeError("cpu-create-failed")
    with pytest.raises(Exception, match="cpu-create-failed"):
        _factory(backend_case).create(model_path)
    assert [attempt.backend for attempt in state.attempts] == ["webgpu", "cpu"]


def test_concurrent_initialization_registers_plugin_only_once(backend_case, monkeypatch, model_path) -> None:
    barrier = Barrier(8)
    native_call = Event()
    register = backend_case.state.register

    def slow_registration(name, path):
        register(name, path)
        # Native ORT can release the GIL. Give competing creators that same
        # opportunity so an unguarded check-then-register cannot pass by luck.
        native_call.wait(timeout=0.03)

    monkeypatch.setattr(
        backend_case.state.ort, "register_execution_provider_library", slow_registration
    )

    def create(_index):
        factory = _factory(backend_case)
        barrier.wait(timeout=10)
        return factory.create(model_path)

    with ThreadPoolExecutor(max_workers=8) as executor:
        sessions = list(executor.map(create, range(8)))
    assert all(session.backend == "webgpu" for session in sessions)
    assert len(backend_case.state.registration_calls) == 1
    assert len(backend_case.state.sessions_for("webgpu")) == 8


@pytest.mark.parametrize("device, count", [("webgpu", 1), ("cpu", 4)])
def test_detector_backend_and_pool_follow_actual_device(backend_case, model_path, device, count) -> None:
    detector = backend_case.runtime.OnnxRuntimeYoloDetector(
        model_path, device=device, allow_cpu_fallback=False
    )
    assert detector.backend == "not_loaded"
    detector.configure_parallelism(4, 2)
    assert detector.backend == "not_loaded"
    detector.warmup()
    expected = "cpu" if device == "cpu" else "webgpu"
    assert detector.backend == expected
    assert len(backend_case.state.sessions) == count
    assert len(backend_case.state.sessions_for(expected)) == count
    assert all(session.options.intra_op_num_threads == 2 for session in backend_case.state.sessions)
    detector.warmup()
    assert len(backend_case.state.sessions) == count


def test_detector_backend_tracks_run_fallback(backend_case, model_path) -> None:
    detector = backend_case.runtime.OnnxRuntimeYoloDetector(
        model_path, device="webgpu", allow_cpu_fallback=True
    )
    detector.configure_parallelism(4, 2)
    detector.warmup()
    assert detector.backend == "webgpu"
    backend_case.state.gpu_run_error = RuntimeError("lost-gpu")
    with Image.new("RGB", (32, 32), "white") as image:
        detections = detector.detect(image)
        assert detector.backend == "cpu"
        assert len(detections) == 1 and detections[0].label == "Box"
        detector.detect(image)
    assert len(backend_case.state.sessions_for("webgpu")) == 1
    assert len(backend_case.state.sessions_for("webgpu")[0].run_calls) == 1
    assert len(backend_case.state.sessions_for("cpu")) == 1


def test_detector_initialization_fallback_reports_cpu_pool(backend_case, model_path) -> None:
    backend_case.state.devices = []
    detector = backend_case.runtime.OnnxRuntimeYoloDetector(
        model_path, device="webgpu", allow_cpu_fallback=True
    )
    detector.configure_parallelism(4, 2)
    detector.warmup()
    assert detector.backend == "cpu"
    assert len(backend_case.state.sessions_for("cpu")) == 4


@pytest.mark.parametrize("device", [None, "cpu", "webgpu"])
def test_direct_onnx_router_forwards_config_device(backend_case, monkeypatch, model_path, device) -> None:
    router_module = importlib.import_module("count_and_design.application.ai.yolo.router")
    calls = []

    class RecordingDetector:
        def __init__(self, path, **kwargs):
            calls.append((path, kwargs))

        def configure_parallelism(self, workers, threads):
            self.parallelism = (workers, threads)

        def detect(self, image, **kwargs):
            return []

    class ForbiddenUltralytics:
        def __init__(self, *_args, **_kwargs):
            pytest.fail("Direct ONNX routing must not use Ultralytics for WebGPU aliases")

    monkeypatch.setattr(router_module, "OnnxRuntimeYoloDetector", RecordingDetector)
    monkeypatch.setattr(router_module, "UltralyticsYoloDetector", ForbiddenUltralytics)
    config = backend_case.runtime.YoloModelConfig.from_env(
        model_path, device=device, use_onnxruntime=True, max_det=23
    )
    router = router_module.YoloDetectorRouter({"box": config})
    assert router.detect("box", object()) == []
    assert router.detect("box", object()) == []
    assert len(calls) == 1
    assert calls[0][0] == model_path
    assert "device" in calls[0][1] and calls[0][1]["device"] == device
    assert calls[0][1]["max_det"] == 23


@pytest.mark.parametrize("adapter", ["0", "9"])
def test_gpu_adapter_index_is_an_ep_option_not_a_device_index(
    backend_case, monkeypatch, model_path, adapter
) -> None:
    monkeypatch.setenv("YOLO_WEBGPU_ADAPTER", adapter)
    session = _factory(backend_case, allow_cpu_fallback=False).create(model_path)
    assert session.backend == "webgpu"
    raw = backend_case.state.sessions_for("webgpu")[0]
    devices, options = raw.options.provider_calls[0]
    # Dawn adapters and ORT EP devices are separate enumerations. Even an
    # adapter index larger than the fake EP device count belongs to the EP.
    assert len(devices) == 1 and devices[0] is backend_case.state.devices[1]
    assert options == {
        "preferredLayout": "NHWC",
        "powerPreference": "high-performance",
        "adapterIndex": adapter,
    }


@pytest.fixture
def route_spy(backend_case, monkeypatch):
    router = importlib.import_module("count_and_design.application.ai.yolo.router")
    created = []

    def detector_class(kind):
        class Detector:
            def __init__(self, path, **kwargs):
                self.kind = kind
                self.path = Path(path)
                self.kwargs = kwargs
                created.append(self)

            def configure_parallelism(self, workers, threads):
                self.parallelism = (workers, threads)

            def detect(self, _image, **_kwargs):
                return []

        return Detector

    monkeypatch.setattr(router, "OnnxRuntimeYoloDetector", detector_class("onnx"))
    monkeypatch.setattr(router, "UltralyticsYoloDetector", detector_class("ultralytics"))
    return SimpleNamespace(module=router, created=created)


def test_model_config_defaults_to_direct_onnx(backend_case, route_spy, model_path) -> None:
    config = backend_case.runtime.YoloModelConfig.from_env(model_path, device="webgpu")
    assert config.use_onnxruntime is True
    router = route_spy.module.YoloDetectorRouter({"box": config})
    assert router.detect("box", object()) == []
    assert len(route_spy.created) == 1
    assert route_spy.created[0].kind == "onnx"
    assert route_spy.created[0].kwargs["device"] == "webgpu"


@pytest.mark.parametrize("suffix, expected", [(".ONNX", "onnx"), (".pt", "ultralytics")])
def test_explicit_model_helper_selects_backend_by_suffix(route_spy, model_path, suffix, expected) -> None:
    path = model_path.with_suffix(suffix)
    assert route_spy.module.detect_with_yolo(path, object(), device="cpu") == []
    assert len(route_spy.created) == 1
    detector = route_spy.created[0]
    assert detector.kind == expected
    assert detector.path == path
    assert detector.kwargs["device"] == "cpu"


def test_detector_strict_run_failure_returns_gpu_session_to_pool(backend_case, model_path) -> None:
    detector = backend_case.runtime.OnnxRuntimeYoloDetector(
        model_path, device="webgpu", allow_cpu_fallback=False
    )
    detector.warmup()
    state = backend_case.state
    state.gpu_run_error = RuntimeError("strict-detector-run-failed")
    with Image.new("RGB", (32, 32), "white") as image:
        with pytest.raises(backend_case.runtime.YoloDetectorError, match="strict-detector-run-failed"):
            detector.detect(image)
        assert detector.backend == "webgpu"
        # Check before another detect(), so a missing finally cannot hang pytest.
        assert detector._sessions.qsize() == 1
        state.gpu_run_error = None
        assert len(detector.detect(image)) == 1
    assert len(state.sessions_for("webgpu")) == 1
    assert not state.sessions_for("cpu")


def test_detector_failed_cpu_retry_keeps_cpu_session_available(backend_case, model_path) -> None:
    detector = backend_case.runtime.OnnxRuntimeYoloDetector(
        model_path, device="webgpu", allow_cpu_fallback=True
    )
    detector.configure_parallelism(4, 2)
    detector.warmup()
    state = backend_case.state
    state.gpu_run_error = RuntimeError("lost-gpu")
    state.cpu_run_error = RuntimeError("cpu-retry-failed")
    with Image.new("RGB", (32, 32), "white") as image:
        with pytest.raises(backend_case.runtime.YoloDetectorError, match="cpu-retry-failed"):
            detector.detect(image)
        assert detector.backend == "cpu"
        assert detector._sessions.qsize() == 1
        state.cpu_run_error = None
        assert len(detector.detect(image)) == 1
    assert len(state.sessions_for("webgpu")[0].run_calls) == 1
    assert len(state.sessions_for("cpu")) == 1
    assert len(state.sessions_for("cpu")[0].run_calls) == 2


def test_concurrent_detector_initialization_and_gpu_runs_are_serialized(
    backend_case, monkeypatch, model_path
) -> None:
    detector = backend_case.runtime.OnnxRuntimeYoloDetector(
        model_path, device="webgpu", allow_cpu_fallback=False
    )
    detector.configure_parallelism(4, 2)
    state = backend_case.state
    session_class = state.ort.InferenceSession
    original_run = session_class.run
    barrier, native_call, lock = Barrier(8), Event(), Lock()
    active = peak = 0

    def slow_run(session, *args, **kwargs):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            native_call.wait(timeout=0.01)
            return original_run(session, *args, **kwargs)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(session_class, "run", slow_run)

    def detect(_index):
        with Image.new("RGB", (32, 32), "white") as image:
            barrier.wait(timeout=10)
            return detector.detect(image)

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(detect, range(8)))
    assert all(len(result) == 1 for result in results)
    assert peak == 1
    assert detector.backend == "webgpu"
    assert len(state.registration_calls) == 1
    assert len(state.sessions_for("webgpu")) == 1
    assert len(state.sessions_for("webgpu")[0].run_calls) == 8
    assert detector._sessions.qsize() == 1


@pytest.mark.parametrize("device, initial, replacement", [("webgpu", 1, 1), ("cpu", 2, 3)])
def test_detector_reconfiguration_invalidates_backend_and_rebuilds_pool(
    backend_case, model_path, device, initial, replacement
) -> None:
    detector = backend_case.runtime.OnnxRuntimeYoloDetector(
        model_path, device=device, allow_cpu_fallback=False
    )
    detector.configure_parallelism(2, 2)
    detector.warmup()
    assert detector.backend == device
    assert len(backend_case.state.sessions) == initial
    detector.configure_parallelism(3, 1)
    assert detector.backend == "not_loaded"
    detector.warmup()
    assert detector.backend == device
    assert len(backend_case.state.sessions) == initial + replacement
    assert detector._sessions.qsize() == replacement
    assert all(
        session.options.intra_op_num_threads == 1
        for session in backend_case.state.sessions[-replacement:]
    )


def test_different_models_and_factories_share_one_gpu_run_gate(
    backend_case, monkeypatch, model_path
) -> None:
    """ORT 1.29's contract serializes the context, not just each detector."""
    state = backend_case.state
    original_run = state.ort.InferenceSession.run
    lock, dispatch_window, start = Lock(), Event(), Barrier(6)
    active = peak = 0

    def tracked_run(native, *args, **kwargs):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            # Native ORT releases the GIL; expose the equivalent overlap window.
            dispatch_window.wait(timeout=0.02)
            return original_run(native, *args, **kwargs)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(state.ort.InferenceSession, "run", tracked_run)
    sessions = [
        _factory(backend_case, allow_cpu_fallback=False).create(
            model_path.with_name(f"different-model-{index}.onnx")
        )
        for index in range(6)
    ]

    def run(session):
        start.wait(timeout=5)
        return session.run(None, {"images": object()})

    with ThreadPoolExecutor(max_workers=6) as executor:
        results = list(executor.map(run, sessions))
    assert all(len(result) == 1 for result in results)
    assert peak == 1
    assert len(state.sessions_for("webgpu")) == 6


def test_gpu_creation_cannot_overlap_another_models_run(
    backend_case, monkeypatch, model_path
) -> None:
    state = backend_case.state
    session_class = state.ort.InferenceSession
    original_init, original_run = session_class.__init__, session_class.run
    running, release, attempted, created = Event(), Event(), Event(), Event()
    next_path = model_path.with_name("created-during-run.onnx")
    session = _factory(backend_case, allow_cpu_fallback=False).create(model_path)

    def tracked_init(native, path, *args, **kwargs):
        if str(path) == str(next_path):
            created.set()
        original_init(native, path, *args, **kwargs)

    def blocked_run(native, *args, **kwargs):
        running.set()
        assert release.wait(timeout=5), "Test must release the blocked native run"
        return original_run(native, *args, **kwargs)

    def create_other():
        attempted.set()
        return _factory(backend_case, allow_cpu_fallback=False).create(next_path)

    monkeypatch.setattr(session_class, "__init__", tracked_init)
    monkeypatch.setattr(session_class, "run", blocked_run)
    with ThreadPoolExecutor(max_workers=2) as executor:
        run = executor.submit(session.run, None, {"images": object()})
        assert running.wait(timeout=2)
        creation = executor.submit(create_other)
        try:
            assert attempted.wait(timeout=2)
            assert not created.wait(timeout=0.05), "GPU construction overlapped another Session's Run"
        finally:
            release.set()
        assert len(run.result(timeout=5)) == 1
        assert creation.result(timeout=5).backend == "webgpu"
    assert created.is_set()


def test_gpu_destruction_cannot_overlap_another_models_run(
    backend_case, monkeypatch, model_path
) -> None:
    state = backend_case.state
    base_session = state.ort.InferenceSession
    running, release, attempted, destroyed = Event(), Event(), Event(), Event()
    closing_path = model_path.with_name("closing-model.onnx")

    class UntrackedSession(base_session):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # The ordinary fake intentionally tracks sessions strongly. Native
            # teardown needs the wrapper to own the last reference in this case.
            with state.lock:
                state.sessions.remove(self)

        def run(self, *args, **kwargs):
            running.set()
            assert release.wait(timeout=5), "Test must release the blocked native run"
            return super().run(*args, **kwargs)

        def __del__(self):
            if getattr(self, "model_path", None) == str(closing_path):
                destroyed.set()

    monkeypatch.setattr(state.ort, "InferenceSession", UntrackedSession)
    running_session = _factory(backend_case, allow_cpu_fallback=False).create(model_path)
    closing_holder = [_factory(backend_case, allow_cpu_fallback=False).create(closing_path)]

    def close_other():
        attempted.set()
        # Drop the final wrapper reference; its finalizer must enter the same
        # process gate as every other native operation on the shared context.
        closing_holder.clear()

    with ThreadPoolExecutor(max_workers=2) as executor:
        run = executor.submit(running_session.run, None, {"images": object()})
        assert running.wait(timeout=2)
        closing = executor.submit(close_other)
        try:
            assert attempted.wait(timeout=2)
            assert not destroyed.wait(timeout=0.05), "GPU destruction overlapped another Session's Run"
        finally:
            release.set()
        assert len(run.result(timeout=5)) == 1
        closing.result(timeout=5)
    assert destroyed.is_set()
    assert closing_holder == []


def test_cpu_run_remains_parallel_to_a_gpu_run(
    backend_case, monkeypatch, model_path
) -> None:
    state = backend_case.state
    session_class = state.ort.InferenceSession
    original_run = session_class.run
    running, release, cpu_entered = Event(), Event(), Event()
    gpu = _factory(backend_case, allow_cpu_fallback=False).create(model_path)
    cpu = _factory(backend_case, device="cpu").create(model_path)

    def blocked_run(native, *args, **kwargs):
        if native.backend == "webgpu":
            running.set()
            assert release.wait(timeout=5), "Test must release the blocked native run"
        else:
            cpu_entered.set()
        return original_run(native, *args, **kwargs)

    monkeypatch.setattr(session_class, "run", blocked_run)
    with ThreadPoolExecutor(max_workers=2) as executor:
        gpu_run = executor.submit(gpu.run, None, {"images": object()})
        assert running.wait(timeout=2)
        cpu_run = executor.submit(cpu.run, None, {"images": object()})
        try:
            assert cpu_entered.wait(timeout=1), "CPU inference was unnecessarily blocked by the GPU gate"
            assert len(cpu_run.result(timeout=1)) == 1
        finally:
            release.set()
        assert len(gpu_run.result(timeout=5)) == 1


def test_cpu_fallback_releases_failed_gpu_under_the_context_gate(
    backend_case, monkeypatch, model_path
) -> None:
    state = backend_case.state
    base_session = state.ort.InferenceSession
    failing_path = model_path.with_name("fallback-model.onnx")
    destruction_started, release_destruction = Event(), Event()
    other_attempted, other_ran = Event(), Event()

    class UntrackedSession(base_session):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            with state.lock:
                state.sessions.remove(self)
            if self.backend == "webgpu" and self.model_path == str(failing_path):
                # A built-in failure has no Python frame retaining native self
                # in its traceback, just like a native ORT exception.
                self.run = {}.__getitem__

        def run(self, *args, **kwargs):
            if self.backend == "webgpu":
                other_ran.set()
            return super().run(*args, **kwargs)

        def __del__(self):
            if getattr(self, "backend", None) == "webgpu" and getattr(self, "model_path", None) == str(failing_path):
                destruction_started.set()
                release_destruction.wait(timeout=5)

    monkeypatch.setattr(state.ort, "InferenceSession", UntrackedSession)
    failing = _factory(backend_case, allow_cpu_fallback=True).create(failing_path)
    other = _factory(backend_case, allow_cpu_fallback=False).create(model_path)

    def run_other():
        other_attempted.set()
        return other.run(None, {"images": object()})

    with ThreadPoolExecutor(max_workers=2) as executor:
        fallback = executor.submit(failing.run, None, {"images": object()})
        try:
            assert destruction_started.wait(timeout=2), "Fallback must release the failed native GPU session"
            other_run = executor.submit(run_other)
            assert other_attempted.wait(timeout=2)
            assert not other_ran.wait(timeout=0.05), "Failed GPU destruction escaped the context gate"
        finally:
            release_destruction.set()
        assert len(fallback.result(timeout=5)) == 1
        assert len(other_run.result(timeout=5)) == 1
    assert failing.backend == "cpu"
    assert other_ran.is_set()


@pytest.mark.parametrize("phase", ["create", "run"])
def test_gpu_exceptions_release_the_process_context_gate(
    backend_case, model_path, phase
) -> None:
    state = backend_case.state
    factory = _factory(backend_case, allow_cpu_fallback=False)
    if phase == "create":
        state.gpu_creation_error = RuntimeError("gpu-construction-error")
        with pytest.raises(RuntimeError, match="gpu-construction-error"):
            factory.create(model_path)
        state.gpu_creation_error = None
    else:
        session = factory.create(model_path)
        state.gpu_run_error = RuntimeError("gpu-run-error")
        with pytest.raises(RuntimeError, match="gpu-run-error"):
            session.run(None, {})
        state.gpu_run_error = None

    def probe_gate():
        # A nonblocking probe from another thread detects a leaked RLock
        # without hanging pytest while trying to start the next GPU run.
        gate = backend_case.module._webgpu_context_lock
        acquired = gate.acquire(blocking=False)
        if acquired:
            gate.release()
        return acquired

    with ThreadPoolExecutor(max_workers=1) as executor:
        assert executor.submit(probe_gate).result(timeout=2), "Native error leaked the GPU context gate"
        assert len(executor.submit(factory.create, model_path).result(timeout=2).run(None, {})) == 1
