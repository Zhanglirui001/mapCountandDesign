"""Native WebGPU plugin registration and explicit, observable CPU fallback.

Do not pass WebGPU as a legacy ``providers=[...]`` string: it is a plugin EP
and must be attached to SessionOptions through its discovered OrtEpDevice.
"""

from __future__ import annotations

from count_and_design.application.config import YoloRuntimeConfig

import logging
from pathlib import Path
from threading import Lock, RLock
from time import perf_counter
from typing import Any

logger = logging.getLogger(__name__)
_registration_lock = Lock()
_registered_runtime: Any = None
# Plugin 0.5 requires caller serialization on older ORT hosts, including
# ORT 1.29.0. All sessions share the default device/context. A detector-local
# queue is NOT sufficient: uploads, Run and native session destruction across
# different models must not overlap. RLock also allows same-thread finalizers.
_webgpu_context_lock = RLock()


def resolve_device(device: str | None = None) -> str:

    if device is None:
        import os

        device = YoloRuntimeConfig.from_env().yolo_device
    value = str(device).strip().lower()
    if value in {"auto", "gpu", "webgpu"}:
        return "webgpu"
    if value == "cpu":
        return "cpu"
    raise ValueError(
        f"Unsupported YOLO device {device!r}; use webgpu (default), auto, gpu or cpu."
    )


def _webgpu_device(ort: Any) -> tuple[Any, str]:
    global _registered_runtime

    import onnxruntime_ep_webgpu as webgpu_ep

    # Registration belongs to the ORT environment, not a detector/model. Keep
    # the library registered for process lifetime; unloading invalidates sessions.
    with _registration_lock:
        if _registered_runtime is not ort:
            ort.register_execution_provider_library(
                "count_and_design_webgpu", webgpu_ep.get_library_path()
            )
            _registered_runtime = ort
        name = webgpu_ep.get_ep_name()
        devices = [d for d in ort.get_ep_devices() if d.ep_name == name]
    if not devices:
        raise RuntimeError("No WebGPU device found; check GPU drivers and D3D12/Vulkan/Metal support")
    # EP device selection is NOT physical adapter selection in plugin 0.5.
    # Dawn's adapterIndex option selects the GPU independently. Its ordering
    # need not match get_ep_devices() or hardware device_id.
    return devices[0], name


class OnnxSessionFactory:
    """Create GPU-first sessions without silently accepting ORT CPU fallback."""

    def __init__(
        self,
        intra_op_threads: int,
        device: str | None = None,
        allow_cpu_fallback: bool | None = None,
    ) -> None:


        self.device = resolve_device(device)
        self.allow_cpu_fallback = (
            YoloRuntimeConfig.from_env().yolo_gpu_fallback
            if allow_cpu_fallback is None else allow_cpu_fallback
        )
        self.intra_op_threads = max(1, intra_op_threads)
        import onnxruntime as ort

        self._ort = ort
        # A failed GPU attempt is not repeated for every CPU pool entry.
        self._gpu_failed = False

    def _options(self) -> Any:
        options = self._ort.SessionOptions()
        options.intra_op_num_threads = self.intra_op_threads
        options.inter_op_num_threads = 1
        options.execution_mode = self._ort.ExecutionMode.ORT_SEQUENTIAL
        return options

    def _cpu_session(self, path: str) -> Any:
        return self._ort.InferenceSession(
            path, sess_options=self._options(), providers=["CPUExecutionProvider"]
        )

    def _gpu_session(self, path: str) -> OnnxSession:
        # Caller holds _webgpu_context_lock throughout native initialization,
        # including model initializer uploads and cleanup on failure.
        session = None
        try:
            device, name = _webgpu_device(self._ort)
            options = self._options()
            provider_options = {
                "preferredLayout": "NHWC",
                "powerPreference": "high-performance",
            }
            import os

            adapter = YoloRuntimeConfig.from_env().yolo_webgpu_adapter.strip()
            if adapter:
                if int(adapter) < 0:
                    raise ValueError("YOLO_WEBGPU_ADAPTER must be >= 0")
                provider_options["adapterIndex"] = str(int(adapter))
            options.add_provider_for_devices([device], provider_options)
            # Leave graph capture off: YOLO exports may contain CPU-only
            # shape/NMS nodes. ORT can partition those nodes onto the CPU.
            session = self._ort.InferenceSession(
                path, sess_options=options, enable_fallback=False
            )
            session.disable_fallback()
            if name not in session.get_providers():
                raise RuntimeError(f"ORT did not activate {name}")
            logger.info("yolo.backend model=%s backend=webgpu provider=%s adapter=%s", path, name, adapter or "auto/high-performance")
            return OnnxSession(session, "webgpu", self, path)
        except Exception:
            # Do not retain a failed native session in the traceback until
            # after the caller has released the shared-context lock.
            session = None
            raise

    def create(self, model_path: str | Path) -> OnnxSession:
        path = str(model_path)
        if self.device == "webgpu" and not self._gpu_failed:
            try:
                with _webgpu_context_lock:
                    return self._gpu_session(path)
            except Exception as exc:
                if not self.allow_cpu_fallback:
                    raise RuntimeError(f"WebGPU initialization failed for {path}: {exc}") from exc
                self._gpu_failed = True
                logger.warning("yolo.backend model=%s WebGPU unavailable; falling back to CPU: %s", path, exc)
        session = self._cpu_session(path)
        logger.info("yolo.backend model=%s backend=cpu", path)
        return OnnxSession(session, "cpu", self, path)


class OnnxSession:
    """A pool-owned session; a failed GPU run is retried on CPU only once.

    The detector's queue provides exclusive ownership during run(). Replacing
    the underlying session here preserves queue identity, so waiting callers
    cannot be stranded on an abandoned GPU pool after a device-loss error.
    """

    def __init__(self, session: Any, backend: str, factory: OnnxSessionFactory, path: str) -> None:
        self._session = session
        self.backend = backend
        self._factory = factory
        self._path = path
        self.last_run_metrics = {"context_wait_seconds": 0.0, "native_run_seconds": 0.0}

    def get_inputs(self) -> Any:
        return self._session.get_inputs()

    def get_modelmeta(self) -> Any:
        return self._session.get_modelmeta()

    def get_providers(self) -> Any:
        return self._session.get_providers()

    def run(self, output_names: Any, input_feed: Any) -> Any:
        started = perf_counter()
        if self.backend == "cpu":
            try:
                return self._session.run(output_names, input_feed)
            finally:
                self.last_run_metrics = {
                    "context_wait_seconds": 0.0,
                    "native_run_seconds": perf_counter() - started,
                }
        # Different detector queues/factories still use the same native context.
        # Hold this through the entire Run, including CPU/GPU partition copies.
        with _webgpu_context_lock:
            acquired = perf_counter()
            try:
                return self._session.run(output_names, input_feed)
            except Exception as exc:
                if not self._factory.allow_cpu_fallback:
                    raise
                logger.warning(
                    "yolo.backend model=%s WebGPU inference failed; retrying once on CPU: %s",
                    self._path, exc,
                )
                # Release the failed native GPU session while still protected.
                self._session = self._factory._cpu_session(self._path)
                self.backend = "cpu"
            finally:
                self.last_run_metrics = {
                    "context_wait_seconds": acquired - started,
                    "native_run_seconds": perf_counter() - acquired,
                }
        # The CPU retry and all later CPU calls do not monopolize the GPU lock.
        retry_started = perf_counter()
        try:
            return self._session.run(output_names, input_feed)
        finally:
            self.last_run_metrics["native_run_seconds"] += perf_counter() - retry_started

    def __del__(self) -> None:
        # Dropping a detector pool can release weights/buffers while a different
        # model is running. Native session destruction is a device operation too.
        try:
            if self.backend == "webgpu":
                with _webgpu_context_lock:
                    self._session = None
        except Exception:
            # Module globals may already be gone during interpreter shutdown.
            pass
