"""Process-local HTTP transport with crash-safe admission shared across windows."""

from __future__ import annotations

from count_and_design.application.config import ExecutionConfig

from count_and_design.application.config import (
    ProviderRuntimeConfig,
)

import asyncio
import atexit
from collections.abc import Awaitable, Callable
from threading import Event, Lock, Thread
from typing import TypeVar

import httpx


from ..types import LlmServiceError


_Result = TypeVar("_Result")


def openrouter_concurrency() -> int:
    return ProviderRuntimeConfig.from_env().openrouter_max_concurrency


class OpenRouterRuntime:
    """Bridge synchronous recognition workers to a shared async connection pool.

    Admission, execution and fallback consume one step budget. Cancellation
    closes sockets before returning the provider slot.
    """

    def __init__(self, concurrency: int, *, name: str = "openrouter") -> None:
        if concurrency <= 0:
            raise ValueError("Provider concurrency must be greater than zero.")
        self.concurrency = concurrency
        self.name = name
        self._ready = Event()
        self._startup_error: Exception | None = None
        self._thread = Thread(target=self._run, name=f"{name}-io", daemon=True)
        self._thread.start()
        self._ready.wait()
        if self._startup_error is not None:
            raise RuntimeError(
                "Could not start OpenRouter HTTP transport."
            ) from self._startup_error

    def _run(self) -> None:
        try:
            asyncio.run(self._serve())
        except Exception as exc:
            self._startup_error = exc
        finally:
            self._ready.set()

    async def _serve(self) -> None:
        from count_and_design.application.provider_budget import ProviderBudget
        self._budget = ProviderBudget(self.name, self.concurrency)
        self._loop = asyncio.get_running_loop()
        self._slots = asyncio.Semaphore(self.concurrency)
        self._stop = asyncio.Event()
        async with httpx.AsyncClient(
            limits=httpx.Limits(
                max_connections=self.concurrency,
                max_keepalive_connections=self.concurrency,
            ),
            timeout=None,
            follow_redirects=True,
        ) as self._client:
            self._ready.set()
            await self._stop.wait()

    def run(
        self,
        operation: Callable[[httpx.AsyncClient], Awaitable[_Result]],
        timeout: float | None,
    ) -> _Result:
        return asyncio.run_coroutine_threadsafe(
            self._execute(operation, timeout), self._loop,
        ).result()

    async def _execute(self, operation, timeout):
        from ..deadline import request_timeout, report_provider_status

        limit = request_timeout(timeout)
        lease = None
        admitted = False
        phase = "admission"
        try:
            report_provider_status("Waiting for provider quota")
            async with asyncio.timeout(limit):
                await self._slots.acquire()
                admitted = True
                lease = await self._budget.acquire()
                report_provider_status("Calling provider")
                phase = "execution"
                return await operation(self._client)
        except TimeoutError as exc:
            raise LlmServiceError(
                f"{'OpenRouter' if self.name == 'openrouter' else self.name.title()} {phase} "
                f"exceeded its {limit:g}s total time limit."
            ) from exc
        finally:
            if lease is not None:
                lease.close()
            if admitted:
                self._slots.release()

    def close(self) -> None:
        if self._thread.is_alive():
            self._loop.call_soon_threadsafe(self._stop.set)
            self._thread.join(timeout=ExecutionConfig.from_env().provider_transport_shutdown_timeout_seconds)


_runtime: OpenRouterRuntime | None = None
_runtime_lock = Lock()


def get_openrouter_runtime() -> OpenRouterRuntime:
    global _runtime
    with _runtime_lock:
        if _runtime is None:
            _runtime = OpenRouterRuntime(openrouter_concurrency())
            atexit.register(_runtime.close)
        return _runtime
