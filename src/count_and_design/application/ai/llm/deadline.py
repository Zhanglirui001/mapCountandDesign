"""One budget across validation retries, model fallbacks and queue admission."""

from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic
from math import isfinite

from .types import LlmServiceError

_deadline = ContextVar("recognition_deadline", default=None)
_observer = ContextVar("provider_status", default=None)


def remaining():
    deadline = _deadline.get()
    return None if deadline is None else max(0, deadline - monotonic())


def request_timeout(explicit: float | None = None) -> float:
    """Use the owning step's remaining budget, or an explicit standalone budget.

    A transport must not apply a second cap to a scoped step. Standalone callers
    must supply their own budget; there is no provider-wide fallback.
    """
    left = remaining()
    limit = explicit if left is None else left
    if limit is None:
        raise LlmServiceError("A standalone provider call requires an explicit step timeout.")
    if not isfinite(limit) or limit <= 0:
        raise LlmServiceError("The step time limit was already exhausted or is invalid.")
    return limit


@contextmanager
def provider_status(callback):
    token = _observer.set(callback)
    try:
        yield
    finally:
        _observer.reset(token)


def report_provider_status(message):
    callback = _observer.get()
    if callback is not None:
        callback(message)


@contextmanager
def recognition_deadline(seconds):
    # Step boundaries are independent. Provider retries use remaining(), never
    # open another scope or impose their own provider deadline.
    token = _deadline.set(monotonic() + seconds)
    try:
        yield
        request_timeout()
    finally:
        _deadline.reset(token)
