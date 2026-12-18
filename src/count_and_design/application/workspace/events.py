"""Workspace events and an in-process event bus."""

from __future__ import annotations

from dataclasses import dataclass, replace
import logging
from threading import Lock
from typing import Callable, Protocol

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WorkspaceEvent:
    workspace_id: str
    revision: int
    sequence: int = 0


@dataclass(frozen=True)
class WorkspaceChanged(WorkspaceEvent):
    areas: frozenset[str] = frozenset()
    source: str = ""
    operation: str = ""


@dataclass(frozen=True)
class JobProgress(WorkspaceEvent):
    operation_id: str = ""
    completed: int = 0
    total: int = 0
    detail: str = ""


@dataclass(frozen=True)
class JobFinished(WorkspaceEvent):
    operation_id: str = ""
    status: str = ""
    error: str | None = None


EventListener = Callable[[WorkspaceEvent], None]


class Subscription(Protocol):
    def close(self) -> None: ...


class EventBus:
    """Thread-safe, bounded-order notification bus.

    Subscribers must not mutate workspace state.  Exceptions from a subscriber
    are logged and isolated so one bad listener cannot break a commit.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._listeners: dict[int, EventListener] = {}
        self._next_listener_id = 1
        self._sequence = 0

    def subscribe(self, listener: EventListener) -> Subscription:
        with self._lock:
            listener_id = self._next_listener_id
            self._next_listener_id += 1
            self._listeners[listener_id] = listener

        class _Subscription:
            def __init__(self, bus: EventBus, key: int) -> None:
                self._bus = bus
                self._key = key

            def close(self) -> None:
                self._bus.unsubscribe(self._key)

        return _Subscription(self, listener_id)

    def unsubscribe(self, listener_id: int) -> None:
        with self._lock:
            self._listeners.pop(listener_id, None)

    def publish(self, event: WorkspaceEvent) -> WorkspaceEvent:
        with self._lock:
            self._sequence += 1
            sequenced = replace(event, sequence=self._sequence)
            listeners = tuple(self._listeners.values())
        for listener in listeners:
            try:
                listener(sequenced)
            except Exception:
                logger.exception("Workspace event listener failed")
        return sequenced
