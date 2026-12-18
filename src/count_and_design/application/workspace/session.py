"""Authoritative workspace state composition.

WorkspaceSession is the write-serial domain described in
docs/SESSION_ARCHITECTURE.md.  It does not import a review implementation: it
only depends on application.workspace.ports.ReviewPort and on the injected
recognition/job objects.  Its lock only guards the revision counters; sub-object
state is protected by its owner, so publish() can be called from a recognition
worker thread without a lock-order inversion.
"""

from __future__ import annotations

from functools import partial
import logging
from threading import Lock, RLock
from typing import Any, Callable, Iterable, TypeVar

from .contracts import WorkspaceSnapshot
from .events import EventBus, WorkspaceChanged

logger = logging.getLogger(__name__)

T = TypeVar('T')

_PROJECT_AREAS = frozenset({"project"})


class WorkspaceWriteLock:
    """A reentrant write lock that can wake a deferred snapshot capture."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._waiters_lock = Lock()
        self._waiters: set[Callable[[], None]] = set()

    def acquire(self, blocking: bool = True) -> bool:
        return self._lock.acquire(blocking)

    def acquire_or_notify(self, on_release: Callable[[], None]) -> bool:
        with self._waiters_lock:
            if self._lock.acquire(blocking=False):
                return True
            self._waiters.add(on_release)
            return False

    def release(self) -> None:
        with self._waiters_lock:
            self._lock.release()
            waiters, self._waiters = self._waiters, set()
        for notify in waiters:
            notify()

    def __enter__(self) -> None:
        self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()


class WorkspaceSession:
    """Compose the authoritative state of one workspace window."""

    def __init__(
        self,
        workspace_id: str,
        project: Any,
        recognition: Any,
        review: Any,
        jobs: Any,
        events: EventBus,
        project_revision: int = 0,
        *,
        owner_call: Callable[[Callable[[], Any]], Any] | None = None,
    ) -> None:
        self.workspace_id = workspace_id
        self.project = project
        self.recognition = recognition
        self.review = review
        self.jobs = jobs
        self.events = events
        self._lock = Lock()
        self.write_lock = WorkspaceWriteLock()
        self._revision = 0
        # Only used when the project object has no revision of its own.
        self._project_revision = int(project_revision)
        self._shutdown = False
        self._review_subscription: Any = None
        self._owner_call = owner_call
        self._bind_observers()

    def call_on_owner(self, action: Callable[[], T]) -> T:
        """Run an owner commit immediately when the session has no GUI adapter."""
        return action() if self._owner_call is None else self._owner_call(action)

    def notify_external_change(self, source: str, operation: str) -> None:
        self.events.publish(WorkspaceChanged(
            workspace_id=self.workspace_id, revision=self.revision,
            areas=frozenset(), source=source, operation=operation,
        ))

    # -- revisions / events ---------------------------------------------

    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision

    @property
    def project_revision(self) -> int:
        """Revision of the project content.

        The project object owns its own revision (ProjectSession bumps it on
        every formal modification), so the workspace only reports it.  A
        project double without that capability falls back to the counter this
        session used before the project became the single version source.
        """

        revision = getattr(self.project, "revision", None)
        if revision is not None:
            try:
                return int(revision)
            except (TypeError, ValueError):  # pragma: no cover - defensive
                logger.exception("workspace.project.revision is not an integer")
        with self._lock:
            return self._project_revision

    @property
    def review_revision(self) -> int:
        try:
            return int(self.review.revision)
        except Exception:  # pragma: no cover - defensive
            logger.exception("workspace.review_revision failed")
            return 0

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._shutdown

    def publish(self, areas: Iterable[str] | frozenset[str] | str | None = None) -> int:
        """Bump the workspace revision and publish a change event.

        This is also the recognition.on_change callback, so it is invoked with
        frozenset({"recognition"}) from a recognition worker thread.
        """

        if isinstance(areas, str):
            normalized = frozenset({areas})
        else:
            normalized = frozenset(areas or ())
        with self._lock:
            self._revision += 1
            revision = self._revision
        try:
            self.events.publish(
                WorkspaceChanged(
                    workspace_id=self.workspace_id,
                    revision=revision,
                    areas=normalized,
                )
            )
        except Exception:  # pragma: no cover - defensive
            logger.exception("workspace.publish failed")
        return revision

    def bump_project(self) -> int:
        """Record a project modification committed outside the session.

        The project owns its revision and publishes through the on_change
        binding installed by _bind_observers, so this must not publish a
        second time.  A project without mark_changed() keeps the legacy
        counter-and-publish path.
        """

        mark_changed = getattr(self.project, "mark_changed", None)
        if callable(mark_changed):
            mark_changed()
            return self.revision
        with self._lock:
            self._project_revision += 1
        return self.publish(_PROJECT_AREAS)

    def notify_review_changed(self) -> int:
        """Adapter hook for review changes when the port has no subscription."""

        return self.publish(frozenset({"review"}))

    # -- snapshot --------------------------------------------------------

    def snapshot(self) -> WorkspaceSnapshot:
        """Build a read-only composite snapshot.

        The revision fields are read atomically; component snapshots come from
        their owners (each is internally consistent).  The workspace lock is not
        held while calling into recognition/jobs/review, which keeps lock order
        one-way (recognition -> workspace counters).
        """

        with self._lock:
            revision = self._revision
        # Read outside the lock: project_revision may take the workspace lock
        # itself for its fallback counter, and Lock is not reentrant.
        project_revision = self.project_revision
        recognition_snapshot = self.recognition.snapshot
        jobs = tuple(self.jobs.snapshot())
        review_status = self._review_status()
        return WorkspaceSnapshot(
            workspace_id=self.workspace_id,
            revision=revision,
            project_revision=project_revision,
            review_revision=self.review_revision,
            recognition=recognition_snapshot,
            pdf_path=getattr(recognition_snapshot, "pdf_path", None),
            page_count=int(getattr(recognition_snapshot, "page_count", 0) or 0),
            selected_stage=int(
                getattr(
                    getattr(recognition_snapshot, "selected_stage", None),
                    "index",
                    0,
                )
            ),
            stage_statuses=tuple(
                str(getattr(status, "value", status))
                for status in getattr(recognition_snapshot, "stage_statuses", ())
            ),
            panel_orientation=self._panel_orientation(recognition_snapshot),
            jobs=jobs,
            review_complete=_review_complete(review_status),
            project_type=str(
                getattr(
                    getattr(recognition_snapshot, "drawing_context", None),
                    "project_type",
                    "",
                )
            ),
            eor=str(
                getattr(
                    getattr(recognition_snapshot, "drawing_context", None),
                    "eor",
                    "",
                )
            ),
        )

    # -- lifecycle -------------------------------------------------------

    def shutdown(self) -> bool:
        if not self.write_lock.acquire(blocking=False):
            return False
        try:
            with self._lock:
                self._shutdown = True
            shutdown = getattr(self.recognition, "shutdown", None)
            if shutdown is not None and not shutdown():
                return False
            self._close_review_subscription()
            return True
        finally:
            self.write_lock.release()

    # -- observers -------------------------------------------------------

    def _bind_observers(self) -> None:
        self._bind_project_observer()
        # The recognition session owns its workflow lock; publish() only bumps
        # the counters and emits the event.
        try:
            self.recognition.on_change = self.publish
        except Exception:  # pragma: no cover - defensive
            logger.exception("workspace.recognition.on_change binding failed")
        self._bind_review_observer()

    def _bind_project_observer(self) -> None:
        # ProjectSession owns the project revision and calls on_change() after
        # every content change; publish() then emits the one "project" event.
        try:
            self.project.on_change = partial(self.publish, _PROJECT_AREAS)
        except AttributeError:
            # A project double without the observer hook keeps the legacy
            # counter path in bump_project().
            pass
        except Exception:  # pragma: no cover - defensive
            logger.exception("workspace.project.on_change binding failed")

    def _bind_review_observer(self) -> None:
        try:
            self.review.on_change = self._on_review_changed
            return
        except AttributeError:
            pass
        except Exception:  # pragma: no cover - defensive
            logger.exception("workspace.review.on_change binding failed")
            return
        binder = getattr(self.review, "subscribe", None)
        if callable(binder):
            try:
                self._review_subscription = binder(self._on_review_changed)
            except Exception:  # pragma: no cover - defensive
                logger.exception("workspace.review.subscribe failed")

    def _on_review_changed(self, *_args: Any, **_kwargs: Any) -> int:
        return self.publish(frozenset({"review"}))

    def _close_review_subscription(self) -> None:
        subscription = self._review_subscription
        self._review_subscription = None
        close = getattr(subscription, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # pragma: no cover - defensive
                logger.exception("workspace.review subscription close failed")

    def _review_status(self) -> dict[str, Any]:
        try:
            status = self.review.status()
        except Exception:  # pragma: no cover - defensive
            logger.exception("workspace.review.status failed")
            return {}
        return status if isinstance(status, dict) else {}

    def _panel_orientation(self, recognition_snapshot: Any) -> str:
        orientation = getattr(recognition_snapshot, "overall_site_orientation", None)
        if orientation:
            return str(orientation)
        try:
            return str(self.recognition.workflow.panel_orientation.value)
        except Exception:  # pragma: no cover - optional composition detail
            return ""


def _review_complete(status: dict[str, Any]) -> bool:
    for key in ("review_complete", "complete", "confirmed"):
        if key in status and status[key] is not None:
            return bool(status[key])
    return False
