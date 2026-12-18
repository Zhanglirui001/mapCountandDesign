"""Stateful application session for a project and its version history."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any

from ..models import Inv, Project
from ..file_integrity import IntegrityStatus, atomic_write_json
from .core.persistence import LoadedProject, ProjectPersistenceService
from .version_manager import VersionManager


class NegativeBoxPositionError(ValueError):
    """Raised before opening a project that needs Special Row repair."""

    def __init__(self, count: int) -> None:
        self.count = count
        super().__init__(f"Project contains {count} negative Special Row value(s)")


class ProjectSession:
    """Own the current project, file path, persistence, and version tree."""

    def __init__(
        self,
        translate: Callable[[str, str], str],
        persistence: ProjectPersistenceService | None = None,
    ) -> None:
        self._translate = translate
        self._persistence = persistence or ProjectPersistenceService()
        self._project = self._persistence.new_project()
        self._current_file: Path | None = None
        self._version_manager = VersionManager(translate)
        # The project's own revision is the single version source for formal
        # project modifications; on_change lets the owner (the workspace)
        # publish the change without knowing which operation caused it.
        self.revision: int = 0
        self.on_change: Callable[[], None] | None = None

    @property
    def project(self) -> Project:
        return self._project

    @property
    def current_file(self) -> Path | None:
        return self._current_file

    @property
    def version_manager(self) -> VersionManager:
        return self._version_manager

    def mark_changed(self) -> None:
        """Record a formal change to the current project.

        Every method that really changes project content calls this exactly
        once; construction, reads and saves that leave the content untouched
        do not.  The revision is bumped first so an observer that reads it
        during the callback already sees the new value.
        """

        self.revision += 1
        notify = self.on_change
        if notify is not None:
            notify()

    def replace_project(self, project: Project) -> None:
        """Replace the in-memory project without changing file/history state."""
        self._project = project
        self.mark_changed()

    def replace_version_manager(self, version_manager: VersionManager) -> None:
        """Replace version history when loading or restoring a session."""
        self._version_manager = version_manager

    def new_project(self) -> None:
        self._project = self._persistence.new_project()
        self._current_file = None
        self._version_manager.clear()
        self.mark_changed()

    def open_project(
        self,
        path: str,
        *,
        normalize_negative_special_rows: bool = False,
    ) -> IntegrityStatus:
        return self.install_open_project(self.prepare_open_project(path, normalize_negative_special_rows))

    def prepare_open_project(
        self, path: str, normalize_negative_special_rows: bool
    ) -> tuple[LoadedProject, VersionManager]:
        loaded = self._persistence.open_project(path)
        if loaded.negative_special_row_count > 0 and not normalize_negative_special_rows:
            raise NegativeBoxPositionError(loaded.negative_special_row_count)
        if loaded.integrity_status is IntegrityStatus.MODIFIED or not loaded.version_tree:
            history = VersionManager(self._translate)
        else:
            history = VersionManager.from_dict(
                loaded.version_tree, self._translate,
                lock_legacy=int(loaded.version_tree.get("history_format", 1)) < 2,
            )
            if loaded.integrity_status is IntegrityStatus.LEGACY_UNSIGNED:
                history.lock_existing_history()
        return loaded, history

    def install_open_project(self, prepared: tuple[LoadedProject, VersionManager]) -> IntegrityStatus:
        loaded, history = prepared
        self.install_document(loaded.project, history, path=loaded.path)
        return loaded.integrity_status

    def install_document(
        self, project: Project, history: VersionManager, *, path: Path | None = None
    ) -> None:
        """Publish a prepared project, history and file binding together."""
        self._project = project
        self._version_manager = history
        self._current_file = path
        self.mark_changed()

    def save_project(self, *, run_io=None) -> None:
        if self._current_file is None:
            raise ValueError("No save path selected")
        self.save_project_as(self._current_file, run_io=run_io)

    def save_project_as(self, path: str | Path, *, run_io=None) -> None:
        if run_io is None:
            self._current_file = self._persistence.save_project(self._project, path, self._version_manager)
            return
        project = self._project
        payload = self.build_recovery_payload()
        written = run_io(lambda: atomic_write_json(Path(path), payload))
        if self._project is project:
            self._current_file = written

    def checkout_node(self, node_id: str) -> bool:
        if not self._version_manager.can_navigate_to(node_id):
            return False
        self._project = self._version_manager.checkout(node_id, self._project)
        self.mark_changed()
        return True

    def add_inv(self, name: str) -> None:
        pre = self._project.to_dict()
        self._project.invs.append(Inv(name=name))
        self._version_manager.commit(
            pre,
            self._project,
            "version.add_inv",
        )
        self.mark_changed()

    def commit(self, previous: dict[str, Any], description: str) -> None:
        self._version_manager.commit(previous, self._project, description)
        # Only a real content change is a new project revision.  A merge or
        # refresh that finds no diff must not publish a project event.
        if previous != self._project.to_dict():
            self.mark_changed()

    def commit_replacement(self, project: Project, description: str) -> None:
        """Publish a fully prepared replacement with a single undo revision."""
        previous = self._project.to_dict()
        if previous != project.to_dict():
            self._version_manager.commit(previous, project, description)
            self._project = project
            self.mark_changed()

    def build_recovery_payload(self) -> dict[str, Any]:
        return self._persistence.build_payload(
            self._project,
            self._version_manager,
        )

    def capture_recovery_document(self) -> dict[str, Any]:
        # Version nodes and project presets can expose mutable data in to_dict().
        return deepcopy(self._persistence.document_payload(self._project, self._version_manager))
