"""Protocols shared by the workspace components.

They keep the review service independent from the concrete recognition
implementation and from Qt.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Protocol


class RecognitionPort(Protocol):
    @property
    def workflow(self) -> Any: ...

    @property
    def snapshot(self) -> Any: ...

    @property
    def is_running(self) -> bool: ...

    @property
    def recognition_queued(self) -> bool: ...

    @property
    def queue_position(self) -> int: ...

    def require_idle(self) -> None: ...

    def load_pdf(
        self,
        path: str | Path,
        page_count: int,
        *,
        project_type: str = "",
        eor: str = "",
    ) -> None: ...

    def clear_pdf(self) -> None: ...

    def update_drawing_context(self, *, project_type: str, eor: str) -> None: ...

    def start(
        self,
        stage: Any = "all",
        panel_orientation: str | None = None,
    ) -> Any: ...

    def cancel(self) -> None: ...

    def shutdown(self) -> bool: ...

    def set_current_stage(self, index: int) -> None: ...

    def confirm_current_stage(self) -> int: ...

    def replace_element_result(self, result: Any) -> None: ...

    def publish_prepared_repair(self, result: Any) -> None: ...

    def recover_element_result(self, result: Any) -> None: ...

    def replace_element_review(self, tree: Any, *, expected_tree: Any = None) -> None: ...

    def update_page_classification(self, page_number: int, page_type: str) -> None: ...

    def update_overall_site_orientation(self, orientation: str | None) -> None: ...

    def update_overall_site_review(
        self, results: tuple[Any, ...], orientation: str | None
    ) -> None: ...

    def replace_overall_site_extractions(self, results: tuple[Any, ...]) -> None: ...

    def configure_element_recognition(
        self,
        tracker_definitions: tuple[Any, ...],
        default_panel_orientation: Any = None,
        inv_settings: tuple[Any, ...] = (),
        default_offset_snap_step_strings: float = 1.0,
        expected_inv_names: tuple[str, ...] = (),
    ) -> None: ...

    def update_project_recognition_settings(
        self, orientation: Any, snap_step: float
    ) -> None: ...

    def update_inv_recognition_settings(
        self, inv_name: str, orientation: Any | None, snap_step: float
    ) -> None: ...

    def publish_prepared_inv_names(self, prepared: Any) -> None: ...

    def validate_element_result(self, result: Any) -> Any: ...


class ReviewPort(Protocol):
    @property
    def revision(self) -> int: ...

    def sync(self) -> Any: ...

    def status(self) -> dict[str, Any]: ...

    def context(self, detail: str = "compact", stage: int | None = None) -> dict[str, Any]: ...

    def issues(
        self,
        page_number: int | None = None,
        level: str | None = None,
        stage: str | None = None,
        view: str = "groups",
        offset: int = 0,
        limit: int = 50,
        *,
        include_state: bool = False,
    ) -> dict[str, Any]: ...

    def evidence(
        self,
        page_number: int,
        bbox: Any = None,
        max_size: int | None = None,
    ) -> dict[str, Any]: ...

    def preview(
        self,
        project_id: str,
        base_revision: int,
        operations: Any,
        evidence_ids: Any,
    ) -> dict[str, Any]: ...

    def apply(
        self,
        project_id: str,
        base_revision: int,
        preview_id: str,
        request_id: str,
    ) -> dict[str, Any]: ...

    def preview_inv_names(self, project_id: str, base_revision: int, renames: dict[str,str],
                          evidence_ids: Any, reason: str) -> dict[str,Any]: ...

    def summary(self) -> dict[str, Any]: ...

    def preview_stage_corrections(
        self,
        project_id: str,
        base_revision: int,
        stage: int,
        changes: Any,
        evidence_ids: Any,
        reason: str,
    ) -> dict[str, Any]: ...

    def confirm_stage_review(
        self,
        project_id: str,
        base_revision: int,
        stage: int,
        evidence_ids: Any,
        notes: str,
        panel_orientation: str | None = None,
        gap_resolutions: list[dict[str, Any]] | None = None,
        threshold_review_decision: str | None = None,
        accept_layout_gaps: bool = False,
    ) -> dict[str, Any]: ...


class ReviewStorePort(Protocol):
    @property
    def project_id(self) -> str: ...

    @property
    def directory(self) -> Path: ...

    def write_json(self, relative: str | Path, payload: Mapping[str, Any]) -> Path: ...


class EventSink(Protocol):
    def __call__(self, areas: frozenset[str]) -> None: ...
