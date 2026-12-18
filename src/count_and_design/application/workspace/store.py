"""Review artefact storage for one workspace project.

``ReviewStore`` owns the on-disk project directory, atomic JSON/binary writes
into it, and the in-memory evidence index, pending previews, idempotency
receipts and applied-correction history for the current process.  It has no Qt,
transport or workflow dependency: the review service decides *when* an artefact
is stale, the store only enforces the binding to a review revision.

Thread model: every mutating method belongs to the workspace write-serial
domain.  Container properties are handed out for read-only use by callers that
already hold that domain; do not mutate them directly.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from threading import RLock
from typing import Any, Mapping
from uuid import uuid4


def _io_path(path: Path, *, force: bool = False) -> Path:
    """Use Windows extended paths for long artefacts without a registry change."""
    if os.name != "nt":
        return path
    absolute = str(path.absolute())
    if absolute.startswith("\\\\?\\") or (not force and len(absolute) < 260):
        return path
    return Path("\\\\?\\UNC\\" + absolute[2:] if absolute.startswith("\\\\") else "\\\\?\\" + absolute)


def _atomic_write(path: str | Path, data: bytes) -> Path:
    """Short, unique sibling names avoid MAX_PATH overflow and shared .tmp races."""
    path = _io_path(Path(path))
    parent = _io_path(path.parent,force=True)
    parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".cad-", suffix=".tmp", dir=parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Atomically write UTF-8 JSON without appending to a near-limit filename."""
    return _atomic_write(path, json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"))


def write_bytes(path: str | Path, data: bytes) -> Path:
    return _atomic_write(path, data)


def default_review_directory() -> Path:
    """Fallback root for callers that supply no directory.

    A real workspace always passes its application data directory; this only
    keeps headless/embedded use working without inventing a project location.
    """
    return Path(tempfile.gettempdir()) / "count-and-design" / "review"


class ReviewStore:
    """Project directory layout plus revision-bound in-memory artefacts."""

    def __init__(self, directory: str | Path | None = None, project_id: str | None = None) -> None:
        self._project_id = str(project_id) if project_id else uuid4().hex
        root = Path(directory) if directory is not None else default_review_directory()
        # Normalise once so write_json/write_bytes can tell absolute evidence
        # paths from project-relative artefact names.
        self._directory = root.resolve()
        self._lock = RLock()
        self._evidence: dict[str, tuple[int, int]] = {}
        self._evidence_claims: dict[str, dict[str, Any]] = {}
        self._previews: dict[str, tuple[Any, ...]] = {}
        self._receipts: dict[str, tuple[Any, Any]] = {}
        self._history: list[dict[str, Any]] = []

    # -- identity and paths ------------------------------------------------

    @property
    def project_id(self) -> str:
        """Identifier of the review project this store belongs to."""
        return self._project_id

    @property
    def directory(self) -> Path:
        """Root directory; each project owns ``<directory>/<project_id>``."""
        return self._directory

    @property
    def project_directory(self) -> Path:
        """Directory that holds this project's artefacts."""
        return self._directory / self._project_id

    def resolve(self, relative: str | Path) -> Path:
        """Resolve an artefact path; absolute paths pass through unchanged."""
        path = Path(relative)
        return _io_path(path if path.is_absolute() else self.project_directory / path)

    def evidence_directory(self, evidence_id: str, *, create: bool = True) -> Path:
        """Return ``<project>/evidence/<evidence_id>`` (created by default)."""
        path = self.resolve(Path("evidence") / evidence_id)
        if create:
            path.mkdir(parents=True, exist_ok=True)
        return path

    # -- writes ------------------------------------------------------------

    def write_json(self, relative: str | Path, payload: Mapping[str, Any]) -> Path:
        """Atomically write ``payload`` under the project directory."""
        return write_json(self.resolve(relative), payload)

    def write_bytes(self, relative: str | Path, data: bytes) -> Path:
        """Atomically write binary content under the project directory."""
        return write_bytes(self.resolve(relative), data)

    # -- in-memory containers ---------------------------------------------

    @property
    def evidence(self) -> dict[str, tuple[int, int]]:
        """``evidence_id -> (revision, page_number)`` for this process."""
        return self._evidence

    @property
    def previews(self) -> dict[str, tuple[Any, ...]]:
        """Pending correction previews keyed by preview id."""
        return self._previews

    @property
    def receipts(self) -> dict[str, tuple[Any, Any]]:
        """``request_id -> (fingerprint, receipt)`` idempotency records."""
        return self._receipts

    @property
    def history(self) -> list[dict[str, Any]]:
        """Applied corrections in publication order."""
        return self._history

    # -- evidence index ----------------------------------------------------

    def add_evidence(self, evidence_id: str, revision: int, page_number: int) -> None:
        """Register rendered evidence against the revision that produced it."""
        with self._lock:
            self._evidence[evidence_id] = (revision, page_number)

    def evidence_entry(self, evidence_id: str) -> tuple[int, int] | None:
        """Return ``(revision, page_number)`` or ``None`` when unknown."""
        with self._lock:
            return self._evidence.get(evidence_id)

    def bind_evidence(self, evidence_id: str, claim: dict[str, Any]) -> None:
        """Retain original-image provenance independently of an overlay revision."""
        with self._lock:
            self._evidence_claims[evidence_id] = claim

    def evidence_claim(self, evidence_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self._evidence_claims.get(evidence_id)

    def evidence_claims(self) -> dict[str, dict[str, Any]]:
        """Snapshot original-image claims, including claims with stale overlays."""
        with self._lock:
            return {key: {**claim, "scopes": dict(claim["scopes"])}
                    for key, claim in self._evidence_claims.items()}

    def evidence_for(self, revision: int) -> dict[str, tuple[int, int]]:
        """Evidence entries bound to ``revision`` (insertion order kept)."""
        with self._lock:
            return {key: item for key, item in self._evidence.items() if item[0] == revision}

    # -- previews ----------------------------------------------------------

    def add_preview(self, preview_id: str, record: tuple[Any, ...]) -> None:
        """Remember a preview candidate; the record starts with its revision."""
        with self._lock:
            self._previews[preview_id] = record

    def preview(self, preview_id: str) -> tuple[Any, ...] | None:
        """Return the preview record or ``None`` when unknown/stale."""
        with self._lock:
            return self._previews.get(preview_id)

    def clear_previews(self) -> None:
        """Drop every pending preview (revision bumps and project switches)."""
        with self._lock:
            self._previews.clear()

    # -- receipts and audit history ---------------------------------------

    def add_receipt(self, request_id: str, fingerprint: Any, receipt: dict[str, Any]) -> None:
        """Record the idempotent outcome of ``request_id``."""
        with self._lock:
            self._receipts[request_id] = (fingerprint, receipt)

    def receipt(self, request_id: str) -> tuple[Any, Any] | None:
        """Return ``(fingerprint, receipt)`` for a repeated request id."""
        with self._lock:
            return self._receipts.get(request_id)

    def add_history(self, entry: dict[str, Any]) -> None:
        """Append one applied-correction entry to the audit history."""
        with self._lock:
            self._history.append(entry)

    # -- invalidation ------------------------------------------------------

    def invalidate_before(self, revision: int) -> None:
        """Forget previews and evidence bound to a revision older than ``revision``.

        Old previews and overlays are stale. Original-image provenance remains
        in the claim index and may back unchanged target scopes after the normal
        source/parameter/scope guards pass. Receipts and history also survive.
        """
        with self._lock:
            for key in [key for key, item in self._previews.items() if item and item[0] < revision]:
                del self._previews[key]
            for key in [key for key, item in self._evidence.items() if item[0] < revision]:
                del self._evidence[key]
