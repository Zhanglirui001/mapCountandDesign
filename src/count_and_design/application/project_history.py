"""Transactional local project history and safe, typed workflow snapshots."""
from __future__ import annotations

import base64
from contextlib import contextmanager
from dataclasses import fields, is_dataclass
from datetime import datetime
from enum import Enum
import hashlib
import importlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import sqlite3
import zlib

from .config import ProjectHistoryConfig


TYPE_MODULES = (
    "count_and_design.application.ai_statistics.models",
    "count_and_design.application.ai_statistics.element_recognition.contracts",
    "count_and_design.application.ai_statistics.element_recognition.inv_name_matching",
    "count_and_design.application.ai_statistics.info_recognition.overall_site",
    "count_and_design.application.ai.types",
)


def _types():
    return {f"{value.__module__}.{value.__name__}": value
            for name in TYPE_MODULES
            for value in vars(importlib.import_module(name)).values()
            if isinstance(value, type) and (is_dataclass(value) or issubclass(value, Enum))}


_LAZY_PAGE_IMAGES = None


def _lazy_page_images_type():
    """Resolve LazyPageImages once for the recursive walkers below.

    A ``from ... import`` executed on every recursive call is not free:
    PySide6 installs an import hook, so the local import costs microseconds
    per encoded value once the GUI is running.  A 20 MB Agent3 snapshot has
    hundreds of thousands of values, which turned every project save (and
    therefore closing the window) into a multi-second stall.
    """

    global _LAZY_PAGE_IMAGES
    lazy = _LAZY_PAGE_IMAGES
    if lazy is None:
        from .ai_statistics.models import LazyPageImages

        _LAZY_PAGE_IMAGES = lazy = LazyPageImages
    return lazy


def encode(value):
    LazyPageImages = _LAZY_PAGE_IMAGES or _lazy_page_images_type()
    if isinstance(value, Enum):
        return {"type": f"{type(value).__module__}.{type(value).__name__}", "enum": value.value}
    if is_dataclass(value):
        return {"type": f"{type(value).__module__}.{type(value).__name__}",
                "fields": {f.name: encode(getattr(value, f.name)) for f in fields(value) if f.init}}
    if isinstance(value, LazyPageImages):
        return {"lazy_images": [str(value._pdf_path), len(value), value._width, value._height]}
    if isinstance(value, Path):
        return {"path": str(value)}
    if isinstance(value, bytes):
        return {"bytes": base64.b64encode(value).decode("ascii")}
    if isinstance(value, dict):
        return {"mapping": [[encode(k), encode(v)] for k, v in value.items()]}
    if isinstance(value, (tuple, list)):
        return {"tuple" if isinstance(value, tuple) else "list": [encode(v) for v in value]}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported history value: {type(value).__name__}")


def decode(value, registry=None, pdf_path=None):
    LazyPageImages = _LAZY_PAGE_IMAGES or _lazy_page_images_type()
    if not isinstance(value, dict):
        return value
    registry = registry if registry is not None else _types()
    child = lambda v: decode(v, registry, pdf_path)
    if "type" in value:
        cls = registry[value["type"]]  # Explicit whitelist; never import a type from saved input.
        if "enum" in value:
            return cls(value["enum"])
        saved_fields = value["fields"]
        if value["type"] == "count_and_design.application.ai_statistics.models.NodeDraft":
            from ..models.migrations import migrate_node_data

            saved_fields = migrate_node_data(saved_fields)
        return cls(**{k: child(v) for k, v in saved_fields.items()})
    if "lazy_images" in value:
        path, count, width, height = value["lazy_images"]
        return LazyPageImages(pdf_path or path, count, width=width, height=height)
    if "path" in value:
        return Path(value["path"])
    if "bytes" in value:
        return base64.b64decode(value["bytes"], validate=True)
    if "mapping" in value:
        return {child(k): child(v) for k, v in value["mapping"]}
    if "tuple" in value:
        return tuple(child(v) for v in value["tuple"])
    if "list" in value:
        return [child(v) for v in value["list"]]
    raise ValueError("Invalid history snapshot")


def serialize_history_payload(payload: dict) -> bytes:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")


class ProjectHistoryStore:
    def _drawing_path(self, project_id, drawing_name):
        if not project_id.isascii() or not project_id.isdigit():
            raise ValueError("Invalid project ID")
        # Imported metadata is a filename, never a directory. Keep names valid
        # on Windows and bounded so long source names still work in AppData.
        stem = PureWindowsPath(drawing_name).stem
        stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", stem).strip(" .")
        stem = stem.encode("utf-16-le")[:240].decode("utf-16-le", errors="ignore").rstrip(" .")
        return self.directory / f"{project_id}_{stem or 'drawing'}.pdf"

    @staticmethod
    def _remove_cache(path):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass  # Another window may still hold the disposable PDF cache.

    def __init__(self, directory=None):
        self._config = ProjectHistoryConfig.from_env()
        self.directory = Path(directory) if directory is not None else self._config.directory
        self.directory.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            for statement in '''
                CREATE TABLE IF NOT EXISTS history_sequence(day TEXT PRIMARY KEY, value INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS history_projects(
                    id TEXT PRIMARY KEY, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                    drawing_name TEXT NOT NULL, status TEXT NOT NULL
                        CHECK(status IN ('Agent1','Agent2','Agent3','Agent4','Completed')),
                    schema_version INTEGER NOT NULL DEFAULT 1,
                    snapshot BLOB NOT NULL, snapshot_sha256 TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS history_projects_created ON history_projects(created_at DESC, id DESC);
            '''.split(";"):
                if statement.strip():
                    db.execute(statement)
            migrated = self._initialize_drawings(db)
        if migrated:
            # DROP frees pages for reuse; VACUUM also returns that space to disk.
            # A busy reader may prevent compaction, but must not undo migration.
            with self._db() as db:
                try:
                    db.execute("VACUUM")
                except sqlite3.OperationalError:
                    pass
        self._clean_legacy_caches()

    def _initialize_drawings(self, db):
        columns = {row["name"] for row in db.execute("PRAGMA table_info(history_drawings)")}
        legacy = "content" in columns
        if legacy:
            db.execute("ALTER TABLE history_drawings RENAME TO history_drawings_legacy")
        db.execute('''CREATE TABLE IF NOT EXISTS history_pdf_assets(
            sha256 TEXT PRIMARY KEY, content BLOB NOT NULL,
            cache_project_id TEXT NOT NULL, drawing_name TEXT NOT NULL)''')
        db.execute('''CREATE TABLE IF NOT EXISTS history_drawings(
            project_id TEXT PRIMARY KEY REFERENCES history_projects(id) ON DELETE CASCADE,
            sha256 TEXT NOT NULL REFERENCES history_pdf_assets(sha256))''')
        db.execute("CREATE INDEX IF NOT EXISTS history_drawings_sha256 ON history_drawings(sha256)")
        db.execute('''CREATE TABLE IF NOT EXISTS history_obsolete_caches(
            project_id TEXT NOT NULL, drawing_name TEXT NOT NULL,
            PRIMARY KEY(project_id,drawing_name))''')
        if legacy:
            for row in db.execute('''SELECT d.*,p.drawing_name FROM history_drawings_legacy d
                    JOIN history_projects p ON p.id=d.project_id ORDER BY d.project_id'''):
                if hashlib.sha256(row["content"]).hexdigest() != row["sha256"]:
                    raise ValueError("Project integrity verification failed")
                db.execute("INSERT OR IGNORE INTO history_pdf_assets VALUES(?,?,?,?)",
                           (row["sha256"], row["content"], row["project_id"], row["drawing_name"]))
                db.execute("INSERT INTO history_drawings VALUES(?,?)", (row["project_id"], row["sha256"]))
                db.execute("INSERT INTO history_obsolete_caches VALUES(?,?)",
                           (row["project_id"], row["drawing_name"]))
            db.execute("DROP TABLE history_drawings_legacy")
        return legacy

    def _clean_legacy_caches(self):
        # Serialize cleanup with create/load/delete across windows. Failed
        # unlinks (e.g. a PDF open in another window) are retried on next open.
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            keep = {self._drawing_path(row["cache_project_id"], row["drawing_name"])
                    for row in db.execute("SELECT cache_project_id,drawing_name FROM history_pdf_assets")}
            self._clean_obsolete_caches(db, keep)

    def _clean_obsolete_caches(self, db, keep):
        for row in db.execute("SELECT * FROM history_obsolete_caches").fetchall():
            paths = (self._drawing_path(row["project_id"], row["drawing_name"]),
                     self.directory / f"{row['project_id']}.pdf")
            for path in paths:
                if path not in keep:
                    self._remove_cache(path)
            if all(path in keep or not path.exists() for path in paths):
                db.execute("DELETE FROM history_obsolete_caches WHERE project_id=? AND drawing_name=?",
                           (row["project_id"], row["drawing_name"]))

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.directory / "history.sqlite3", timeout=self._config.db_timeout_seconds)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA synchronous=FULL")
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def _pack(payload):
        raw = payload if isinstance(payload, bytes) else serialize_history_payload(payload)
        data = zlib.compress(raw)
        return data, hashlib.sha256(data).hexdigest()

    def create(self, drawing, payload):
        path = Path(drawing)
        content = path.read_bytes()
        if not content:
            raise ValueError("Drawing is empty")
        pdf_digest = hashlib.sha256(content).hexdigest()
        data, digest = self._pack(payload)
        now = datetime.now().isoformat(timespec="microseconds")
        day = now[:10].replace("-", "")
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("INSERT INTO history_sequence VALUES (?,1) ON CONFLICT(day) DO UPDATE SET value=value+1", (day,))
            seq = db.execute("SELECT value FROM history_sequence WHERE day=?", (day,)).fetchone()[0]
            project_id = f"{day}{seq:03d}"
            db.execute("INSERT INTO history_projects(id,created_at,updated_at,drawing_name,status,snapshot,snapshot_sha256) VALUES(?,?,?,?,?,?,?)",
                       (project_id, now, now, path.name, "Agent1", data, digest))
            db.execute("INSERT OR IGNORE INTO history_pdf_assets VALUES(?,?,?,?)",
                       (pdf_digest, content, project_id, path.name))
            db.execute("INSERT INTO history_drawings VALUES(?,?)", (project_id, pdf_digest))
        return project_id

    def save(self, project_id, payload, status):
        data, digest = self._pack(payload)
        with self._db() as db:
            cursor = db.execute("UPDATE history_projects SET snapshot=?,snapshot_sha256=?,status=?,updated_at=? WHERE id=?",
                                (data, digest, status, datetime.now().isoformat(timespec="microseconds"), project_id))
            if cursor.rowcount != 1:
                raise KeyError(project_id)

    def list(self, search=""):
        with self._db() as db:
            return [dict(row) for row in db.execute(
                "SELECT id,created_at,updated_at,drawing_name,status FROM history_projects WHERE instr(lower(drawing_name),lower(?))>0 ORDER BY created_at DESC,id DESC", (search,))]

    def load(self, project_id):
        with self._db() as db:
            # Keep cache publication and last-reference deletion ordered across
            # independent stores/processes, not just threads in this window.
            db.execute("BEGIN IMMEDIATE")
            row = db.execute('''SELECT p.*,a.content,a.sha256,a.cache_project_id,
                    a.drawing_name AS cache_drawing_name FROM history_projects p
                    JOIN history_drawings d ON p.id=d.project_id
                    JOIN history_pdf_assets a ON a.sha256=d.sha256 WHERE p.id=?''', (project_id,)).fetchone()
            if row is None:
                raise ValueError("Project or drawing is missing")
            if row["schema_version"] != 1:
                raise ValueError("Unsupported history schema version")
            if hashlib.sha256(row["snapshot"]).hexdigest() != row["snapshot_sha256"] or hashlib.sha256(row["content"]).hexdigest() != row["sha256"]:
                raise ValueError("Project integrity verification failed")
            payload = json.loads(zlib.decompress(row["snapshot"]))
            target = self._drawing_path(row["cache_project_id"], row["cache_drawing_name"])
            self._materialize_cache(target, row)
            self._remove_cache(self.directory / f"{project_id}.pdf")
        return payload, target

    def _materialize_cache(self, target, row):
        if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest() != row["sha256"]:
            import tempfile
            with tempfile.NamedTemporaryFile(dir=self.directory, suffix=".pdf.tmp", delete=False) as temporary:
                temporary.write(row["content"])
                temporary.flush()
                os.fsync(temporary.fileno())
                temporary_path = Path(temporary.name)
            try:
                temporary_path.replace(target)
            finally:
                temporary_path.unlink(missing_ok=True)

    def delete(self, project_id):
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute('''SELECT a.sha256,a.cache_project_id,a.drawing_name FROM history_pdf_assets a
                JOIN history_drawings d ON a.sha256=d.sha256 WHERE d.project_id=?''', (project_id,)).fetchone()
            db.execute("DELETE FROM history_projects WHERE id=?", (project_id,))
            if row is not None and not db.execute(
                    "SELECT 1 FROM history_drawings WHERE sha256=?", (row["sha256"],)).fetchone():
                db.execute("DELETE FROM history_pdf_assets WHERE sha256=?", (row["sha256"],))
                db.execute("INSERT OR IGNORE INTO history_obsolete_caches VALUES(?,?)",
                           (row["cache_project_id"], row["drawing_name"]))
            keep = {self._drawing_path(asset["cache_project_id"], asset["drawing_name"])
                    for asset in db.execute("SELECT cache_project_id,drawing_name FROM history_pdf_assets")}
            self._clean_obsolete_caches(db, keep)
            if project_id.isascii() and project_id.isdigit():
                self._remove_cache(self.directory / f"{project_id}.pdf")
