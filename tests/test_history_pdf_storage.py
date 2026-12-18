"""Content sharing, legacy migration, and ownership of disposable PDF caches."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import sqlite3
import threading

import pytest

from count_and_design.application.project_history import ProjectHistoryStore

pytestmark = pytest.mark.unit


def test_identical_bytes_share_asset_and_cache_but_keep_independent_history(tmp_path):
    store = ProjectHistoryStore(tmp_path / "history")
    first_source = tmp_path / "first.pdf"
    second_source = tmp_path / "renamed.pdf"
    first_source.write_bytes(b"same PDF")
    second_source.write_bytes(first_source.read_bytes())
    first = store.create(first_source, {"execution": 1})
    second = store.create(second_source, {"execution": 2})
    assert first != second
    store.save(first, {"execution": "updated"}, "Agent3")
    payload, cache = store.load(first)
    assert payload == {"execution": "updated"}
    assert store.load(second) == ({"execution": 2}, cache)
    assert {row["drawing_name"] for row in store.list()} == {"first.pdf", "renamed.pdf"}
    with store._db() as db:
        assert db.execute("SELECT count(*) FROM history_pdf_assets").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM history_drawings").fetchone()[0] == 2
    assert list(store.directory.glob("*.pdf")) == [cache]
    store.delete(first)
    assert store.load(second) == ({"execution": 2}, cache)
    assert cache.exists()
    store.delete(second)
    assert not cache.exists()
    with store._db() as db:
        assert db.execute("SELECT count(*) FROM history_pdf_assets").fetchone()[0] == 0
    assert first_source.read_bytes() == second_source.read_bytes() == b"same PDF"


def test_same_name_changed_bytes_are_separate_and_bad_cache_is_repaired(tmp_path):
    store = ProjectHistoryStore(tmp_path / "history")
    source = tmp_path / "drawing.pdf"
    source.write_bytes(b"version 1")
    first = store.create(source, {})
    source.write_bytes(b"version 2")
    second = store.create(source, {})
    first_cache = store.load(first)[1]
    second_cache = store.load(second)[1]
    assert first_cache != second_cache
    first_cache.write_bytes(b"broken")
    assert store.load(first)[1].read_bytes() == b"version 1"
    second_cache.unlink()
    assert store.load(second)[1].read_bytes() == b"version 2"
    store.delete(first)
    assert second_cache.exists()


def legacy_store(directory, corrupt=False):
    directory.mkdir()
    database = directory / "history.sqlite3"
    content = b"legacy PDF" * 10000
    with sqlite3.connect(database) as db:
        db.executescript('''
            CREATE TABLE history_sequence(day TEXT PRIMARY KEY,value INTEGER NOT NULL);
            INSERT INTO history_sequence VALUES('20261112',2);
            CREATE TABLE history_projects(
                id TEXT PRIMARY KEY,created_at TEXT NOT NULL,updated_at TEXT NOT NULL,
                drawing_name TEXT NOT NULL,status TEXT NOT NULL,
                schema_version INTEGER NOT NULL DEFAULT 1,
                snapshot BLOB NOT NULL,snapshot_sha256 TEXT NOT NULL);
            CREATE TABLE history_drawings(
                project_id TEXT PRIMARY KEY REFERENCES history_projects(id) ON DELETE CASCADE,
                content BLOB NOT NULL,sha256 TEXT NOT NULL);
        ''')
        for index in (1, 2):
            project_id = f"2026111200{index}"
            snapshot, digest = ProjectHistoryStore._pack({"execution": index})
            db.execute("INSERT INTO history_projects VALUES(?,?,?,?,?,?,?,?)",
                       (project_id, "2026-11-12", "2026-11-13", f"drawing{index}.pdf",
                        f"Agent{index}", 1, snapshot, digest))
            db.execute("INSERT INTO history_drawings VALUES(?,?,?)",
                       (project_id, b"bad" if corrupt and index == 2 else content,
                        hashlib.sha256(content).hexdigest()))
            (directory / f"{project_id}_drawing{index}.pdf").write_bytes(content)
            (directory / f"{project_id}.pdf").write_bytes(content)
    return database, content


def test_migration_preserves_records_reclaims_space_and_removes_only_owned_caches(tmp_path):
    directory = tmp_path / "history"
    database, content = legacy_store(directory)
    before = database.stat().st_size
    unrelated = directory / "20261112003_user-document.pdf"
    unrelated.write_bytes(b"leave alone")
    store = ProjectHistoryStore(directory)
    first, second = "20261112001", "20261112002"
    assert store.load(first)[0] == {"execution": 1}
    assert store.load(second) == ({"execution": 2}, store.load(first)[1])
    assert store.load(second)[1].read_bytes() == content
    assert [row["status"] for row in store.list()] == ["Agent2", "Agent1"]
    assert all(row["updated_at"] == "2026-11-13" for row in store.list())
    assert database.stat().st_size < before
    assert set(directory.glob("*.pdf")) == {store.load(first)[1], unrelated}
    with store._db() as db:
        assert db.execute("SELECT value FROM history_sequence").fetchone()[0] == 2
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
    reopened = ProjectHistoryStore(directory)
    assert reopened.list() == store.list()
    store.delete(first)
    assert reopened.load(second)[1].read_bytes() == content


def test_corrupt_legacy_pdf_rolls_back_entire_migration(tmp_path):
    database, _ = legacy_store(tmp_path / "history", corrupt=True)
    with pytest.raises(ValueError, match="integrity"):
        ProjectHistoryStore(database.parent)
    with sqlite3.connect(database) as db:
        assert "content" in {row[1] for row in db.execute("PRAGMA table_info(history_drawings)")}
        assert db.execute("SELECT count(*) FROM history_drawings").fetchone()[0] == 2
        assert not db.execute("SELECT name FROM sqlite_master WHERE name='history_pdf_assets'").fetchall()
    assert len(list(database.parent.glob("*.pdf"))) == 4


def test_busy_legacy_and_deleted_cache_cleanup_is_retried(tmp_path, monkeypatch):
    directory = tmp_path / "history"
    legacy_store(directory)
    original_unlink = Path.unlink

    def busy_pdf(path, *args, **kwargs):
        if path.suffix == ".pdf":
            raise PermissionError("PDF held by another window")
        return original_unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", busy_pdf)
        store = ProjectHistoryStore(directory)
        store.delete("20261112001")
        store.delete("20261112002")
        assert list(directory.glob("*.pdf"))
    ProjectHistoryStore(directory)
    assert not list(directory.glob("*.pdf"))


def test_concurrent_stores_deduplicate_imports_and_preserve_surviving_reference(tmp_path):
    source = tmp_path / "drawing.pdf"
    source.write_bytes(b"concurrent PDF")
    directory = tmp_path / "history"
    barrier = threading.Barrier(4)

    def import_drawing(index):
        barrier.wait()
        store = ProjectHistoryStore(directory)
        project_id = store.create(source, {"execution": index})
        return project_id, store.load(project_id)[1]

    with ThreadPoolExecutor(max_workers=4) as executor:
        imports = list(executor.map(import_drawing, range(4)))
    assert len({project_id for project_id, _ in imports}) == 4
    assert len({path for _, path in imports}) == 1
    with ThreadPoolExecutor(max_workers=3) as executor:
        list(executor.map(lambda item: ProjectHistoryStore(directory).delete(item[0]), imports[:3]))
    store = ProjectHistoryStore(directory)
    assert store.load(imports[-1][0])[1].read_bytes() == b"concurrent PDF"
    with store._db() as db:
        assert db.execute("SELECT count(*) FROM history_pdf_assets").fetchone()[0] == 1
