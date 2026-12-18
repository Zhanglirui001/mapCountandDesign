"""DC wiring consolidation preserves samples, provenance and rollback safety."""
import importlib.util
import json
from pathlib import Path
import sqlite3

import numpy as np
import pytest

from count_and_design.application.ai_statistics.vector_store import CategoryVectorStore

_SPEC = importlib.util.spec_from_file_location(
    "merge_dc_wiring_references", Path(__file__).resolve().parents[1] / "scripts/merge_dc_wiring_references.py")
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
merge_dc_wiring_references = _MODULE.merge_dc_wiring_references

pytestmark = pytest.mark.unit


def _database(tmp_path, *, donor_name="extra.png", donor_vector=(0.8, 0.2)):
    path = tmp_path / "references.sqlite"
    store = CategoryVectorStore(path)
    store.initialize()
    for project, name, image, vector, provider in (
        ("REVAMP", "single_line_dc", "original.png", [1, 0], None),
        ("REVAMP", "typical_dc_wiring", donor_name, donor_vector, "test-model"),
        ("EVS", "DC SINGLE LINE DIAGRAM", "evs.png", [0, 1], "evs-model"),
    ):
        store.import_category(project, name, {
            "average_embedding": vector, "embedding_provider": provider,
            "images": {image: {"embedding": vector, "hash": image}},
        }, source_path=name, metadata={"origin": name})
    with store.connection() as db:
        db.execute("UPDATE categories SET page_type = 'Other' WHERE source_type != 'typical_dc_wiring'")
    return path


def _rows(path, table):
    with sqlite3.connect(path) as db:
        return db.execute(f"SELECT * FROM {table} ORDER BY id").fetchall()


def test_merge_keeps_every_sample_and_source_record_and_can_be_replayed(tmp_path):
    path = _database(tmp_path)
    before = _rows(path, "samples")
    original_categories = _rows(path, "categories")
    backup = tmp_path / "before.sqlite"
    merge_dc_wiring_references(path, backup)
    assert _rows(backup, "categories") == original_categories
    assert _rows(backup, "samples") == before
    after = _rows(path, "samples")
    assert [(r[0], *r[2:]) for r in after] == [(r[0], *r[2:]) for r in before]
    assert [r[1] for r in after] == [1, 1, 3]
    with sqlite3.connect(path) as db:
        rows = db.execute("SELECT name,page_type FROM categories ORDER BY id").fetchall()
        assert rows == [("REVAMP+single_line_dc", "Typical DC Wiring"),
                        ("EVS+DC SINGLE LINE DIAGRAM", "Typical DC Wiring")]
        average, provider, source, metadata = db.execute(
            "SELECT average_embedding,embedding_provider,source_path,metadata_json FROM categories WHERE id=1").fetchone()
        np.testing.assert_array_equal(np.frombuffer(average, dtype="<f8"), [0.9, 0.1])
        assert provider is None
        assert source == "single_line_dc"
        provenance = json.loads(metadata)
        assert provenance["origin"] == "single_line_dc"
        assert provenance["pre_merge_average_embedding"] == [1, 0]
        donor, = provenance["merged_sources"]
        assert donor["metadata"] == {"origin": "typical_dc_wiring"}
        assert donor["embedding_provider"] == "test-model"
        assert donor["sample_names"] == ["extra.png"]
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
    merged_categories = _rows(path, "categories")
    merge_dc_wiring_references(path, tmp_path / "again.sqlite")
    assert _rows(path, "categories") == merged_categories
    assert _rows(path, "samples") == after


@pytest.mark.parametrize("options", [{"donor_name": "original.png"}, {"donor_vector": (1, 2, 3)}])
def test_unsafe_merge_rolls_back_without_changing_original_data(tmp_path, options):
    path = _database(tmp_path, **options)
    categories, samples = _rows(path, "categories"), _rows(path, "samples")
    with pytest.raises(ValueError):
        merge_dc_wiring_references(path, tmp_path / "before.sqlite")
    assert _rows(path, "categories") == categories
    assert _rows(path, "samples") == samples
