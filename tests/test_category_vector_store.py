from __future__ import annotations

import json
import sqlite3

import numpy as np
import pytest

from count_and_design.application.ai_statistics.category_vectors import (
    CategoryVectorError,
    category_index_for_eor,
    bundled_category_vector_dir,
    load_category_index,
    match_drawing_page,
)
from count_and_design.application.ai_statistics.models import DrawingPageType
from count_and_design.application.ai_statistics.vector_store import CategoryVectorStore

pytestmark = pytest.mark.unit


@pytest.fixture
def store(tmp_path):
    store = CategoryVectorStore(tmp_path / "references.sqlite")
    store.initialize()
    store.import_category("REVAMP", "array_layout", {
        "average_embedding": [1.0, 0.0],
        "images": {"one.png": {"hash": "abc", "embedding": [1.0, 0.0]}},
    }, source_path="revamp.json")
    store.import_category("EVS", "ARRAY LAYOUT", {
        "average_embedding": [0.0, 1.0],
        "images": {"two.png": {"hash": "def", "embedding": [0.0, 1.0]}},
        "embedding_provider": "test-provider",
    }, source_path="evs/hash_map.json")
    return store


def test_project_namespaces_and_page_mapping(store):
    library = load_category_index(store.path)
    assert set(library) == {"REVAMP+array_layout", "EVS+ARRAY LAYOUT"}
    for vector, name in [([1, 0], "REVAMP+array_layout"), ([0, 1], "EVS+ARRAY LAYOUT")]:
        match = match_drawing_page(vector, library, min_score=0.675)
        assert match.category == name
        assert match.page_type == DrawingPageType.ARRAY_LAYOUT.value
    with store.connection() as db:
        assert db.execute("SELECT image_hash FROM samples ORDER BY id").fetchall() == [
            ("abc",), ("def",)]


def test_edits_recompute_average_and_empty_categories_are_skipped(store):
    store.upsert_sample("REVAMP+array_layout", "second.png", [0.0, 1.0])
    library = load_category_index(store.path)
    assert library["REVAMP+array_layout"].sample_count == 2
    np.testing.assert_allclose(library["REVAMP+array_layout"].average,
                               np.array([1, 1]) / np.sqrt(2))
    store.upsert_sample("REVAMP+array_layout", "second.png", [1.0, 1.0])
    assert load_category_index(store.path)["REVAMP+array_layout"].sample_count == 2
    store.delete_sample("REVAMP+array_layout", "second.png")
    np.testing.assert_array_equal(load_category_index(store.path)["REVAMP+array_layout"].average,
                                   [1, 0])
    store.delete_sample("REVAMP+array_layout", "one.png")
    assert set(load_category_index(store.path)) == {"EVS+ARRAY LAYOUT"}
    store.delete_category("EVS+ARRAY LAYOUT")
    with store.connection() as db:
        assert db.execute("SELECT count(*) FROM samples").fetchone()[0] == 0


@pytest.mark.parametrize("vector", [[1, 2, 3], [0, 0], [float("nan"), 1]])
def test_invalid_edit_does_not_change_existing_sample(store, vector):
    with pytest.raises(ValueError):
        store.upsert_sample("REVAMP+array_layout", "one.png", vector)
    np.testing.assert_array_equal(load_category_index(store.path)["REVAMP+array_layout"].samples,
                                   [[1, 0]])


def test_import_rolls_back_category_and_samples_on_invalid_vector(store):
    with pytest.raises(ValueError):
        store.import_category("EVS", "bad", {
            "average_embedding": [1, 0],
            "images": {"valid": {"embedding": [1, 0]}, "bad": {"embedding": [1]}},
        }, source_path="bad.json")
    with store.connection() as db:
        assert db.execute("SELECT count(*) FROM categories").fetchone()[0] == 2
        assert db.execute("SELECT count(*) FROM samples").fetchone()[0] == 2


def test_missing_database_is_not_created(tmp_path):
    path = tmp_path / "missing.sqlite"
    with pytest.raises(CategoryVectorError):
        load_category_index(path)
    assert not path.exists()


def test_packaged_database_integrity_and_provenance():
    path = bundled_category_vector_dir() / "category_index.sqlite"
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        assert db.execute("SELECT DISTINCT dimensions, dtype FROM categories").fetchall() == [
            (2048, "float64-le")]
        rows = db.execute("SELECT project_type, embedding_provider, metadata_json FROM categories "
                          "WHERE source_type NOT IN ('summary table', 'typical_dc_wiring', "
                          "'nec_cable_sizing', 'tmeic_inverter_enlarged_plan_view', 'typical_series_stringing')").fetchall()
        for project, provider, metadata in rows:
            if project != "EVS":
                continue
            assert provider in {"internal:./models/Qwen3-VL-Embedding-2B|rs1080", "internal:./models/Qwen3-VL-Embedding-2B"}
            if provider.endswith("Embedding-2B"):
                source = json.loads(metadata)
                assert source["user_prompt"] == ""
                assert source["system_prompt"] == "Represent the user's input."
                assert source["preprocessing"] == "source PNG bytes unchanged"
                assert source["image_sizes"]
                assert all(size == [1080, 720] for size in source["image_sizes"].values())
        assert all(provider is None for project, provider, _ in rows if project == "REVAMP")
        assert all(isinstance(json.loads(metadata), dict) for _, _, metadata in rows)

    library = load_category_index(path)
    assert len(library) == 91
    assert sum(category.sample_count for category in library.values()) == 2537
    assert library["REVAMP+array_layout"].sample_count == 19
    assert library["REVAMP+overall_site_layout"].sample_count == 2
    assert library["EVS+ARRAY LAYOUT"].sample_count == 702
    assert library["REVAMP+summary table"].sample_count == 4
    assert library["EVS+DC SUMMARY"].sample_count == 1
    assert library["EVS+MV FEEDER CROSSING TABLE"].sample_count == 1
    for category in library.values():
        assert category.average.shape == (2048,)
        assert category.samples.shape[1] == 2048
        np.testing.assert_allclose(np.linalg.norm(category.average), 1.0)
        np.testing.assert_allclose(np.linalg.norm(category.samples, axis=1), 1.0)


def test_uploaded_eor_limits_matching_to_its_reference_namespace(store):
    library = load_category_index(store.path)
    # This query is an exact EVS match. Revamp selection must exclude that class.
    revamp = category_index_for_eor(library, "Revamp")
    evs = category_index_for_eor(library, "EVS")
    assert match_drawing_page([0, 1], revamp, min_score=0.5).is_unknown
    assert match_drawing_page([0, 1], evs, min_score=0.5).category == "EVS+ARRAY LAYOUT"
    with pytest.raises(CategoryVectorError):
        category_index_for_eor(revamp, "EVS")


@pytest.mark.parametrize("project, source_type", [
    ("REVAMP", "single_line_dc"), ("EVS", "DC SINGLE LINE DIAGRAM"),
    ("REVAMP", "typical_dc_wiring"),  # Older external reference libraries.
])
def test_dc_wiring_source_types_map_to_dedicated_page_type(store, project, source_type):
    store.import_category(project, source_type, {
        "average_embedding": [1.0, 1.0],
        "images": {"wiring.png": {"embedding": [1.0, 1.0]}},
    }, source_path="p5")
    library = load_category_index(store.path)
    selected = category_index_for_eor(library, project)
    match = match_drawing_page([1.0, 1.0], selected, min_score=0.675)
    assert match.category == f"{project}+{source_type}"
    assert match.page_type == DrawingPageType.TYPICAL_DC_WIRING.value
    other = category_index_for_eor(library, "EVS" if project == "REVAMP" else "REVAMP")
    assert match.category not in other
    assert match_drawing_page([1.0, 1.0], other, min_score=0.675).page_type != match.page_type


def test_packaged_typical_dc_wiring_vectors_and_provenance():
    path = bundled_category_vector_dir() / "category_index.sqlite"
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        category_id, page_type, average, metadata = db.execute(
            "SELECT id, page_type, average_embedding, metadata_json FROM categories "
            "WHERE name = 'REVAMP+single_line_dc'").fetchone()
        rows = db.execute("SELECT embedding, image_hash FROM samples WHERE category_id = ? ORDER BY id",
                          (category_id,)).fetchall()
        assert len(rows) == 7
        assert all(image_hash for _, image_hash in rows[:2])
        assert all(len(image_hash) == 64 for _, image_hash in rows[2:])
        expected = np.mean([np.frombuffer(blob, dtype="<f8") for blob, _ in rows], axis=0)
        np.testing.assert_array_equal(np.frombuffer(average, dtype="<f8"), expected)
        assert page_type == DrawingPageType.TYPICAL_DC_WIRING.value
        merged_source, = json.loads(metadata)["merged_sources"]
        assert merged_source["name"] == "REVAMP+typical_dc_wiring"
        assert len(merged_source["sample_names"]) == 5
        provenance = merged_source["metadata"]
        assert provenance["user_prompt"] == ""
        assert provenance["canvas_size"] == [1080, 720]
        assert len(provenance["input_hashes"]) == 5
        assert db.execute("SELECT name FROM categories WHERE project_type = 'EVS' "
                          "AND page_type = ?", (page_type,)).fetchall() == [("EVS+DC SINGLE LINE DIAGRAM",)]
        assert db.execute("SELECT 1 FROM categories WHERE name = 'REVAMP+typical_dc_wiring'").fetchone() is None
    library = category_index_for_eor(load_category_index(path), "REVAMP")
    match = match_drawing_page(expected, library, min_score=0.675)
    assert match.category == "REVAMP+single_line_dc"
    assert match.page_type == DrawingPageType.TYPICAL_DC_WIRING.value


def test_packaged_evs_dc_single_line_maps_to_typical_dc_wiring():
    library = category_index_for_eor(load_category_index(), "EVS")
    category = library["EVS+DC SINGLE LINE DIAGRAM"]
    assert category.sample_count == 22
    match = match_drawing_page(category.average, library, min_score=0.675)
    assert match.category == category.name
    assert match.page_type == DrawingPageType.TYPICAL_DC_WIRING.value


def test_packaged_evs_chautauqua_refresh_keeps_sample_identity_and_provenance():
    path = bundled_category_vector_dir() / "category_index.sqlite"
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        category_id, average, metadata = db.execute(
            "SELECT id,average_embedding,metadata_json FROM categories WHERE name='EVS+DC SINGLE LINE DIAGRAM'"
        ).fetchone()
        updates = json.loads(metadata)["reference_updates"]
        update = next(item for item in reversed(updates)
                      if item["image_name"] == "Moss - Chautauqua 05 IFC 06072022_p33.png")
        sample_id, image_hash, vector = db.execute(
            "SELECT id,image_hash,embedding FROM samples WHERE category_id=? AND image_name=?",
            (category_id, update["image_name"])).fetchone()
        assert sample_id == update["sample_id"]
        assert image_hash == update["input"]["source_sha256"]
        assert len(image_hash) == 64
        assert update["input"]["source_size"] == [9000, 6000]
        assert update["input"]["canvas_size"] == [1080, 720]
        assert update["user_prompt"] == ""
        assert update["model"] == "./models/Qwen3-VL-Embedding-2B"
        assert len(update["previous"]["embedding_sha256"]) == 64
        assert len(update["previous"]["category_average_sha256"]) == 64
        assert update["previous"]["image_hash"] != image_hash
        samples = db.execute("SELECT embedding FROM samples WHERE category_id=? ORDER BY id",
                             (category_id,)).fetchall()
        assert len(samples) == 22
        np.testing.assert_array_equal(np.frombuffer(average, dtype="<f8"),
            np.mean([np.frombuffer(row[0], dtype="<f8") for row in samples], axis=0))
    library = category_index_for_eor(load_category_index(path), "EVS")
    match = match_drawing_page(np.frombuffer(vector, dtype="<f8"), library, min_score=.675)
    assert match.category == "EVS+DC SINGLE LINE DIAGRAM"
    assert match.page_type == DrawingPageType.TYPICAL_DC_WIRING.value


@pytest.mark.parametrize("source_type,count", [
    ("nec_cable_sizing", 3), ("tmeic_inverter_enlarged_plan_view", 1), ("typical_series_stringing", 2),
])
def test_packaged_revamp_dc_confusers_are_other_and_preserve_provenance(source_type, count):
    path = bundled_category_vector_dir() / "category_index.sqlite"
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        category_id, page_type, average, provider, metadata = db.execute(
            "SELECT id,page_type,average_embedding,embedding_provider,metadata_json FROM categories "
            "WHERE name = ?", (f"REVAMP+{source_type}",)).fetchone()
        rows = db.execute("SELECT image_name,image_hash,embedding FROM samples WHERE category_id=? ORDER BY id",
                          (category_id,)).fetchall()
        assert len(rows) == count
        assert page_type == DrawingPageType.OTHER.value
        assert provider == "internal:./models/Qwen3-VL-Embedding-2B"
        assert all(len(image_hash) == 64 for _, image_hash, _ in rows)
        np.testing.assert_array_equal(np.frombuffer(average, dtype="<f8"), np.mean(
            [np.frombuffer(blob, dtype="<f8") for _, _, blob in rows], axis=0))
        provenance = json.loads(metadata)
        assert provenance["user_prompt"] == ""
        assert provenance["canvas_size"] == [1080, 720]
        assert set(provenance["input_hashes"]) == {name for name, _, _ in rows}
        assert all(size == [9000, 6000] for size in provenance["image_sizes"].values())
    library = category_index_for_eor(load_category_index(path), "REVAMP")
    for _, _, blob in rows:
        match = match_drawing_page(np.frombuffer(blob, dtype="<f8"), library, min_score=.675)
        assert match.category == f"REVAMP+{source_type}"
        assert match.page_type == DrawingPageType.OTHER.value
    assert f"REVAMP+{source_type}" not in category_index_for_eor(load_category_index(path), "EVS")


@pytest.mark.parametrize("project, source_type", [
    ("EVS", "DC COLLECTION SYSTEM SUMMARY"), ("REVAMP", "summary table")])
def test_summary_categories_import_as_overall_layout(store, project, source_type):
    store.import_category(project, source_type, {
        "average_embedding": [1.0, 1.0],
        "images": {"summary.png": {"embedding": [1.0, 1.0]}},
    }, source_path="summary")
    library = load_category_index(store.path)
    match = match_drawing_page([1.0, 1.0], library, min_score=0.675)
    assert match.category == f"{project}+{source_type}"
    assert match.page_type == DrawingPageType.OVERALL_LAYOUT.value


def test_packaged_summary_vectors_and_mapping():
    path = bundled_category_vector_dir() / "category_index.sqlite"
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        category_id, page_type, average, provider, metadata = db.execute(
            "SELECT id, page_type, average_embedding, embedding_provider, metadata_json "
            "FROM categories WHERE name = 'REVAMP+summary table'").fetchone()
        rows = db.execute("SELECT embedding, image_hash FROM samples WHERE category_id = ? ORDER BY id",
                          (category_id,)).fetchall()
        assert len(rows) == 4
        assert all(len(image_hash) == 64 for _, image_hash in rows)
        expected = np.mean([np.frombuffer(blob, dtype="<f8") for blob, _ in rows], axis=0)
        np.testing.assert_array_equal(np.frombuffer(average, dtype="<f8"), expected)
        assert page_type == DrawingPageType.OVERALL_LAYOUT.value
        assert provider == "internal:./models/Qwen3-VL-Embedding-2B"
        assert json.loads(metadata)["user_prompt"] == ""
        assert db.execute("SELECT page_type FROM categories WHERE "
                          "source_type = 'DC COLLECTION SYSTEM SUMMARY'").fetchone() == (page_type,)
    library = load_category_index(path)
    match = match_drawing_page(expected, library, min_score=0.675)
    assert match.category == "REVAMP+summary table"
    assert match.page_type == DrawingPageType.OVERALL_LAYOUT.value
