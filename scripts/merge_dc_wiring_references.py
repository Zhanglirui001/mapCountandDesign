"""Consolidate the duplicate REVAMP DC wiring reference class, without inference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3

import numpy as np

from count_and_design.application.ai_statistics.models import DrawingPageType
from count_and_design.application.ai_statistics.vector_store import CategoryVectorStore


def merge_dc_wiring_references(database: Path, backup: Path) -> None:
    if database.resolve() == backup.resolve() or backup.exists():
        raise ValueError("Supply a new backup path distinct from the database")
    if not database.is_file():
        raise FileNotFoundError(database)
    backup.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as source:
        with sqlite3.connect(backup) as target:
            source.backup(target)
    store = CategoryVectorStore(database)
    with store.connection() as db:
        db.row_factory = sqlite3.Row
        categories = {row["name"]: row for row in db.execute("SELECT * FROM categories")}
        canonical = categories["REVAMP+single_line_dc"]
        donor = categories.get("REVAMP+typical_dc_wiring")
        evs = categories["EVS+DC SINGLE LINE DIAGRAM"]
        sample_count = db.execute("SELECT count(*) FROM samples").fetchone()[0]
        if donor is not None:
            if (canonical["dimensions"], canonical["dtype"]) != (donor["dimensions"], donor["dtype"]):
                raise ValueError("Cannot merge incompatible vector formats")
            original_names = {r[0] for r in db.execute(
                "SELECT image_name FROM samples WHERE category_id = ?", (canonical["id"],))}
            donor_names = [r[0] for r in db.execute(
                "SELECT image_name FROM samples WHERE category_id = ? ORDER BY id", (donor["id"],))]
            if original_names.intersection(donor_names):
                raise ValueError("Duplicate image names require explicit review; no samples were merged")
            metadata = json.loads(canonical["metadata_json"])
            metadata["pre_merge_average_embedding"] = np.frombuffer(
                canonical["average_embedding"], dtype="<f8").tolist()
            metadata.setdefault("merged_sources", []).append({
                "name": donor["name"], "source_type": donor["source_type"],
                "embedding_provider": donor["embedding_provider"], "source_path": donor["source_path"],
                "metadata": json.loads(donor["metadata_json"]), "sample_names": donor_names,
                "average_embedding": np.frombuffer(donor["average_embedding"], dtype="<f8").tolist(),
            })
            db.execute("UPDATE samples SET category_id = ? WHERE category_id = ?",
                       (canonical["id"], donor["id"]))
            store._refresh_average(db, canonical["id"])
            db.execute("UPDATE categories SET metadata_json = ? WHERE id = ?",
                       (json.dumps(metadata, ensure_ascii=False), canonical["id"]))
            db.execute("DELETE FROM categories WHERE id = ?", (donor["id"],))
        db.execute("UPDATE categories SET page_type = ? WHERE id IN (?, ?)",
                   (DrawingPageType.TYPICAL_DC_WIRING.value, canonical["id"], evs["id"]))
        if db.execute("SELECT count(*) FROM samples").fetchone()[0] != sample_count:
            raise ValueError("Sample count changed unexpectedly")
        if db.execute("PRAGMA foreign_key_check").fetchall():
            raise ValueError("Reference database foreign key check failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--backup", type=Path, required=True)
    args = parser.parse_args()
    merge_dc_wiring_references(args.database, args.backup)
    print("Consolidated REVAMP references and mapped REVAMP/EVS DC single-line categories to Typical DC Wiring")


if __name__ == "__main__":
    main()
