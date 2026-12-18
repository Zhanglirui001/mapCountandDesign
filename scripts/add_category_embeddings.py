"""Add one PNG reference category using Agent1's preprocessing and model.

All responses are saved before the transactional database import, so a failed
request never leaves a partial category. Existing categories are never replaced.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sqlite3

import numpy as np
from PIL import Image

from count_and_design.application.config import EmbeddingConfig, RenderConfig, load_configuration
from count_and_design.application.ai.embedding import EmbeddingClient
from count_and_design.application.ai_statistics.pdf_rendering import _classification_canvas
from count_and_design.application.ai_statistics.vector_store import CategoryVectorStore, vector_blob


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--project-type", choices=("REVAMP", "EVS"), required=True)
    parser.add_argument("--source-type", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    load_configuration()
    config = EmbeddingConfig.from_env()
    render = RenderConfig.from_env()
    category = f"{args.project_type}+{args.source_type}"
    # Opening read-only also prevents accidentally creating the wrong database.
    with sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        if db.execute("SELECT 1 FROM categories WHERE name = ?", (category,)).fetchone():
            raise ValueError(f"Category already exists: {category}")
        dimensions = {row[0] for row in db.execute("SELECT DISTINCT dimensions FROM categories")}
    paths = sorted(p for p in args.images.iterdir() if p.is_file() and p.suffix.lower() == ".png")
    if not paths:
        raise ValueError("No PNG references found")
    client = EmbeddingClient(config)
    images, sizes, models = {}, {}, set()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    prepared_dir = args.report.parent / (args.report.stem + "-images")
    prepared_dir.mkdir(exist_ok=True)
    for path in paths:
        source = path.read_bytes()
        with Image.open(BytesIO(source)) as image:
            sizes[path.name] = list(image.size)
            canvas = _classification_canvas(image.convert("RGB"), render.render_classification_width)
        with canvas:
            output = BytesIO()
            canvas.save(output, format="PNG")
            png = output.getvalue()
        (prepared_dir / path.name).write_bytes(png)
        result = client.embed_image(png, prompt="", mime_type="image/png")
        _, dimension = vector_blob(result.embedding)
        if dimensions and dimensions != {dimension}:
            raise ValueError(f"Reference dimension {dimension} does not match database {dimensions}")
        models.add(result.model or client.resolve_model())
        images[path.name] = {"embedding": result.embedding, "hash": sha256(source).hexdigest(),
                             "input_hash": sha256(png).hexdigest()}
        print(f"Embedded {path.name}: {dimension} dimensions", flush=True)
        # Checkpoint each successful request without changing the library.
        args.report.write_text(json.dumps({"category": category, "images": images}), encoding="utf-8")
    if len(models) != 1:
        raise ValueError(f"Reference samples used different models: {models}")
    model = models.pop()
    metadata = {
        "model": model, "user_prompt": "", "system_prompt": config.system_prompt,
        "preprocessing": "Agent1 classification canvas: RGB, aspect-preserving LANCZOS, centered white padding",
        "canvas_size": [render.render_classification_width, render.render_classification_height],
        "image_sizes": sizes, "hash_algorithm": "sha256", "hash_input": "original PNG bytes",
        "input_hashes": {name: item["input_hash"] for name, item in images.items()},
        "continue_final_message": True, "add_special_tokens": True,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    entry = {"images": images, "average_embedding": np.mean(
        [item["embedding"] for item in images.values()], axis=0).tolist(),
        "embedding_provider": f"internal:{model}"}
    args.report.write_text(json.dumps({"category": category, "entry": entry, "metadata": metadata}), encoding="utf-8")
    CategoryVectorStore(args.database).import_category(
        args.project_type, args.source_type, entry,
        source_path=str(args.images.resolve()), metadata=metadata)
    print(f"Imported {category}: {len(images)} samples", flush=True)


if __name__ == "__main__":
    main()
