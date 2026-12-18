"""LYNX evidence and review snapshots without embedding region image copies."""

from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256

from ..product_type import node_product_type


def evidence_debug_dict(evidence):
    return {
        "coordinates": "original_page_pixels",
        "index_convention": "zero_based_regions_and_cab_segments",
        "image_width": evidence.image_width,
        "image_height": evidence.image_height,
        "cluster_regions": [asdict(box) for box in evidence.cluster_regions],
        "boxes": [
            {
                "id": box.box_id,
                "bbox": asdict(box.bbox),
                "label": box.label,
                "label_bbox": asdict(box.label_bbox) if box.label_bbox else None,
                "confidence": box.confidence,
            }
            for box in evidence.boxes
        ],
        "cab_segments": [[segment.start, segment.end] for segment in evidence.cab_segments],
        "scale": _scale_debug_dict(evidence.scale) if evidence.scale else None,
        "scale_region": (
            asdict(evidence.scale_region) if evidence.scale_region else None
        ),
        "diagnostics": [asdict(item) for item in evidence.diagnostics],
        "provider": evidence.debug,
    }


def _scale_debug_dict(scale):
    """Keep provenance fields; add the design's three values when a PPI exists.

    A bare PNG has no physical page size, so ``feet_per_inch`` cannot be
    derived. The debug export stays usable and states that explicitly; the
    final Agent4 export raises instead of inventing a PPI.
    """

    data = scale.to_dict()
    if scale.pixels_per_inch is None:
        data["feet_per_inch"] = None
        data["feet_per_inch_error"] = (
            f"Page {scale.page_number} has no PDF page size; "
            "feet per inch cannot be derived without a page PPI."
        )
        return data
    data.update(scale.to_scale_dict())
    return data


def lynx_result_debug_dict(page, invs, scale, captured):
    """Keep original processing separate from the current, possibly edited tree."""
    captured = captured if isinstance(captured, dict) else {}
    inputs = captured.get("input") or {}
    segments = [[list(s.start), list(s.end)] for s in page.cab_segments]
    original_segments = [[list(a), list(b)] for a, b in inputs.get("cab_segments", ())]
    current = {
        "inv_names": [inv.name for inv in invs],
        "scale": _scale_debug_dict(scale) if scale else None,
        "clusters": [
            {
                "id": cluster.recognition_id,
                "name": cluster.name,
                "bbox": asdict(cluster.source.bbox) if cluster.source.bbox else None,
                "source": cluster.source.source,
                "box_ids": [box.recognition_id for box in cluster.boxes],
            }
            for inv in invs for cluster in inv.clusters
        ],
        "boxes": [
            {
                "id": box.recognition_id,
                "cluster_id": cluster.recognition_id,
                "name": box.name,
                "bbox": asdict(box.source.bbox) if box.source.bbox else None,
                "label": box.label,
                "label_bbox": asdict(box.label_bbox) if box.label_bbox else None,
                "confidence": box.source.confidence,
                "manual": box.manual,
            }
            for inv in invs for cluster in inv.clusters for box in cluster.boxes
        ],
        "nodes": [
            {
                "id": node.recognition_id,
                "name": node.name,
                "bbox": asdict(node.source.bbox) if node.source.bbox else None,
                "associated_box_id": node.associated_box_id,
                "cab_status": node.cab_status,
                "cab_path": node.cab_path,
                "cab_internal_path": node.cab_internal_path,
                "total_cab_length": node.total_cab_length,
                "total_horizontal_cab_length": node.total_horizontal_cab_length,
                "total_vertical_cab_length": node.total_vertical_cab_length,
                "special_row": node.special_row,
                "rows_crossed": node.rows_crossed,
                "panel_orientation": node.panel_orientation,
                "offset_snap_step_strings": node.offset_snap_step_strings,
                "manual_fields": node.manual_fields,
                "product_type": node_product_type(node.rows) or node.product_type,
                "issues": node.issues,
                "rows": [
                    {
                        "id": row.recognition_id,
                        "name": row.name,
                        "bbox": asdict(row.source.bbox) if row.source.bbox else None,
                        "direction": row.direction,
                        "issues": row.issues,
                        "racking_entries": [asdict(entry) for entry in row.racking_entries],
                    }
                    for row in node.rows
                ],
            }
            for inv in invs for node in inv.nodes
        ],
        "trackers": [
            {"id": item.entity_id, "node_id": item.parent_id,
             "bbox": asdict(item.bbox), "confidence": item.confidence}
            for item in page.detections if item.kind == "Tracker"
        ],
        "issues": [asdict(issue) for issue in page.issues],
    }
    # Most exports share the original CAB geometry. Refer to that one copy;
    # only edits (or older results with no captured input) need another list.
    if "cab_segments" in inputs and segments == original_segments:
        current["cab_segments_ref"] = "input.cab_segments"
    else:
        current["cab_segments"] = segments
    return {
        "capture_status": "recorded" if captured else "not_recorded_in_this_run",
        "processing_applies_to": "original_recognition",
        **captured,
        "current": current,
        "region_images": [
            {
                "id": region.region_id,
                "bbox": asdict(region.bounds),
                "width": region.image_width,
                "height": region.image_height,
                "byte_length": len(region.png_bytes),
                "sha256": sha256(region.png_bytes).hexdigest(),
            }
            for region in page.region_images
        ],
    }
