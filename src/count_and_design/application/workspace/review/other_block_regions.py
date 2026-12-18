"""Review unnamed background CBX regions without assuming failed OCR is ownership."""
import re

from ...ai_statistics.element_recognition.node_label import _normalize_name

EXCLUSIONS_KEY = "excluded_other_block_regions_v1"
OTHER_BLOCK_RULE = (
    "An area with no original CBX label and no Box may belong to another block. "
    "Inspect original drawing/block context, then use delete_other_block_region "
    "to remove the region and its Trackers when other-block ownership is established. "
    "Do not reconstruct/reparent such background regions or infer ownership from failed OCR alone."
)


def _inside(inner, outer):
    return (outer.x1 <= (inner.x1 + inner.x2) / 2 <= outer.x2
            and outer.y1 <= (inner.y1 + inner.y2) / 2 <= outer.y2)


def other_block_candidate(node, page):
    """Return a review candidate, never an automatic deletion decision."""
    name = node.name.strip()
    if name and not re.fullmatch(r"Node\s*\d+", name, re.IGNORECASE):
        return None
    if node.has_ocr_string_count or node.ocr_string_count:
        return None
    if any(_normalize_name(row.node) == _normalize_name(name) for row in page.table_rows):
        return None
    # Preserve an actual label even if the displayed business name is still a placeholder.
    texts = [str(node.source.raw.get("ocr_text", ""))]
    texts.extend(str(a.source.raw.get("ocr_text", "")) for a in node.annotations)
    texts.extend(a.label for a in node.annotations)
    if any(re.search(r"(?:CBX|LBD)[\s_-]*\d", text, re.IGNORECASE) for text in texts):
        return None
    detected = next((d for d in page.detections
                     if d.entity_id == node.recognition_id and d.kind == "Node"), None)
    if detected is None or re.search(r"(?:CBX|LBD)[\s_-]*\d", detected.label, re.IGNORECASE):
        return None
    children = [d for d in page.detections if d.parent_id == node.recognition_id]
    if any(d.kind == "Box" and (d.parent_id == node.recognition_id or _inside(d.bbox, detected.bbox))
           for d in page.detections):
        return None
    ambiguous = [d.entity_id for d in page.detections if d.kind == "Tracker"
                 and ((d.parent_id != node.recognition_id and _inside(d.bbox, detected.bbox))
                      or (d.parent_id == node.recognition_id and not _inside(d.bbox, detected.bbox)))]
    unexpected = [d.entity_id for d in children if d.kind != "Tracker"]
    return {"page_number": page.page_number, "entity_id": node.recognition_id,
            "name": node.name, "status": "needs_original_drawing_ownership_review",
            "reason": "placeholder_name_without_table_reference_or_box",
            "bbox": [detected.bbox.x1 / page.image_width, detected.bbox.y1 / page.image_height,
                     detected.bbox.x2 / page.image_width, detected.bbox.y2 / page.image_height],
            "tracker_detection_ids": [d.entity_id for d in children if d.kind == "Tracker"],
            "deletion_eligible": not ambiguous and not unexpected,
            "blocking_detection_ids": sorted(set(ambiguous + unexpected)),
            "suggested_operation": "delete_other_block_region",
            "requires_visual_ownership_confirmation": True}


def other_block_candidates(result):
    pages = {p.page_number: p for p in result.pages}
    candidates = []
    for inv in result.reviewed_tree.invs:
        for node in inv.nodes:
            page = pages.get(node.source.page_number)
            if page is not None:
                candidate = other_block_candidate(node, page)
                if candidate is not None:
                    candidates.append(candidate)
    return candidates
