"""Compact before/after business effects; no mutation, rendering or AI calls."""

from collections import Counter
from dataclasses import replace

from ...ai_statistics.element_recognition.debug_export import json_safe
from ...ai_statistics.element_recognition.review import summarize_node_rows
from .repair_diagnostics import repair_diagnostics
from .verification import issue_changes
from .repair_scope import describe_dependencies


def _nodes(result):
    return {n.recognition_id: n for inv in result.reviewed_tree.invs for n in inv.nodes if n.recognition_id}


def _row(row):
    return {"name": row.name, "rackings": list(row.rackings),
            "entries": [{"rackings": e.rackings, "length_str": e.length_str} for e in row.racking_entries]}


def _rows(node):
    return {(r.recognition_id or f"manual-index:{i}"): _row(r) for i, r in enumerate(node.rows)} if node else {}


def _state(node, request):
    if node is None:
        return None
    strings, quantities = summarize_node_rows(node, tracker_definitions=request.tracker_definitions)
    literal_strings, literal_quantities = summarize_node_rows(
        replace(node, manual_fields=tuple(dict.fromkeys((*node.manual_fields, "rows")))),
        tracker_definitions=request.tracker_definitions)
    return json_safe({"name": node.name, "source_bbox": node.source.bbox,
        "associated_box": node.associated_box, "associated_box_id": node.associated_box_id,
        "cab_status": node.cab_status, "cab_path": node.cab_path, "total_cab_length": node.total_cab_length,
        "total_horizontal_cab_length": node.total_horizontal_cab_length,
        "total_vertical_cab_length": node.total_vertical_cab_length, "rows_crossed": node.rows_crossed,
        "special_row": node.special_row, "panel_orientation": node.panel_orientation,
        "offset_snap_step_strings": node.offset_snap_step_strings, "manual_fields": node.manual_fields,
        "row_count": len(node.rows), "row_string_count": literal_strings, "row_tracker_counts": literal_quantities,
        "structure_string_count": strings, "structure_tracker_counts": quantities,
        "cached_tracker_counts": node.tracker_counts, "ocr_string_count": node.ocr_string_count,
        "has_ocr_string_count": node.has_ocr_string_count})


def _boxes(result):
    return {b.recognition_id: json_safe({"name": b.name, "label": b.label, "bbox": b.source.bbox,
        "label_bbox": b.label_bbox, "cluster_id": c.recognition_id, "page_number": b.source.page_number})
        for inv in result.reviewed_tree.invs for c in inv.clusters for b in c.boxes}


def _changed(old, new):
    return {key: {"before": old.get(key), "after": new.get(key)}
            for key in sorted(old.keys() | new.keys()) if old.get(key) != new.get(key)}


def _cab_delta(old, new):
    old_segments = list(old.cab_segments) if old else []
    new_segments = list(new.cab_segments) if new else []
    def remaining(left, right):
        counts = Counter(right)
        changed = []
        for i, segment in enumerate(left):
            if counts[segment]:
                counts[segment] -= 1
            else:
                changed.append({"segment_index": i, **json_safe(segment)})
        return changed
    return {"removed": remaining(old_segments, new_segments), "added": remaining(new_segments, old_segments),
            "order_changed": old_segments != new_segments and Counter(old_segments) == Counter(new_segments)}


def repair_effects(before, after, request, operations):
    old, new = _nodes(before), _nodes(after)
    changes, targets = [], set()
    for key in sorted(old.keys() | new.keys()):
        a, b = old.get(key), new.get(key)
        if a == b:
            continue
        # Issue annotation changes alone do not imply a business-value change.
        values = _changed(_state(a, request) or {}, _state(b, request) or {})
        rows = _changed(_rows(a), _rows(b))
        if values or rows:
            targets.add(key)
            changes.append({"entity_id": key, "page_number": (b or a).source.page_number,
                            "changes": values, "row_changes": rows})
    old_boxes, new_boxes = _boxes(before), _boxes(after)
    box_changes = [{"entity_id": key, "before": old_boxes.get(key), "after": new_boxes.get(key)}
        for key in sorted(old_boxes.keys() | new_boxes.keys()) if old_boxes.get(key) != new_boxes.get(key)]
    pages = {op["page_number"] for op in operations}
    for op in operations:
        if op.get("entity_id") in old or op.get("entity_id") in new:
            targets.add(op["entity_id"])
    # Include unresolved targets on touched pages, even if a repair was ineffective.
    targets.update(n.recognition_id for n in new.values() if n.source.page_number in pages
                   and n.cab_status in {"unmatched", "unreachable"})
    old_pages, new_pages = {p.page_number: p for p in before.pages}, {p.page_number: p for p in after.pages}
    cab_changes = []
    for number in sorted(old_pages.keys() | new_pages.keys()):
        delta = _cab_delta(old_pages.get(number), new_pages.get(number))
        if delta["added"] or delta["removed"] or delta["order_changed"]:
            cab_changes.append({"page_number": number, **delta})
    issues = issue_changes(before, after)
    return {"coordinates": "recognition_pixels_on_reference_page; continuation paths may extend outside it",
        "dependency_groups": describe_dependencies(before, operations),
        "nodes": changes, "boxes": box_changes, "cab_segments": cab_changes,
        "resolved_issue_count": len(issues["cleared_records"]),
        "introduced_issue_count": len(issues["introduced_records"]),
        "introduced_root_cause_count": issues["introduced_root_cause_count"],
        "escalated_root_cause_count": issues["escalated_root_cause_count"],
        "causality_changes": issues["causality_changes"],
        "issue_counts_by_level_before": issues["issue_counts_by_level_before"],
        "issue_counts_by_level_after": issues["issue_counts_by_level_after"],
        "diagnostics_before": repair_diagnostics(before, node_ids=targets),
        "diagnostics_after": repair_diagnostics(after, node_ids=targets),
        "note": "Effect comparison is not original-image verification or automatic approval."}
