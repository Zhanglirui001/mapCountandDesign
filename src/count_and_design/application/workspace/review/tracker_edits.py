"""Atomic, explicitly reviewed merges; never infer physical identity from totals."""

from dataclasses import replace

from ...ai.types import BoundingBox


def _references(value, ids):
    if isinstance(value, str):
        return value in ids
    if isinstance(value, dict):
        return any(_references(v, ids) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_references(v, ids) for v in value)
    return False


def merge_trackers(detections, operation, nodes, layouts):
    """Keep entity_id, union the two source bounds, and remove other_entity_id."""
    from .correction_schema import MergeTrackers

    if operation.get("fragments_confirmed") is not True:
        raise ValueError("Original drawing must explicitly confirm fragments of one Tracker")
    op = MergeTrackers.model_validate(operation)
    ids = {op.entity_id, op.other_entity_id}
    if len(ids) != 2:
        raise ValueError("Merge requires two distinct Tracker IDs")
    selected = {d.entity_id: d for d in detections if d.entity_id in ids}
    if len(selected) != 2 or any(d.kind != "Tracker" for d in selected.values()):
        raise ValueError("Merge requires two existing Trackers on this page")
    first, second = selected[op.entity_id], selected[op.other_entity_id]
    parent = nodes.get(first.parent_id)
    if (parent is None or parent.source.page_number != op.page_number
            or first.parent_id != second.parent_id):
        raise ValueError("Merged Trackers must belong to the same Node on this page")
    if _references(layouts, ids):
        raise ValueError("Clear the referencing continuation layout before merging Trackers")
    a, b = first.bbox, second.bbox
    if min(a.y2, b.y2) <= max(a.y1, b.y1):
        raise ValueError("Merge requires horizontally aligned Tracker fragments")
    merged = replace(first, bbox=BoundingBox(min(a.x1, b.x1), min(a.y1, b.y1),
                                           max(a.x2, b.x2), max(a.y2, b.y2)),
                     source="codex:review")
    return [merged if d.entity_id == first.entity_id else d
            for d in detections if d.entity_id != second.entity_id]
