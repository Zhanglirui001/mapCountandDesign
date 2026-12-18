"""Check one-ended CBX layouts without rewriting their electrical polarity."""

import re

from .geometry import axis_center, group_rows
from .issues import IssueCode, create_issue
from .matchline import node_geometry


def _row_polarities(node):
    values = []
    for row in node.rows:
        polarities = {match.group(1).upper() for entry in row.racking_entries
                      if (match := re.search(r"([PN])\s*$", entry.rackings, re.IGNORECASE))}
        if polarities:
            values.append((row.name, polarities))
    return values


def describe_row_polarities(node):
    return ", ".join(f"{name}: {'/'.join(sorted(p))}" for name, p in _row_polarities(node))


def current_polarity_issues(result, issues):
    """Replace stale findings after geometry, orientation or Row edits.

    A Box between Tracker ends can legitimately serve both polarities. Only
    flag mixed Rows when all Tracker extents lie wholly on one end of one Box.
    LYNX uses per-Row CAB connection points and is checked by its own pipeline.
    """
    yield from (i for i in issues if i.code != IssueCode.NODE_ROW_POLARITY_INCONSISTENT.value)
    if result.reviewed_tree.project_type == "LYNX":
        return
    for inv in result.reviewed_tree.invs:
        for node in inv.nodes:
            row_polarities = _row_polarities(node)
            if len(row_polarities) < 2 or set.union(*(p for _, p in row_polarities)) != {"P", "N"}:
                continue
            if not node.recognition_id or not any(
                p.page_number == node.source.page_number for p in result.pages
            ):
                continue
            geometry = node_geometry(result, node)
            trackers = [d.bbox for d in geometry.trackers]
            boxes = [d.bbox for d in geometry.boxes]
            if not trackers or len(boxes) != 1:
                continue
            axis, _, _ = group_rows(trackers)
            box_u = axis_center(boxes[0], axis)
            starts = [b.x1 if axis == "x" else b.y1 for b in trackers]
            ends = [b.x2 if axis == "x" else b.y2 for b in trackers]
            if not (box_u <= min(starts) or box_u >= max(ends)):
                continue
            yield create_issue(IssueCode.NODE_ROW_POLARITY_INCONSISTENT,
                page_number=node.source.page_number, entity_id=node.recognition_id,
                bbox=node.source.bbox, name=node.name,
                rows=", ".join(f"{name}: {'/'.join(sorted(p))}" for name, p in row_polarities))


def annotate_row_polarity(result):
    from .issue_review import with_issues

    issues = tuple(current_polarity_issues(result, result.all_issues))
    return result if issues == result.all_issues else with_issues(result, issues)
