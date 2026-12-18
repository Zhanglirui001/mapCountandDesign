"""Place LYNX Racking Entries from CAB and Tracker geometry."""

from dataclasses import replace
from math import isclose
from statistics import mean

from ...ai.types import BoundingBox
from ..models import RackingEntryDraft
from .contracts import PanelOrientation
from .geometry import (
    axis_center,
    center,
    classify_trackers,
    format_offset,
    group_rows,
    interval_gap,
    long_side,
    polarity_for_side,
    snap_positive,
)
from .issues import IssueCode


_LOCAL_CAB = IssueCode.CAB_ROWS_FROM_LOCAL_GEOMETRY.value
_NO_CAB_POSITION = IssueCode.CAB_ROW_UNREACHABLE.value


def clear_lynx_entries(node, *, keep_local=False):
    """Clear automatic entries while retaining recognized Rows and counts."""
    if "rows" in node.manual_fields:
        return node
    rows = []
    for row in node.rows:
        if keep_local and _LOCAL_CAB in row.issues and row.racking_entries:
            rows.append(row)
            continue
        issues = tuple(code for code in row.issues if code not in {_LOCAL_CAB, _NO_CAB_POSITION})
        rows.append(replace(row, rackings=(), racking_entries=(), issues=(*issues, _NO_CAB_POSITION)))
    return replace(node, rows=tuple(rows))


def _rows_in_geometry_order(rows, axis):
    # Recognition IDs carry the original group index and survive renaming and
    # reordering. Older drafts without these IDs can use their source geometry.
    indexes = [row.recognition_id.rsplit(":", 1)[-1] for row in rows]
    if set(indexes) == {str(index) for index in range(1, len(rows) + 1)}:
        return [row for _, row in sorted(zip(map(int, indexes), rows), key=lambda pair: pair[0])]
    if all(row.source.bbox is not None or row.source.raw.get("logical_bbox") for row in rows):
        def center_on_row_axis(row):
            logical = row.source.raw.get("logical_bbox")
            bounds = BoundingBox(*logical) if logical else row.source.bbox
            return axis_center(bounds, "x" if axis == "y" else "y")

        return sorted(rows, key=center_on_row_axis)
    return rows


def rebuild_lynx_rows(
    node, trackers, definitions, positions, *, reverse_rows=False, local=False
):
    """Place Entries using the actual or inferred crossing for each Row."""
    if "rows" in node.manual_fields:
        return node
    node = clear_lynx_entries(node)
    axis, groups, _ = group_rows([d.bbox for d in trackers])
    classification = (
        classify_trackers(
            [d.bbox for d in trackers], node.ocr_string_count, definitions
        )
        if trackers
        else None
    )
    assigned = classification.definition_indexes if classification else ()
    string_px = (
        mean(
            long_side(d.bbox) / definitions[index].strings_per_tracker
            for d, index in zip(trackers, assigned)
        )
        if assigned
        else 0
    )
    from .service import _length_identifiers

    _, identifiers = _length_identifiers(definitions)
    placement_issues = (_LOCAL_CAB,) if local else ()
    rows = []
    for index, row in enumerate(_rows_in_geometry_order(node.rows, axis)):
        if not row.recognition_id:
            row = replace(row, recognition_id=f"{node.recognition_id}:row:{index + 1}")
        point = positions[index] if index < len(positions) else None
        entries = None
        if point is not None and assigned:
            entries = _build_lynx_entries(
                groups[index].tracker_indexes,
                trackers,
                assigned,
                definitions,
                identifiers,
                point,
                axis,
                string_px,
                PanelOrientation.from_value(node.panel_orientation or "unknown"),
                node.offset_snap_step_strings,
            )
        if entries:
            row = replace(
                row,
                racking_entries=entries,
                rackings=tuple(e.rackings for e in entries),
                issues=tuple(
                    code for code in row.issues if code != _NO_CAB_POSITION
                ) + placement_issues,
            )
        rows.append(row)
    if reverse_rows:
        rows.reverse()
    return replace(node, rows=tuple(
        replace(row, name=f"Row{index}") for index, row in enumerate(rows, 1)
    ))


def _build_lynx_entries(
    indexes,
    trackers,
    assigned,
    definitions,
    identifiers,
    point,
    axis,
    string_px,
    orientation,
    snap_step,
):
    """Crossed Rows use one signed, nearest-end offset per Tracker."""
    if string_px <= 0:
        return None
    position = point[0 if axis == "x" else 1]
    groups = ([], [])
    placements = {}
    crossed = False
    for index in indexes:
        box = trackers[index].bbox
        lo, hi = (box.x1, box.x2) if axis == "x" else (box.y1, box.y2)
        near = lo if abs(lo - position) <= abs(hi - position) else hi
        ratio = abs(near - position) / string_px
        intersects = lo < position < hi
        genuine_crossing = intersects and snap_positive(ratio, snap_step) > 0
        if genuine_crossing:
            if isclose(position - lo, hi - position, rel_tol=1e-9, abs_tol=1e-6):
                # No evidence identifies which end supplies the polarity.
                return None
            crossed = True
            ratio = -ratio
            side = near - position
        else:
            # A zero-quantized penetration is detector jitter: keep the
            # ordinary side of the whole Tracker and a zero offset.
            if intersects:
                ratio = 0.0
            side = axis_center(box, axis) - position
        placements[index] = (ratio, side)
        groups[0 if side < 0 else 1].append(index)
    entries = []
    anchor = BoundingBox(*point, *point)
    if crossed:
        groups = [
            [index]
            for index in sorted(
                indexes,
                key=lambda i: (
                    abs(placements[i][0]),
                    axis_center(trackers[i].bbox, axis),
                    i,
                ),
            )
        ]
    for group in groups:
        if not group:
            continue
        group.sort(key=lambda i: interval_gap(anchor, trackers[i].bbox, axis))
        first = trackers[group[0]].bbox
        ratio, delta = placements[group[0]]
        pattern = "+".join(
            str(definitions[assigned[i]].strings_per_tracker) for i in group
        )
        x, y = center(first)
        # The selected near end determines the side of a crossed Tracker.
        if axis == "x":
            x = point[0] + delta
        else:
            y = point[1] + delta
        polarity = polarity_for_side(
            orientation,
            side_delta_u=delta,
            side_delta_y=y - point[1],
            side_delta_x=x - point[0],
        )
        identifier = identifiers[assigned[group[0]]]
        entries.append(
            RackingEntryDraft(
                rackings=f"{pattern} {polarity}".strip(),
                string_pattern=pattern,
                north_side=y < point[1] if abs(y - point[1]) > 1e-6 else delta < 0,
                east_side=x > point[0] if abs(x - point[0]) > 1e-6 else delta > 0,
                offset_ratio_strings=ratio,
                length_identifier=identifier,
                length_str=format_offset(ratio, snap_step, identifier),
            )
        )
    return tuple(entries)
