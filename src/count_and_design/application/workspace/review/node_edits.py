"""Local structure edits, applied after detection geometry has been rebuilt."""

from dataclasses import replace
from uuid import uuid4

from ...ai_statistics.models import RackingEntryDraft, RowDraft, SourceReference
from ...ai_statistics.element_recognition.contracts import PanelOrientation
from ...ai_statistics.element_recognition.review import recalculate_node, summarize_node_rows


STRUCTURE_OPERATIONS = {"update_node_properties", "replace_node_rows", "update_racking"}


def row_identity(node, row, index):
    """Address legacy/GUI Rows without IDs within the guarded revision."""
    return row.recognition_id or f"{node.recognition_id}:manual-index:{index}"


def edit_node(node, operation, request, *, manual_rows=False):
    # Also validate direct bridge callers, not only FastMCP's parsed arguments.
    from .correction_schema import UpdateNodeProperties, ReplaceNodeRows, UpdateRacking
    schemas = {"update_node_properties": UpdateNodeProperties,
               "replace_node_rows": ReplaceNodeRows, "update_racking": UpdateRacking}
    op = schemas[operation["op"]].model_validate(operation).model_dump(exclude_unset=True)
    if op["op"] == "update_node_properties":
        changes = {k: op[k] for k in ("box_position", "panel_orientation", "offset_snap_step_strings") if k in op}
        if not changes:
            raise ValueError("Supply at least one Node property")
        if "panel_orientation" in changes or "offset_snap_step_strings" in changes:
            orientation = PanelOrientation.from_value(changes.get("panel_orientation", node.panel_orientation)
                                                      or request.default_panel_orientation.value)
            node = recalculate_node(
                node, orientation, changes.get("offset_snap_step_strings", node.offset_snap_step_strings),
                inherit_orientation=node.inherits_panel_orientation if "panel_orientation" not in changes else False,
                inherit_snap_step=node.inherits_offset_snap_step if "offset_snap_step_strings" not in changes else False,
                tracker_definitions=request.tracker_definitions,
            )
        if "box_position" in changes:
            node = replace(node, special_row=changes["box_position"])
    elif op["op"] == "replace_node_rows":
        existing = {row_identity(node, r, i): r for i, r in enumerate(node.rows)}
        used = set()
        rows = []
        for item in op["rows"]:
            row_id = item.get("row_id")
            if row_id is not None and (row_id not in existing or row_id in used):
                raise ValueError("Row ID must identify a unique Row in the target Node")
            if row_id is not None:
                used.add(row_id)
            if not item["name"].strip():
                raise ValueError("Row name must not be blank")
            old = existing.get(row_id)
            entries = tuple(_entry(old.racking_entries[i] if old and i < len(old.racking_entries) else RackingEntryDraft(), e)
                            for i, e in enumerate(item["entries"]))
            row = old or RowDraft(item["name"], recognition_id=f"{node.recognition_id}:manual:{uuid4().hex}",
                                  source=SourceReference(page_number=node.source.page_number, source="codex:manual-row"))
            rows.append(replace(row, name=item["name"], racking_entries=entries,
                                rackings=tuple(e.rackings for e in entries)))
        node = replace(node, rows=tuple(rows))
    else:
        changes = {k: op[k] for k in ("rackings", "length_str") if k in op}
        if not changes:
            raise ValueError("Supply rackings or length_str")
        matches = [i for i, r in enumerate(node.rows) if row_identity(node, r, i) == op["row_id"]]
        if len(matches) != 1:
            raise ValueError("Row ID must identify one Row in the target Node")
        rows = list(node.rows)
        row = rows[matches[0]]
        entries = list(row.racking_entries)
        index = op["entry_index"]
        if index >= len(entries):
            raise ValueError("Racking entry_index is out of range")
        entries[index] = _entry(entries[index], changes)
        rows[matches[0]] = replace(row, racking_entries=tuple(entries), rackings=tuple(e.rackings for e in entries))
        node = replace(node, rows=tuple(rows))
    if manual_rows and op["op"] in {"replace_node_rows", "update_racking"}:
        node = replace(node, manual_fields=tuple(sorted(set(node.manual_fields) | {"rows"})))
    _, counts = summarize_node_rows(node, tracker_definitions=request.tracker_definitions)
    return replace(node, tracker_counts=counts)


def _entry(entry, changes):
    if "rackings" in changes and changes["rackings"] != entry.rackings:
        # Let the shared recalculator adopt the explicit pattern AND polarity.
        changes = {**changes, "string_pattern": ""}
    if "length_str" in changes and changes["length_str"] != entry.length_str:
        # An explicit manual offset must survive a later settings recalculation.
        changes = {**changes, "offset_ratio_strings": None}
    return replace(entry, **changes)
