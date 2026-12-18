"""Prepare and rebuild explicit similarity continuations using production geometry."""

from dataclasses import replace
from math import hypot, isclose

from ...ai_statistics.element_recognition.matchline import LAYOUTS_KEY, node_geometry
from ...ai_statistics.element_recognition.continuation import inputs
from ...ai_statistics.element_recognition.issue_review import with_issues
from ...ai_statistics.element_recognition.issues import NODE_GEOMETRY_ISSUE_CODES


def affected_evidence_pages(operations, layouts):
    pages = {op.get("page_number") for op in operations}
    for op in operations:
        if op.get("op") == "set_continuation_layout":
            pages.update(part.get("page_number") for part in op.get("parts",[]))
    previous = None
    while previous != pages:
        previous = set(pages)
        for layout in layouts.values():
            related = {layout.get("page_number"), *(p["page_number"] for p in layout.get("parts",[]))}
            if pages & related:
                pages.update(related)
    return pages - {None}


def edit_continuations(result, request, operations, changed_pages):
    """Apply reviewed projections and return the IDs rebuilt from them."""
    from .correction_schema import SetContinuationLayout, ClearContinuationLayout
    from ...ai_statistics.element_recognition.service import _build_node, _length_identifiers, resolve_table_string_count
    from ...ai_statistics.element_recognition.contracts import ArrayLayoutPageInput, PanelOrientation
    from ...ai.types import DetectionResult

    pages = {p.page_number:p for p in result.pages}
    nodes = {n.recognition_id:n for inv in result.reviewed_tree.invs for n in inv.nodes if n.recognition_id}
    layouts = dict(result.raw.get(LAYOUTS_KEY,{}))
    cleared = set()
    scales = {s.page_number:s for s in result.reviewed_tree.page_scales}
    for op in operations:
        if op["op"] not in {"set_continuation_layout","clear_continuation_layout"}:
            continue
        cls = SetContinuationLayout if op["op"] == "set_continuation_layout" else ClearContinuationLayout
        op = cls.model_validate(op).model_dump(exclude_unset=True)
        node = nodes.get(op["entity_id"])
        if node is None or node.source.page_number != op["page_number"]:
            raise ValueError("Continuation target must be an existing Node on the reference page")
        cleared.add(node.recognition_id)
        if op["op"] == "clear_continuation_layout":
            layouts.pop(node.recognition_id,None)
            continue
        ref = pages[op["page_number"]]
        parts = []
        for part in op["parts"]:
            if not part["tracker_ids"] and not part.get("cab_segment_indices"):
                raise ValueError("Continuation part requires explicit Trackers and/or CAB segments")
            source = pages.get(part["page_number"])
            if source is None:
                raise ValueError("Continuation source page has no recognition result")
            if any("MATCHLINE" not in "".join(part[k].upper().split()) for k in ("source_label","reference_label")):
                raise ValueError("Both original captions must explicitly identify MATCHLINE")
            source_line,reference_line = part["source_line"],part["reference_line"]
            source_length = hypot((source_line[2]-source_line[0])*source.image_width,
                                  (source_line[3]-source_line[1])*source.image_height)
            reference_length = hypot((reference_line[2]-reference_line[0])*ref.image_width,
                                     (reference_line[3]-reference_line[1])*ref.image_height)
            if min(source_length,reference_length) <= 1e-9:
                raise ValueError("Continuation boundaries must have nonzero length")
            if source.page_number in scales and ref.page_number in scales and not isclose(
                    reference_length/source_length*scales[ref.page_number].feet_per_pixel,
                    scales[source.page_number].feet_per_pixel, rel_tol=.02):
                raise ValueError("Continuation transform disagrees with the reviewed physical page scales")
            parts.append({**part,"image_width":source.image_width,"image_height":source.image_height})
        layouts[node.recognition_id] = {**op,"type":"continuation","parts":parts,
            "image_width":ref.image_width,"image_height":ref.image_height}
    raw = {**result.raw}
    if layouts or LAYOUTS_KEY in raw:
        raw[LAYOUTS_KEY] = layouts
    candidate = replace(result,raw=raw)
    all_consumed = [key for layout in layouts.values() if layout.get("type") == "continuation"
                    for part in layout["parts"] for key in part["tracker_ids"]]
    if len(all_consumed) != len(set(all_consumed)):
        raise ValueError("A source Tracker cannot participate in multiple continuation parts/Nodes")
    _,identifiers = _length_identifiers(request.tracker_definitions)
    issues_by_node = {}
    for key in set(layouts) | cleared:
        layout = layouts.get(key)
        if layout and layout.get("type") != "continuation":
            continue
        node = nodes.get(key)
        if node is None:
            raise ValueError("Continuation target Node was deleted; clear its mapping first")
        related = {node.source.page_number, *(p["page_number"] for p in (layout or {}).get("parts",[]))}
        if not related & changed_pages and key not in cleared:
            continue
        page = pages[node.source.page_number]
        if layout:
            trackers,boxes = inputs(candidate,node,layout)
            node_geometry(candidate,node)  # Validate ownership, source coverage and fragment pairing.
        else:
            trackers = [d for d in page.detections if d.kind == "Tracker" and d.parent_id == key]
            boxes = [d for d in page.detections if d.kind == "Box" and d.parent_id == key]
        detection = next((d for d in page.detections if d.entity_id == key and d.kind == "Node"),None)
        if detection is None:
            raise ValueError("Continuation target requires an original Node detection")
        count,present = resolve_table_string_count(node.name,page.table_rows)
        rebuilt, node_issues = _build_node(ArrayLayoutPageInput(page.page_number,b""),key,node.name,
            str(node.source.raw.get("ocr_text","")),
            DetectionResult(detection.label,detection.confidence,detection.bbox,source=detection.source),
            trackers,boxes,count,request.tracker_definitions,identifiers,
            PanelOrientation.from_value(node.panel_orientation or request.default_panel_orientation.value),
            node.offset_snap_step_strings,has_ocr_string_count=present,matchline_layout=layout,
            lynx_mode=result.reviewed_tree.project_type == "LYNX")
        issues_by_node[key] = node_issues
        nodes[key] = replace(node, rows=node.rows if "rows" in node.manual_fields else rebuilt.rows,
            tracker_counts=rebuilt.tracker_counts,annotations=rebuilt.annotations,
            ocr_string_count=rebuilt.ocr_string_count,has_ocr_string_count=rebuilt.has_ocr_string_count)
    if not issues_by_node:
        return candidate, set()
    candidate = replace(candidate,reviewed_tree=replace(candidate.reviewed_tree,invs=tuple(
        replace(inv,nodes=tuple(nodes.get(n.recognition_id,n) for n in inv.nodes)) for inv in candidate.reviewed_tree.invs)))
    # The projected geometry owns these findings for Nodes rebuilt above.
    issues = [issue for issue in candidate.all_issues
              if not (issue.entity_id in issues_by_node and issue.code in NODE_GEOMETRY_ISSUE_CODES)]
    issues.extend(issue for node_issues in issues_by_node.values() for issue in node_issues)
    return with_issues(candidate, issues), set(issues_by_node)
