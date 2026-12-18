"""Dependency scopes shared by plan batching, evidence reuse and local checks."""

from dataclasses import fields, replace
from hashlib import sha256
import json

from ...ai_statistics.element_recognition.debug_export import json_safe
from ...ai_statistics.element_recognition.matchline import LAYOUTS_KEY
from ...ai_statistics.element_recognition.service import resolve_table_string_count
from ...config import GeometryConfig
from ..contracts import CORRECTION_BATCH_MAX
from .continuation_edits import affected_evidence_pages


def digest(value):
    return sha256(json.dumps(json_safe(value), sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def parameter_binding(review):
    snapshot = review.recognition.snapshot
    request = review.workflow.element_recognition_request_metadata
    parameters = {f.name: getattr(request, f.name) for f in fields(request)
                  if f.name not in {"pages", "workflow_timeline", "preprocess_dir", "pdf_path"}} if request else None
    result = snapshot.element_recognition_result
    recognition_identity = (result.equipment_family, result.recognition_version,
                            result.reviewed_tree.project_type) if result else None
    # Image mappings are caches, not classification decisions. In particular,
    # LazyPageImages owns a thread lock and must never be deep-copied or read
    # while hashing review parameters (reading it would render every PDF page).
    classification = snapshot.page_classification
    return digest((snapshot.drawing_context, parameters, recognition_identity, GeometryConfig.from_env(),
                   snapshot.overall_site_extractions, snapshot.overall_site_orientation,
                   classification.pages if classification is not None else None))


def context_binding(review):
    return digest((review._source_fingerprint, parameter_binding(review)))


def operation_scope(result, operation):
    """Node-local operations share a group; page-wide edits join all page groups."""
    number = operation["page_number"]
    page = next((p for p in result.pages if p.page_number == number), None)
    nodes = {n.recognition_id for inv in result.reviewed_tree.invs for n in inv.nodes
             if n.source.page_number == number}
    detections = {d.entity_id: d for d in page.detections} if page else {}
    action = operation["op"]
    wide = {"rename_inv", "replace_table_rows", "initialize_page", "mark_node_for_review",
            "resolve_node_review", "set_page_scale", "recognize_scale_region", "replace_cab_segments",
            "add_cab_segment", "delete_cab_segment", "replace_lynx_clusters", "add_lynx_box",
            "update_lynx_box", "delete_lynx_box", "set_matchline_layout", "clear_matchline_layout",
            "set_continuation_layout", "clear_continuation_layout", "set_node_box",
            "set_node_cab_path", "clear_node_cab_path"}
    related = affected_evidence_pages([operation], result.raw.get(LAYOUTS_KEY, {}))
    # LYNX row pitch/routing is shared across the page's INV. Geometry edits
    # can remeasure siblings, so their repairs must not be split into batches.
    lynx_geometry = result.reviewed_tree.project_type == "LYNX" and action in {
        "add_detection", "update_detection", "delete_detection", "merge_trackers",
        "delete_node", "delete_other_block_region"}
    if action in wide or lynx_geometry or len(related) > 1 or (action == "add_detection" and operation.get("kind") == "Node"):
        return {f"page:{p}" for p in related}
    keys = set()
    for key in (operation.get("entity_id"), operation.get("other_entity_id"), operation.get("parent_id")):
        if key in nodes:
            keys.add(f"node:{number}:{key}")
        elif key in detections:
            detection = detections[key]
            if detection.parent_id in nodes:
                keys.add(f"node:{number}:{detection.parent_id}")
            else:
                keys.add(f"detection:{number}:{key}")
    return keys or {f"page:{number}"}


def scope_page(key):
    return int(key.split(":", 2)[1])


def scope_fingerprint(result, key):
    parts = key.split(":", 2)
    number = int(parts[1])
    page = next((p for p in result.pages if p.page_number == number), None)
    if page is None:
        return digest(None)
    nodes = [n for inv in result.reviewed_tree.invs for n in inv.nodes if n.source.page_number == number]
    common = (page.inv_name, page.image_width, page.image_height,
              [s for s in result.reviewed_tree.page_scales if s.page_number == number])
    if parts[0] == "node":
        node = next((n for n in nodes if n.recognition_id == parts[2]), None)
        # Issue annotations may change when a sibling is repaired; geometry and reviewed values may not.
        children = [replace(d, issues=()) for d in page.detections
                    if d.parent_id == parts[2] or d.entity_id == parts[2]]
        return digest((common, node, children,
                       resolve_table_string_count(node.name, page.table_rows) if node else None,
                       page.cab_segments, result.raw.get(LAYOUTS_KEY, {}).get(parts[2])))
    if parts[0] == "detection":
        return digest((common, [replace(d, issues=()) for d in page.detections if d.entity_id == parts[2]]))
    return digest((replace(page, issues=(), detections=tuple(replace(d, issues=()) for d in page.detections)),
                   nodes, [inv.clusters for inv in result.reviewed_tree.invs
                           if inv.page == number or any(n.source.page_number == number for n in inv.nodes)],
                   result.raw.get(LAYOUTS_KEY, {})))


def evidence_claim(review, result, number):
    page = next(p for p in result.pages if p.page_number == number)
    node_ids = {n.recognition_id for inv in result.reviewed_tree.invs for n in inv.nodes
                if n.source.page_number == number}
    keys = {f"page:{number}", *(f"detection:{number}:{d.entity_id}" for d in page.detections
                                if d.parent_id not in node_ids and d.entity_id not in node_ids),
            *(f"node:{number}:{key}" for key in node_ids)}
    return {"context": context_binding(review), "page_number": number,
            "scopes": {key: scope_fingerprint(result, key) for key in keys}}


def claim_valid(review, result, claim, operations):
    if not claim or review.source_pdf_changed or claim["context"] != context_binding(review):
        return False
    number = claim["page_number"]
    keys = {key for op in operations for key in operation_scope(result, op) if scope_page(key) == number}
    return bool(keys) and all(claim["scopes"].get(key) == scope_fingerprint(result, key) for key in keys)


def batch_operations(result, operations, batch_size=CORRECTION_BATCH_MAX):
    return pack_scopes(operations, [operation_scope(result, op) for op in operations], batch_size)


def _scope_groups(operations, scopes):
    if len(operations) != len(scopes) or any(not keys for keys in scopes):
        raise ValueError("Every operation requires a nonempty dependency scope")
    groups = []
    for index, original_keys in enumerate(scopes):
        keys = set(original_keys)
        pages = {scope_page(k) for k in keys}
        matches = [g for g in groups if keys & g["keys"] or any(
            k.startswith("page:") and scope_page(k) in pages for k in g["keys"]) or any(
            k.startswith("page:") and scope_page(k) in g["pages"] for k in keys)]
        indices = [index]
        for group in matches:
            keys |= group["keys"]
            pages |= group["pages"]
            indices.extend(group["indices"])
            groups.remove(group)
        groups.append({"keys": keys, "pages": pages, "indices": sorted(indices)})
    return sorted(groups, key=lambda g: g["indices"][0])


def pack_scopes(operations, scopes, batch_size=CORRECTION_BATCH_MAX):
    if type(batch_size) is not int or not 1 <= batch_size <= CORRECTION_BATCH_MAX:
        raise ValueError(f"batch_size must be 1..{CORRECTION_BATCH_MAX}")
    batches, current = [], []
    for group in _scope_groups(operations, scopes):
        selected = [operations[i] for i in group["indices"]]
        if len(selected) > batch_size:
            raise ValueError("A dependent Node/page group exceeds batch_size; it cannot be split atomically")
        if current and len(current) + len(selected) > batch_size:
            batches.append(current)
            current = []
        current.extend(selected)
    if current:
        batches.append(current)
    return batches


def describe_dependencies(result, operations):
    """Explain existing execution phases and atomic groups, without reordering edits."""
    from .lynx_edits import FIELDS
    from .node_edits import STRUCTURE_OPERATIONS

    def phase(op):
        if op["op"] in STRUCTURE_OPERATIONS:
            return "reviewed_structure"
        if op["op"] in {"set_continuation_layout", "clear_continuation_layout"}:
            return "continuation"
        if op["op"] in FIELDS:
            return "cab_and_box_relations"
        return "source_geometry_and_metadata"

    scopes = [operation_scope(result, op) for op in operations]
    return [{"operation_indices": group["indices"], "scopes": sorted(group["keys"]),
             "phases": [{"phase": name, "operation_indices": [i for i in group["indices"]
                          if phase(operations[i]) == name]}
                        for name in ("source_geometry_and_metadata", "cab_and_box_relations",
                                     "continuation", "reviewed_structure")
                        if any(phase(operations[i]) == name for i in group["indices"])]}
            for group in _scope_groups(operations, scopes)]


def scoped_result(result, pages):
    """Include whole affected INVs and continuation source pages for geometry checks."""
    related = set(pages)
    prior = None
    while prior != related:
        prior = set(related)
        for inv in result.reviewed_tree.invs:
            inv_pages = {inv.page, *(n.source.page_number for n in inv.nodes)} - {None}
            if inv_pages & related:
                related |= inv_pages
        related = affected_evidence_pages([{"page_number": p} for p in related], result.raw.get(LAYOUTS_KEY, {}))
    invs = tuple(inv for inv in result.reviewed_tree.invs
                 if {inv.page, *(n.source.page_number for n in inv.nodes)} & related)
    return replace(result, reviewed_tree=replace(result.reviewed_tree, invs=invs),
                   pages=tuple(p for p in result.pages if p.page_number in related),
                   issues=tuple(i for i in result.issues if i.page_number is None or i.page_number in related))
