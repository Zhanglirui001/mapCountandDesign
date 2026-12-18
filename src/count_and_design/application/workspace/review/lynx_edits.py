"""Reviewed edits to CAB linework and semantic Cluster/Label-Box ownership."""

from dataclasses import replace
import re
from collections import Counter

from . import correction_schema as schema
from ..errors import CorrectionValidationError
from ...ai_statistics.element_recognition.cab_contracts import CabSegment
from ...ai_statistics.models import BoxDraft, ClusterDraft, SourceReference


SCHEMAS = {name: cls for name, cls in (
    ("replace_cab_segments", schema.ReplaceCabSegments), ("add_cab_segment", schema.AddCabSegment),
    ("delete_cab_segment", schema.DeleteCabSegment), ("set_node_cab_path", schema.SetNodeCabPath),
    ("clear_node_cab_path", schema.ClearNodeCabPath), ("replace_lynx_clusters", schema.ReplaceLynxClusters),
    ("add_lynx_box", schema.AddLynxBox), ("update_lynx_box", schema.UpdateLynxBox),
    ("delete_lynx_box", schema.DeleteLynxBox),
    ("set_node_box", schema.SetNodeBox), ("set_continuation_layout", schema.SetContinuationLayout),
    ("clear_continuation_layout", schema.ClearContinuationLayout))}
FIELDS = {name: set(cls.model_fields) for name, cls in SCHEMAS.items()}


def edit_semantics(result, operations):
    from .corrections import pixel_box
    pages = {p.page_number: p for p in result.pages}
    invs = list(result.reviewed_tree.invs)
    reviewed_box_ids = set()
    for original in operations:
        if original["op"] in {"set_continuation_layout", "clear_continuation_layout"}:
            continue
        op = SCHEMAS[original["op"]].model_validate(original).model_dump(exclude_unset=True)
        if result.reviewed_tree.project_type != "LYNX":
            raise ValueError("CAB and Cluster edits require a LYNX reviewed result")
        number = op["page_number"]
        page = pages[number]
        def point(values):
            return values[0]*page.image_width, values[1]*page.image_height
        if op["op"] in {"replace_cab_segments", "add_cab_segment", "delete_cab_segment"}:
            segments = list(page.cab_segments)
            if op["op"] == "replace_cab_segments":
                segments = [CabSegment(point(s["start"]), point(s["end"])) for s in op["segments"]]
                keys = [tuple(sorted((s.start, s.end))) for s in segments]
                if len(keys) != len(set(keys)):
                    raise ValueError("Duplicate CAB segment")
            elif op["op"] == "add_cab_segment":
                added = CabSegment(point(op["start"]), point(op["end"]))
                key = tuple(sorted((added.start, added.end)))
                if not any(tuple(sorted((s.start, s.end))) == key for s in segments):
                    segments.append(added)
            else:
                if op["segment_index"] >= len(segments):
                    raise ValueError("CAB segment_index is out of range")
                segments.pop(op["segment_index"])
            pages[number] = replace(page, cab_segments=tuple(segments))
            continue
        matches = [i for i, inv in enumerate(invs) if number in {
            inv.page,inv.source.page_number,*(n.source.page_number for n in inv.nodes)}]
        if len(matches) != 1:
            raise ValueError("Semantic edit requires a unique page-owned INV")
        index = matches[0]
        inv = invs[index]
        if any(n.source.page_number != number for n in inv.nodes) or any(
                p is not None and p != number for p in (inv.page,inv.source.page_number)):
            raise ValueError("Cannot edit a mixed-page INV from only one page")
        inv = replace(inv,page=number)
        local_patch = op["op"] in {"add_lynx_box", "update_lynx_box", "delete_lynx_box"}
        patched_id = (op["box"]["entity_id"] if op["op"] == "add_lynx_box" else op.get("entity_id"))
        patched_fields = set(op)
        if local_patch:
            op = _box_patch(op, inv, page)
        if op["op"] == "replace_lynx_clusters":
            outside = {x.recognition_id for i, other in enumerate(invs) if i != index
                       for c in other.clusters for x in (c,*c.boxes)}
            outside.update(d.entity_id for p in result.pages if p.page_number != number for d in p.detections)
            node_ids = {n.recognition_id for branch in invs for n in branch.nodes}
            node_ids.update(d.entity_id for p in result.pages for d in p.detections if d.kind in {"Node","Tracker"})
            ids, clusters = set(), []
            for cluster in op["clusters"]:
                boxes = []
                for item in (cluster,*cluster["boxes"]):
                    key = item["entity_id"]
                    if not key.strip() or key in ids | outside | node_ids or not item["name"].strip():
                        raise ValueError("Cluster/Box IDs must be nonempty, unique and page-owned")
                    ids.add(key)
                bounds = pixel_box(cluster["bbox"], page)
                for item in cluster["boxes"]:
                    bbox = pixel_box(item["bbox"], page)
                    if not (bounds.x1 <= bbox.x1 <= bbox.x2 <= bounds.x2 and bounds.y1 <= bbox.y1 <= bbox.y2 <= bounds.y2):
                        raise ValueError("Each Label-Box must be inside its Cluster")
                    boxes.append(BoxDraft(item["name"].strip(), item["entity_id"],
                        source=SourceReference(page_number=number, bbox=bbox, source="codex:reviewed-label-box"),
                        label=item.get("label", ""),
                        label_bbox=pixel_box(item["label_bbox"],page) if item.get("label_bbox") is not None else None))
                clusters.append(ClusterDraft(cluster["name"].strip(), cluster["entity_id"], tuple(boxes),
                    SourceReference(page_number=number, bbox=bounds, source="codex:reviewed-cluster")))
            label_ids = [b.recognition_id+":label" for c in clusters for b in c.boxes]
            if len(set(label_ids)) != len(label_ids) or set(label_ids) & (ids|outside|node_ids):
                raise ValueError("Generated Label IDs conflict with existing entities")
            # References may be reassigned/cleared later in this same batch.
            reviewed_box_ids.update({patched_id} if local_patch else
                                    (b.recognition_id for c in inv.clusters for b in c.boxes))
            if local_patch:
                old_clusters = {c.recognition_id: c for c in inv.clusters}
                preserved = []
                for c in clusters:
                    old = old_clusters[c.recognition_id]
                    old_boxes = {b.recognition_id: b for b in old.boxes}
                    boxes = []
                    for b in c.boxes:
                        previous = old_boxes.get(b.recognition_id)
                        if previous is not None:
                            if b.recognition_id != patched_id:
                                b = previous
                            else:
                                changes = {field: getattr(b, field) for field in
                                           ("name", "label", "label_bbox") if field in patched_fields}
                                if "bbox" in patched_fields:
                                    changes.update(source=replace(previous.source, bbox=b.source.bbox,
                                        source="codex:reviewed-label-box"), cab_match=None)
                                b = replace(previous, **changes)
                        boxes.append(b)
                    preserved.append(replace(old, boxes=tuple(boxes)))
                clusters = preserved
            inv = replace(inv, clusters=tuple(clusters))
            if not local_patch:
                reviewed_box_ids.update(b.recognition_id for c in clusters for b in c.boxes)
            if op.get("node_entity_id"):
                key = op["node_entity_id"]
                if not any(n.recognition_id == key for n in inv.nodes):
                    raise CorrectionValidationError("Unknown Node on this page", page_number=number,
                                                    entity_id=key, field="node_entity_id")
                inv = replace(inv, nodes=tuple(replace(n, associated_box_id=op["added_box_id"],
                    cab_path=(), manual_fields=tuple(f for f in n.manual_fields if f != "cab_path"))
                    if n.recognition_id == key else n for n in inv.nodes))
            invs[index] = inv
            continue
        positions = [j for j,n in enumerate(inv.nodes) if n.recognition_id == op["entity_id"]]
        if len(positions) != 1:
            raise CorrectionValidationError("Unknown Node on this page", page_number=number,
                                            entity_id=op["entity_id"], field="entity_id")
        j = positions[0]
        node = inv.nodes[j]
        if op["op"] == "set_node_box":
            boxes = {b.recognition_id:b for c in inv.clusters for b in c.boxes}
            key = op["associated_box_id"]
            if key and key not in boxes:
                raise CorrectionValidationError(
                    "associated_box_id must identify a semantic Label-Box in this INV",
                    page_number=number, entity_id=node.recognition_id, field="associated_box_id",
                    reason_code="box_not_found_in_inv",
                )
            node = replace(node, associated_box_id=key, associated_box=boxes[key].name if key else "",
                           cab_path=(), cab_internal_path=(),
                           manual_fields=tuple(x for x in node.manual_fields if x != "cab_path"))
        elif op["op"] == "set_node_cab_path":
            if not node.associated_box_id:
                raise CorrectionValidationError(
                    "Assign a semantic Label-Box before specifying a CAB path",
                    page_number=number, entity_id=node.recognition_id, field="associated_box_id",
                )
            node = replace(node, cab_path=tuple(point(p) for p in op["points"]),
                           manual_fields=tuple(dict.fromkeys((*node.manual_fields,"cab_path"))))
        else:
            node = replace(node, cab_path=(), cab_internal_path=(),
                           manual_fields=tuple(x for x in node.manual_fields if x != "cab_path"))
        members = list(inv.nodes)
        members[j] = node
        invs[index] = replace(inv, nodes=tuple(members))
    for index, inv in enumerate(invs):
        if inv.page not in {op["page_number"] for op in operations if op["op"] not in {
                "set_continuation_layout", "clear_continuation_layout"}}:
            continue
        boxes = {b.recognition_id:b for c in inv.clusters for b in c.boxes}
        edited = {op["entity_id"] for op in operations
                  if op["op"] == "set_node_box" and op["page_number"] == inv.page}
        assigned = {}
        for node in inv.nodes:
            key = node.associated_box_id
            if not key:
                continue
            if key not in boxes:
                raise CorrectionValidationError(
                    "Removed Label-Boxes are still referenced; reassign/clear those Nodes in the same batch",
                    page_number=inv.page, entity_id=node.recognition_id, field="associated_box_id",
                    reason_code="box_still_referenced",
                )
            if key in assigned:
                entity_id = node.recognition_id if node.recognition_id in edited else assigned[key]
                raise CorrectionValidationError(
                    "A semantic Label-Box cannot be assigned to multiple Nodes",
                    page_number=inv.page, entity_id=entity_id, field="associated_box_id",
                    reason_code="box_already_assigned",
                )
            assigned[key] = node.recognition_id
        invs[index] = replace(inv, nodes=tuple(replace(n, associated_box=boxes[n.associated_box_id].name)
            if n.associated_box_id else n for n in inv.nodes))
    candidate = replace(result, pages=tuple(pages[p.page_number] for p in result.pages),
                        reviewed_tree=replace(result.reviewed_tree, invs=tuple(invs)))
    if reviewed_box_ids:
        from ...ai_statistics.element_recognition.issue_review import with_issues
        from ...ai_statistics.element_recognition.node_label import _normalize_name
        from ...ai_statistics.element_recognition.contracts import _issue_dict
        reviewed_box_ids.update(result.raw.get("reviewed_label_box_ids", ()))
        boxes = {b.recognition_id: b for inv in invs for c in inv.clusters for b in c.boxes}
        owners = {b.recognition_id: inv for inv in invs for c in inv.clusters for b in c.boxes}

        def resolved(issue):
            if issue.code != "lynx_provider_unavailable":
                return False
            if (issue.params.get("component") not in (None, "label_ocr")
                    or issue.params.get("error_type") not in (None, "missing_label")):
                return False
            occurrences = issue.params.get("occurrences") or (issue.params.get("detail", ""),)
            if not isinstance(occurrences, (list, tuple)):
                return False
            for occurrence in occurrences:
                match = re.fullmatch(r"Cluster (\d+) Box (\S+) has no unique readable label; review its spatial match\.",
                                     str(occurrence))
                if match is None:
                    return False
                key = f"p{issue.page_number}:cluster-box:p{issue.page_number}:region{match[1]}:box{match[2]}"
                if key not in reviewed_box_ids:
                    return False
                box = boxes.get(key)
                if box is None:
                    continue  # An explicitly removed duplicate no longer needs a label.
                owner = owners[key]
                labels = Counter(_normalize_name(b.label) for c in owner.clusters for b in c.boxes if b.label.strip())
                node_names = Counter(_normalize_name(n.name) for n in owner.nodes)
                label = _normalize_name(box.label)
                if not (label and labels[label] == 1 and node_names[label] == 1):
                    return False
            return True

        cleared = [i for i in candidate.all_issues if resolved(i)]
        candidate = replace(candidate, raw={**candidate.raw,
            "reviewed_label_box_ids": sorted(reviewed_box_ids),
            **({"resolved_execution_issues": [*candidate.raw.get("resolved_execution_issues", ()),
                *({**_issue_dict(i), "resolution": "Referenced Label-Boxes explicitly reviewed; labels uniquely match current Nodes or reviewed duplicates were removed."}
                  for i in cleared)]} if cleared else {}),
        })
        cleared_keys = {i.key for i in cleared}
        candidate = with_issues(candidate, [i for i in candidate.all_issues if i.key not in cleared_keys])
    return candidate


def _box_patch(op, inv, page):
    """Expand a local edit into the same validated, atomic Cluster replacement."""
    def bounds(box):
        if box is None:
            raise ValueError("Local Box edits require existing Cluster/Box geometry")
        return [box.x1/page.image_width, box.y1/page.image_height,
                box.x2/page.image_width, box.y2/page.image_height]

    clusters = [{"entity_id": c.recognition_id, "name": c.name, "bbox": bounds(c.source.bbox),
        "boxes": [{"entity_id": b.recognition_id, "name": b.name, "label": b.label,
                   "bbox": bounds(b.source.bbox),
                   **({"label_bbox": bounds(b.label_bbox)} if b.label_bbox else {})}
                  for b in c.boxes]} for c in inv.clusters]
    added = {}
    if op["op"] == "add_lynx_box":
        target = next((c for c in clusters if c["entity_id"] == op["cluster_id"]), None)
        if target is None:
            raise ValueError("Unknown semantic Cluster on this page")
        target["boxes"].append(op["box"])
        added = {"node_entity_id": op.get("node_entity_id"), "added_box_id": op["box"]["entity_id"]}
    else:
        matches = [(c, b) for c in clusters for b in c["boxes"] if b["entity_id"] == op["entity_id"]]
        if len(matches) != 1:
            raise ValueError("Unknown semantic Label-Box on this page")
        target, box = matches[0]
        if op["op"] == "delete_lynx_box":
            target["boxes"].remove(box)
        else:
            changes = {k: op[k] for k in ("name", "label", "bbox", "label_bbox") if k in op}
            if not changes:
                raise ValueError("Supply at least one Box field")
            box.update(changes)
    return {"op": "replace_lynx_clusters", "clusters": clusters, **added}
