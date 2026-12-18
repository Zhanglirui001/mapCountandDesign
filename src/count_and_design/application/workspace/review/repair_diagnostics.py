"""Read-only explanations using the production CAB network and continuation view."""

from collections import Counter
from math import hypot

from ...ai_statistics.element_recognition.continuation import measurement_view
from ...ai_statistics.element_recognition.cab_network import box_center
from ...ai_statistics.element_recognition.lynx_routes import build_cab_layout
from ...ai_statistics.element_recognition.lynx_service import _name_key, remeasurement_geometry


def _components(network):
    membership = {}
    component = 0
    for start in network.edges:
        if start in membership:
            continue
        pending = [start]
        membership[start] = component
        while pending:
            for neighbor in network.edges[pending.pop()]:
                if neighbor not in membership:
                    membership[neighbor] = component
                    pending.append(neighbor)
        component += 1
    return membership


def _route(node, box, geometry):
    if node.source.bbox is None or box.source.bbox is None:
        return {"reason": "geometry_missing", "causes": ["geometry_missing"]}
    trackers, rows, network, snap = geometry
    if not network.segments:
        return {"reason": "no_cab_segments", "causes": ["no_cab_segments"]}
    axis, groups, crossings = rows[node.recognition_id]
    center = box_center(box.source.bbox)
    source = network.box_vertices.get(center)
    anchor = network.box_matches.get(center)
    entry_points = tuple(dict.fromkeys(
        crossing.point for row in crossings for crossing in row
        if crossing.point in network.anchors
    ))
    entries = [network.anchors[point] for point in entry_points]
    causes = []
    if source is None:
        causes.append(
            "ambiguous_route" if anchor and anchor.get("route_status") == "ambiguous"
            else "box_not_on_network"
        )
    if not entries:
        causes.append("node_not_on_network")
    membership = _components(network)
    if not causes:
        if not any(membership[source] == membership[p] for p in entries):
            causes.append("disconnected_components")
        elif build_cab_layout(
            node.source.bbox, axis, groups, trackers[node.recognition_id], crossings, network, center,
        ) is None:
            causes.append("ambiguous_route")
    if anchor is not None:
        segment = network.segments[anchor["segment_index"]]
        anchor = {**anchor, "segment_index_space": "measurement_view_not_source_edit_indices",
                  "segment_start": list(segment.start), "segment_end": list(segment.end)}
    return {"reason": causes[0] if causes else "reachable", "causes": causes,
            "box_anchor": anchor,
            "node_entry_points": [list(point) for point in entry_points],
            "box_component": membership.get(source),
            "node_components": sorted({membership[p] for p in entries}),
            "snap_pixels": snap, "box_network_radius_pixels": network.network_radius}


def box_candidates(inv, node):
    """Eligibility is structural; label hints do not invent a routing decision."""
    boxes = [b for c in inv.clusters for b in c.boxes]
    labels = Counter(_name_key(b.label) for b in boxes if _name_key(b.label))
    names = Counter(_name_key(n.name) for n in inv.nodes)
    candidates = []
    for box in boxes:
        owners = [n.recognition_id for n in inv.nodes
                  if n.associated_box_id == box.recognition_id and n is not node]
        exclusions = []
        if owners:
            exclusions.append("assigned_to_other_node")
        if box.source.bbox is None:
            exclusions.append("box_geometry_missing")
        label, name = _name_key(box.label), _name_key(node.name)
        match = ("empty" if not label else "different" if label != name else
                 "ambiguous" if labels[label] != 1 or names[name] != 1 else "unique_match")
        a, b = node.source.bbox, box.source.bbox
        gap = hypot((a.x1+a.x2-b.x1-b.x2)/2, (a.y1+a.y2-b.y1-b.y2)/2) if a and b else None
        candidates.append({"entity_id": box.recognition_id, "name": box.name, "label": box.label,
            "can_assign": not exclusions, "exclusion_reasons": exclusions, "assigned_node_ids": owners,
            "label_match": match, "center_distance_pixels": gap, "route_evaluation": "not_evaluated"})
    return sorted(candidates, key=lambda c: (not c["can_assign"], c["label_match"] != "unique_match",
                  c["center_distance_pixels"] if c["center_distance_pixels"] is not None else float("inf"), c["entity_id"]))


def repair_diagnostics(result, *, node_ids=None, page_numbers=None, include_candidates=False):
    if result.reviewed_tree.project_type != "LYNX":
        return []
    diagnostics = []
    for inv in result.reviewed_tree.invs:
        selected = [n for n in inv.nodes if (node_ids is None or n.recognition_id in node_ids)
                    and (page_numbers is None or n.source.page_number in page_numbers)]
        boxes = {b.recognition_id: b for c in inv.clusters for b in c.boxes}
        projected_nodes = None
        geometry = None
        view_error = None
        for node in selected:
            box = boxes.get(node.associated_box_id)
            if box is None:
                route = {"reason": "box_unassigned" if not node.associated_box_id else "box_reference_missing",
                         "causes": ["box_unassigned" if not node.associated_box_id else "box_reference_missing"]}
            elif node.source.bbox is None or box.source.bbox is None:
                route = {"reason": "geometry_missing", "causes": ["geometry_missing"]}
            elif node.cab_path and node.cab_status in {"auto", "manual", "scale_missing"}:
                # Healthy stored paths need no second expensive network build.
                route = {"reason": "reachable", "causes": [], "basis": "current_measured_path"}
            else:
                if projected_nodes is None and view_error is None:
                    try:
                        working, page = measurement_view(result, inv)
                    except (ValueError, KeyError, StopIteration) as exc:
                        view_error = str(exc) or "Reference page is unavailable"
                    else:
                        projected_nodes = {n.recognition_id: n for n in working.nodes}
                        geometry = remeasurement_geometry(working, page, boxes)
                if view_error is not None:
                    route = {"reason": "geometry_unavailable", "causes": ["geometry_unavailable"], "detail": view_error}
                else:
                    route = _route(projected_nodes[node.recognition_id], box, geometry)
            item = {"entity_id": node.recognition_id, "page_number": node.source.page_number,
                    "associated_box_id": node.associated_box_id, "cab_status": node.cab_status,
                    "coordinates": "recognition_pixels_on_reference_page", **route}
            if include_candidates or route["reason"] != "reachable":
                item["box_candidates"] = box_candidates(inv, node)
            diagnostics.append(item)
    return diagnostics
