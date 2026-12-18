"""Apply complete Cluster/Box evidence to Agent3's recognized Node/Tracker tree."""

from __future__ import annotations

from count_and_design.application.config import GeometryConfig

from dataclasses import replace
from math import hypot, isclose
import re
from statistics import median

from ....models.drawing_scale import DrawingScale
from ...ai.types import BoundingBox
from ...formatting import format_measurement, quantize_measurement
from ..models import BoxDraft, ClusterDraft, SourceReference
from .cab_contracts import LynxPageEvidence
from .cab_network import (
    CabNetwork,
    CabPath,
    box_center,
    cab_pixel_tolerance,
    cluster_boxes,
    deduplicate_boxes,
)
from .contracts import ElementDetection
from .geometry import group_rows, measured_row_pitch
from .issues import IssueCode, create_issue
from .reviewed_cab_path import ReviewedCabPathError, reviewed_path
from .lynx_routes import build_cab_layout, local_row_positions, row_crossings
from .lynx_rows import clear_lynx_entries, rebuild_lynx_rows


def _name_key(value: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", value.upper())


def _cab_network(segments, row_geometry, tolerance, snap, box_anchors):
    """Build one CAB graph for routing, reachability and measurements."""

    return CabNetwork(
        segments,
        _row_anchors(row_geometry),
        tolerance=tolerance,
        max_snap=snap,
        network_radius=snap * GeometryConfig.from_env().agent3_box_network_radius,
        box_anchors=box_anchors,
    )


def _trackers_by_node(nodes, detections):
    trackers = {node.recognition_id: [] for node in nodes}
    for detection in detections:
        if detection.kind == "Tracker" and detection.parent_id in trackers:
            trackers[detection.parent_id].append(detection)
    return trackers


def _node_row_geometry(nodes, trackers, segments, tolerance):
    geometry = {}
    for node in nodes:
        axis, groups, _ = group_rows([d.bbox for d in trackers[node.recognition_id]])
        crossings = row_crossings(node.source.bbox, axis, groups, segments, tolerance)
        geometry[node.recognition_id] = (axis, groups, crossings)
    return geometry


def _row_anchors(geometry):
    return (
        crossing.point for _, _, rows in geometry.values()
        for crossings in rows for crossing in crossings
    )


def _box_snap(bounds):
    return max(
        8.0,
        max((hypot(box.x2 - box.x1, box.y2 - box.y1) for box in bounds), default=0.0),
    )


def _box_projection(network, center):
    match = network.box_matches.get(center, {})
    if match.get("accepted") and match.get("route_status") not in {"unreachable", "ambiguous"}:
        return match["projection"]
    return None


def _box_layout(node, geometry, trackers, network, center):
    """Resolve the Box on the same graph used to measure its Node's Row route."""
    axis, groups, rows = geometry
    candidates = network.box_candidates.get(center, ())
    if not candidates:
        return None
    viable = []
    for attachment in candidates:
        network.attach_box(center, attachment)
        layout = build_cab_layout(node.source.bbox, axis, groups, trackers, rows, network, center)
        if layout is not None:
            viable.append((attachment, layout))
    if not viable:
        network.attach_box(center, candidates[0])
        network.box_matches[center]["route_status"] = "unreachable"
        return None
    # Compare actual Row coverage before the Box-to-CAB gap. Equal coverage
    # at indistinguishable distances on separate graph vertices needs review.
    best, layout = min(viable, key=lambda item: (-item[1].row_coverage, item[0].gap))
    if any(
        other.vertex != best.vertex and other_layout.row_coverage == layout.row_coverage
        and isclose(other.gap, best.gap)
        for other, other_layout in viable
    ):
        network.attach_box(center, best)
        network.box_vertices.pop(center)
        network.box_matches[center].update(accepted=False, route_status="ambiguous")
        return None
    network.attach_box(center, best)
    network.box_matches[center].update(route_status="reachable", row_coverage=layout.row_coverage)
    return layout


def _cab_row_issues(node, page_number):
    if "rows" in node.manual_fields:
        return []
    return [
        create_issue(
            IssueCode.CAB_ROW_UNREACHABLE,
            page_number=page_number,
            entity_id=row.recognition_id or node.recognition_id,
            bbox=row.source.bbox,
            name=node.name,
            row=row.name,
            node_entity_id=node.recognition_id,
            reason=(
                "classification_unavailable"
                if IssueCode.TRACKER_STRING_BALANCE_FAILED.value in node.issues
                else "geometry_or_polarity_unavailable"
            ),
        )
        for row in node.rows
        if not row.racking_entries
    ]


def _local_cab_review_issues(node, page_number):
    code = IssueCode.CAB_ROWS_FROM_LOCAL_GEOMETRY
    if "rows" in node.manual_fields or not any(
        code.value in row.issues and row.racking_entries for row in node.rows
    ):
        return []
    return [create_issue(
        code, page_number=page_number, entity_id=node.recognition_id,
        bbox=node.source.bbox, name=node.name,
    )]


def _apply_local_rows(node, geometry, trackers, definitions, network):
    if "rows" in node.manual_fields:
        return node
    axis, groups, crossings = geometry
    positions = local_row_positions(node.source.bbox, axis, groups, crossings, network)
    if not any(positions):
        return clear_lynx_entries(node)
    return rebuild_lynx_rows(node, trackers, definitions, positions, local=True)


def _apply_cab_layout(node, layout, path, axis, trackers, definitions, scale, pitch):
    node = rebuild_lynx_rows(
        node, trackers, definitions, layout.row_positions if layout else (),
        reverse_rows=layout.reverse_rows if layout else False,
    )
    special = layout.special_row if layout else None
    alignment_code = IssueCode.CAB_SPECIAL_ROW_UNALIGNED.value
    issues = tuple(code for code in node.issues if code != alignment_code)
    if special is None and "special_row" not in node.manual_fields:
        issues += (alignment_code,)

    across_rows = path.horizontal if axis == "y" else path.vertical
    updates = {
        "cab_path": path.points,
        "cab_internal_path": (
            layout.internal_path if layout and layout.external_path[0] == path.points[0] else ()
        ),
        "cab_status": "auto" if scale else "scale_missing",
        "special_row": special if special is not None else 0,
        "rows_crossed": quantize_measurement(across_rows / pitch) if pitch else None,
    }
    if scale:
        along_rows = path.vertical if axis == "y" else path.horizontal
        total, horizontal_ft, vertical_ft = _cab_length_expressions(
            across_rows, along_rows, scale.feet_per_pixel
        )
        updates.update(
            total_cab_length=total,
            total_horizontal_cab_length=horizontal_ft,
            total_vertical_cab_length=vertical_ft,
        )
    return replace(
        node, issues=issues,
        **{key: value for key, value in updates.items() if key not in node.manual_fields},
    )


def _cluster_region_frame(group, boxes, regions):
    """Return the expanded detection region(s) a Cluster's Boxes were read from.

    The preview patch and the paid model crop both render the expanded
    detection region, so the purple Cluster frame must use those same bounds
    instead of the tighter union of recognized Box/Label boxes. Returns None
    when no region owns a Box centre, letting the caller fall back to the
    visible geometry (for example, fixtures without region evidence).
    """

    if not regions:
        return None
    hits = []
    for index in group:
        center = box_center(boxes[index].bbox)
        for region in regions:
            if (
                region.x1 <= center[0] <= region.x2
                and region.y1 <= center[1] <= region.y2
            ):
                hits.append(region)
    if not hits:
        return None
    return BoundingBox(
        min(region.x1 for region in hits),
        min(region.y1 for region in hits),
        max(region.x2 for region in hits),
        max(region.y2 for region in hits),
    )


def prepare_lynx_page(page, inv, evidence: LynxPageEvidence, definitions, *, debug=None):
    """Match by name then document spatial order, never by shortest distance."""
    if debug is not None:
        from .lynx_debug import evidence_debug_dict

        debug["input"] = evidence_debug_dict(evidence)
        debug["processing_status"] = "input_recorded"
    # The recognizer and the preview rendering both consume the deduplicated
    # expanded regions, so the purple Cluster frame uses that same list.
    from .lynx_cluster_adapter import unique_regions

    render_regions = unique_regions(evidence.cluster_regions)
    inv = replace(inv, nodes=tuple(clear_lynx_entries(node) for node in inv.nodes))
    issues = [
        issue
        for issue in page.issues
        if issue.code
        not in {
            "unassigned_box",
            "node_has_no_box",
            "node_has_multiple_boxes",
            "single_row_box_position_ambiguous",
        }
    ]

    def issue(code, node=None, **params):
        issues.append(
            create_issue(
                code,
                page_number=page.page_number,
                entity_id=node.recognition_id if node else f"p{page.page_number}:lynx",
                bbox=node.source.bbox if node else None,
                **params,
            )
        )

    if (evidence.page_number, evidence.image_width, evidence.image_height) != (
        page.page_number,
        page.image_width,
        page.image_height,
    ):
        issue(IssueCode.PAGE_SCALE_COORDINATES_MISMATCH, page=page.page_number, frame="evidence")
        if debug is not None:
            debug["processing_status"] = "skipped_coordinate_mismatch"
        return replace(page, issues=tuple(issues)), inv, None
    boxes = deduplicate_boxes(evidence.boxes)
    diagnostics = {}
    for diagnostic in evidence.diagnostics:
        signature = (diagnostic.component, diagnostic.error_type, diagnostic.status_code)
        diagnostics.setdefault(signature, []).append(diagnostic.detail)
    for (component, error_type, status_code), occurrences in diagnostics.items():
        detail = occurrences[0]
        if len(occurrences) > 1:
            detail = f"{detail} (+{len(occurrences) - 1} more occurrences)"
        issues.append(create_issue(
            IssueCode.LYNX_PROVIDER_UNAVAILABLE,
            page_number=page.page_number,
            entity_id=(
                f"p{page.page_number}:provider:{component}:{error_type}:{status_code or ''}"
            ),
            detail=detail,
            component=component,
            error_type=error_type,
            status_code=status_code,
            occurrences=tuple(occurrences),
        ))
    missing = []
    if not evidence.cluster_regions:
        missing.append(("cluster", "Cluster regions"))
    if not boxes:
        missing.append(("label_box", "complete Label-Box results"))
    if not evidence.cab_segments:
        missing.append(("cab", "CAB model/segments"))
    for component, detail in missing:
        issues.append(create_issue(
            IssueCode.LYNX_PROVIDER_UNAVAILABLE,
            page_number=page.page_number,
            entity_id=f"p{page.page_number}:provider:{component}:missing_input",
            detail=detail,
            component=component,
            error_type="missing_input",
        ))
    trackers = _trackers_by_node(inv.nodes, page.detections)
    tolerance = cab_pixel_tolerance(page.image_width, page.image_height)
    snap = _box_snap(box.bbox for box in boxes)
    segments = evidence.cab_segments
    row_geometry = _node_row_geometry(inv.nodes, trackers, segments, tolerance)
    box_anchors = [box_center(box.bbox) for box in boxes]
    network = _cab_network(segments, row_geometry, tolerance, snap, box_anchors)
    assignments = {}
    assignment_methods = {}
    layouts = {}
    used = set()
    for bi, box in enumerate(boxes):
        if not box.label:
            continue
        matches = [
            ni for ni, node in enumerate(inv.nodes)
            if _name_key(node.name) == _name_key(box.label)
        ]
        if len(matches) == 1 and matches[0] not in assignments:
            ni = matches[0]
            node = inv.nodes[ni]
            layouts[ni] = _box_layout(
                node, row_geometry[node.recognition_id], trackers[node.recognition_id],
                network, box_anchors[bi],
            )
            assignments[ni] = bi
            assignment_methods[ni] = "same_name"
            used.add(bi)
    # Boxes: top-to-bottom then left-to-right. Nodes: left-to-right then top-to-bottom.
    ordered_nodes = sorted(
        (ni for ni, node in enumerate(inv.nodes) if node.source.bbox is not None),
        key=lambda ni: (inv.nodes[ni].source.bbox.x1, inv.nodes[ni].source.bbox.y1),
    )
    for bi, center in enumerate(box_anchors):
        if bi in used:
            continue
        for ni in ordered_nodes:
            if ni in assignments:
                continue
            node = inv.nodes[ni]
            layout = _box_layout(
                node, row_geometry[node.recognition_id], trackers[node.recognition_id], network, center,
            )
            if layout is not None:
                layouts[ni] = layout
                assignments[ni] = bi
                assignment_methods[ni] = "document_spatial_order"
                used.add(bi)
                break
        if bi not in used and network.box_candidates[center]:
            network.attach_box(center, network.box_candidates[center][0])
    grouping_debug = {} if debug is not None else None
    groups = cluster_boxes(boxes, evidence.cluster_regions, network, debug=grouping_debug)
    if debug is not None:
        debug["processing"] = {
            "cab_tolerance_pixels": network.tolerance,
            "max_snap_pixels": network.max_snap,
            "box_cab_policy": "node_row_route_coverage_then_nearest_segment",
            "box_cab_reach_pixels": network.network_radius,
            "measurement_start": "product_end_on_cab",
            "measurement_end": "box_cab_projection",
            "kept_box_ids": [box.box_id for box in boxes],
            "box_entity_ids": {box.box_id: f"p{page.page_number}:cluster-box:{box.box_id}"
                               for box in boxes},
            "box_cab_matches": [
                {
                    "box_id": box.box_id,
                    "center": box_center(box.bbox),
                    **network.box_matches.get(box_center(box.bbox), {"accepted": False, "reason": "no_cab_segments"}),
                    "snapped_point": network.points[network.box_vertices[box_center(box.bbox)]]
                    if box_center(box.bbox) in network.box_vertices else None,
                }
                for box in boxes
            ],
            "row_crossing_anchors": [
                {"node_id": node_id, "tracker_axis": axis,
                 "points": [[crossing.point for crossing in row] for row in rows]}
                for node_id, (axis, _, rows) in row_geometry.items()
            ],
            "clustering": grouping_debug,
        }
    clusters = []
    draft_boxes = {}
    for cluster_index, group in enumerate(groups, 1):
        cluster_name = f"Cluster{cluster_index}"
        box_drafts = []
        for box_index, index in enumerate(group, 1):
            box = boxes[index]
            box_id = f"p{page.page_number}:cluster-box:{box.box_id}"
            draft = BoxDraft(
                f"Box{box_index}",
                box_id,
                SourceReference(
                    page_number=page.page_number,
                    bbox=box.bbox,
                    confidence=box.confidence,
                    source="lynx:label-box",
                ),
                box.label,
                box.label_bbox,
                # Only an accepted match is a real attachment; the canvas draws
                # the connector so a reviewer can see where the Box landed.
                cab_match=_box_projection(network, box_center(box.bbox)),
            )
            draft_boxes[index] = (cluster_name, draft)
            box_drafts.append(draft)
        visible_boxes = [
            bbox
            for i in group
            for bbox in (boxes[i].bbox, boxes[i].label_bbox)
            if bbox is not None
        ]
        cluster_bbox = BoundingBox(
            min(bbox.x1 for bbox in visible_boxes),
            min(bbox.y1 for bbox in visible_boxes),
            max(bbox.x2 for bbox in visible_boxes),
            max(bbox.y2 for bbox in visible_boxes),
        )
        region_frame = _cluster_region_frame(group, boxes, render_regions)
        cluster_source_bbox = cluster_bbox if region_frame is None else region_frame
        clusters.append(
            ClusterDraft(
                cluster_name,
                f"p{page.page_number}:cluster:{cluster_index}",
                tuple(box_drafts),
                SourceReference(
                    page_number=page.page_number,
                    bbox=cluster_source_bbox,
                    source="lynx:cab-clustering",
                ),
            )
        )
    if debug is not None:
        debug["processing"]["node_box_matches"] = []
    scale = evidence.scale
    if scale and (
        scale.page_number != page.page_number
        or scale.image_width not in {0, page.image_width}
        or scale.image_height not in {0, page.image_height}
    ):
        issue(IssueCode.PAGE_SCALE_COORDINATES_MISMATCH, page=page.page_number, frame="scale")
        scale = None
    if scale is None:
        issue(IssueCode.PAGE_SCALE_MISSING, page=page.page_number)
    elif scale.pixels_per_inch is None:
        # The scale bar still yields feet per page pixel, so CAB lengths stay
        # measurable; only the physical feet-per-inch value needs the PDF size.
        issue(IssueCode.PAGE_PPI_MISSING, page=page.page_number)
    pitch = _median_row_pitch(trackers.values())
    nodes = []
    for ni, node in enumerate(inv.nodes):
        node = replace(
            node,
            annotations=tuple(
                annotation
                for annotation in node.annotations
                if annotation.label != "Box"
            ),
            issues=tuple(
                code
                for code in node.issues
                if code
                not in {
                    "node_has_no_box",
                    "node_has_multiple_boxes",
                    "single_row_box_position_ambiguous",
                }
            ),
        )
        bi = assignments.get(ni)
        node_trackers = trackers[node.recognition_id]
        geometry = row_geometry[node.recognition_id]
        layout = layouts.get(ni)
        if debug is not None:
            debug["processing"]["node_box_matches"].append({
                "node_id": node.recognition_id,
                "box_id": boxes[bi].box_id if bi is not None else None,
                "method": assignment_methods.get(ni, "unmatched"),
                "path_available": layout is not None,
                "row_route": layout.internal_path if layout else (),
            })
        if bi is not None:
            cluster_name, box = draft_boxes[bi]
            node = replace(
                node,
                associated_box=f"{cluster_name}/{box.name}",
                associated_box_id=box.recognition_id,
            )
        if layout is None:
            status, code = (
                ("unmatched", IssueCode.NODE_BOX_UNMATCHED) if bi is None
                else ("unreachable", IssueCode.CAB_PATH_UNREACHABLE)
            )
            issue(code, node, name=node.name)
            node = _apply_local_rows(node, geometry, node_trackers, definitions, network)
            issues.extend(_local_cab_review_issues(node, page.page_number))
            nodes.append(replace(node, cab_status=status))
            continue
        node = _apply_cab_layout(
            node, layout, CabPath.from_points(layout.external_path),
            geometry[0], node_trackers, definitions, scale, pitch,
        )
        if IssueCode.CAB_SPECIAL_ROW_UNALIGNED.value in node.issues:
            issue(IssueCode.CAB_SPECIAL_ROW_UNALIGNED, node, name=node.name)
        issues.extend(_cab_row_issues(node, page.page_number))
        nodes.append(node)
    for bi in range(len(boxes)):
        if bi not in used:
            cluster_name, box = draft_boxes[bi]
            issues.append(
                create_issue(
                    IssueCode.BOX_NODE_UNMATCHED,
                    page_number=page.page_number,
                    entity_id=box.recognition_id,
                    bbox=box.source.bbox,
                    name=f"{cluster_name}/{box.name}",
                )
            )
    detections = [d for d in page.detections if d.kind != "Box"]
    for cluster in clusters:
        detections.append(
            ElementDetection(
                cluster.recognition_id,
                "Cluster",
                1.0,
                cluster.source.bbox,
                page.page_number,
                label=cluster.name,
                source="lynx:cab-clustering",
            )
        )
        for box in cluster.boxes:
            detections.append(
                ElementDetection(
                    box.recognition_id,
                    "Box",
                    1.0,
                    box.source.bbox,
                    page.page_number,
                    parent_id=cluster.recognition_id,
                    label=box.name,
                    source="lynx:label-box",
                )
            )
            if box.label_bbox:
                detections.append(
                    ElementDetection(
                        box.recognition_id + ":label",
                        "Label",
                        1.0,
                        box.label_bbox,
                        page.page_number,
                        parent_id=box.recognition_id,
                        label=box.label,
                        source="lynx:label-box",
                    )
                )
    codes = {}
    for item in issues:
        codes.setdefault(item.entity_id, []).append(item.code)
    nodes = [
        replace(
            node,
            issues=tuple(
                dict.fromkeys((*node.issues, *codes.get(node.recognition_id, ())))
            ),
        )
        for node in nodes
    ]
    detections = [
        replace(d, issues=tuple(codes.get(d.entity_id, d.issues))) for d in detections
    ]
    if debug is not None:
        debug["processing_status"] = "completed"
    return (
        replace(
            page,
            detections=tuple(detections),
            issues=tuple(issues),
            cab_segments=tuple(segments),
            region_images=evidence.region_images,
            scale_bbox=evidence.scale_region if evidence.scale is not None else None,
        ),
        replace(
            inv, nodes=tuple(nodes), clusters=tuple(clusters),
            rtr_distance_ft=_pitch_in_feet(pitch, scale),
        ),
        scale,
    )


def remeasurement_geometry(inv, page, boxes, *, target_node_ids=None):
    """Build the same Row anchors and CAB network for measurement and diagnosis."""
    trackers = _trackers_by_node(inv.nodes, page.detections)
    tolerance = cab_pixel_tolerance(page.image_width, page.image_height)
    snap = _box_snap(box.source.bbox for box in boxes.values() if box.source.bbox is not None)
    targets = [
        node for node in inv.nodes
        if target_node_ids is None or node.recognition_id in target_node_ids
    ]
    row_geometry = _node_row_geometry(targets, trackers, page.cab_segments, tolerance)
    box_anchors = [box_center(box.source.bbox) for box in boxes.values() if box.source.bbox is not None]
    network = _cab_network(
        page.cab_segments, row_geometry, tolerance, snap, box_anchors,
    )
    for node in targets:
        box = boxes.get(node.associated_box_id)
        if box is not None and box.source.bbox is not None:
            _box_layout(
                node, row_geometry[node.recognition_id], trackers[node.recognition_id],
                network, box_center(box.source.bbox),
            )
    return trackers, row_geometry, network, snap


def remeasure_lynx_inv(inv, page, scale, definitions, *, target_node_ids=None):
    """Recompute routes after relation/scale edits, retaining manual fields."""
    boxes = {
        box.recognition_id: box for cluster in inv.clusters for box in cluster.boxes
    }
    trackers, row_geometry, network, _ = remeasurement_geometry(
        inv, page, boxes, target_node_ids=target_node_ids,
    )
    inv_pitch = _median_row_pitch(trackers.values())
    box_matches = {}
    nodes = []
    for node in inv.nodes:
        if node.recognition_id not in row_geometry:
            nodes.append(node)
            continue
        geometry = row_geometry[node.recognition_id]
        node_trackers = trackers[node.recognition_id]
        box = boxes.get(node.associated_box_id)
        has_geometry = box is not None and box.source.bbox is not None and node.source.bbox is not None
        manual_path = "cab_path" in node.manual_fields
        if not has_geometry and manual_path:
            raise ReviewedCabPathError(
                "Reviewed CAB path lost its semantic Node/Box; clear the path or repair the association",
                node, page,
            )

        if has_geometry:
            axis, groups, rows = geometry
            center = box_center(box.source.bbox)
            layout = build_cab_layout(
                node.source.bbox, axis, groups, node_trackers, rows, network, center
            )
            box_matches[box.recognition_id] = _box_projection(network, center)
            path = CabPath.from_points(layout.external_path) if layout else None
            if manual_path:
                starts = [crossing.point for crossings in rows for crossing in crossings]
                if layout:
                    starts.append(layout.external_path[0])
                path = reviewed_path(node, box, page, starts)
                box_matches[box.recognition_id] = path.points[-1]
            if path is not None:
                nodes.append(_apply_cab_layout(
                    node, layout, path, axis, node_trackers, definitions, scale, inv_pitch
                ))
                continue

        status = "unreachable"
        if not has_geometry:
            status = "manual" if box and box.manual else "unmatched"
        empty = {
            "cab_path": (),
            "cab_internal_path": (),
            "cab_status": status,
            "total_cab_length": "",
            "total_horizontal_cab_length": "",
            "total_vertical_cab_length": "",
            "rows_crossed": None,
            "special_row": 0,
        }
        nodes.append(replace(
            _apply_local_rows(node, geometry, node_trackers, definitions, network),
            issues=tuple(code for code in node.issues if code != IssueCode.CAB_SPECIAL_ROW_UNALIGNED.value),
            **{key: value for key, value in empty.items() if key not in node.manual_fields},
        ))
    clusters = tuple(
        replace(cluster, boxes=tuple(
            replace(box, cab_match=box_matches[box.recognition_id])
            if box.recognition_id in box_matches else box
            for box in cluster.boxes
        ))
        for cluster in inv.clusters
    )
    return replace(
        inv, nodes=tuple(nodes), clusters=clusters,
        rtr_distance_ft=_pitch_in_feet(inv_pitch, scale),
    )


def _pitch_in_feet(pitch: float | None, scale: DrawingScale | None) -> float | None:
    return pitch * scale.feet_per_pixel if pitch and scale else None


def _median_row_pitch(tracker_groups):
    """Use one sample per measurable LBD so isolated errors have limited influence."""
    pitches = [
        pitch for trackers in tracker_groups
        if (pitch := measured_row_pitch([d.bbox for d in trackers])) is not None
    ]
    return median(pitches) if pitches else None


def _cab_length_expressions(horizontal, vertical, feet_per_pixel):
    """Round both CAB directions first, then derive the total from them.

    Rounding each raw measurement independently can leave the displayed total
    one display unit away from the displayed horizontal plus vertical length.
    Summing the already-rounded parts makes the three CAB Route fields an exact
    literal sum instead of relying on a save-time tolerance.
    """

    horizontal_ft = quantize_measurement(horizontal * feet_per_pixel)
    vertical_ft = quantize_measurement(vertical * feet_per_pixel)
    total_ft = quantize_measurement(horizontal_ft + vertical_ft)
    return (
        _feet(total_ft),
        _feet(horizontal_ft),
        _feet(vertical_ft),
    )


def _feet(value):
    # Length expressions carry decimal literals, not scientific notation, and the
    # review UI shows two decimals, so a measured length never keeps more.
    return format_measurement(value) + "ft"


def refresh_lynx_issues(result, definitions=()):
    """Refresh relation/measurement issues and drawing objects after manual edits."""
    if result.reviewed_tree.project_type != "LYNX":
        return result
    from .issue_review import with_issues

    result = replace(result, reviewed_tree=replace(result.reviewed_tree, invs=tuple(
        replace(inv, nodes=tuple(clear_lynx_entries(node, keep_local=True) if not node.cab_path else node
                                 for node in inv.nodes))
        for inv in result.reviewed_tree.invs
    )))

    dynamic = {
        code.value
        for code in (
            IssueCode.NODE_HAS_NO_BOX,
            IssueCode.NODE_HAS_MULTIPLE_BOXES,
            IssueCode.UNASSIGNED_BOX,
            IssueCode.SINGLE_ROW_BOX_POSITION_AMBIGUOUS,
            IssueCode.NODE_BOX_UNMATCHED,
            IssueCode.BOX_NODE_UNMATCHED,
            IssueCode.CAB_PATH_UNREACHABLE,
            IssueCode.PAGE_SCALE_MISSING,
            IssueCode.PAGE_PPI_MISSING,
            IssueCode.CAB_ROW_UNREACHABLE,
            IssueCode.CAB_ROWS_FROM_LOCAL_GEOMETRY,
            IssueCode.CAB_SPECIAL_ROW_UNALIGNED,
        )
    }
    issues = [
        issue
        for issue in result.all_issues
        if issue.code not in dynamic
    ]
    pages = []
    for page in result.pages:
        inv = next(
            (inv for inv in result.reviewed_tree.invs if inv.page == page.page_number),
            None,
        )
        if inv is None:
            pages.append(page)
            continue
        scale = next(
            (
                scale
                for scale in result.reviewed_tree.page_scales
                if scale.page_number == page.page_number
            ),
            None,
        )
        if scale is None:
            issues.append(
                create_issue(
                    IssueCode.PAGE_SCALE_MISSING,
                    page_number=page.page_number,
                    entity_id=f"p{page.page_number}:lynx",
                    page=page.page_number,
                )
            )
        elif scale.pixels_per_inch is None:
            issues.append(
                create_issue(
                    IssueCode.PAGE_PPI_MISSING,
                    page_number=page.page_number,
                    entity_id=f"p{page.page_number}:lynx",
                    page=page.page_number,
                )
            )
        box_ids = {
            box.recognition_id for cluster in inv.clusters for box in cluster.boxes
        }
        used = set()
        for node in inv.nodes:
            # A Node without a Box relation or without a CAB route already
            # carries that cause below; repeating it for every Row of the Node
            # buries the real problem under one message per Row.
            if node.cab_path:
                issues.extend(_cab_row_issues(node, page.page_number))
                if (
                    "special_row" not in node.manual_fields
                    and IssueCode.CAB_SPECIAL_ROW_UNALIGNED.value in node.issues
                ):
                    issues.append(create_issue(
                        IssueCode.CAB_SPECIAL_ROW_UNALIGNED,
                        page_number=page.page_number,
                        entity_id=node.recognition_id,
                        bbox=node.source.bbox,
                        name=node.name,
                    ))
            else:
                issues.extend(_local_cab_review_issues(node, page.page_number))
            if node.associated_box_id not in box_ids:
                issues.append(
                    create_issue(
                        IssueCode.NODE_BOX_UNMATCHED,
                        page_number=page.page_number,
                        entity_id=node.recognition_id,
                        bbox=node.source.bbox,
                        name=node.name,
                    )
                )
            elif node.cab_status == "unreachable":
                issues.append(
                    create_issue(
                        IssueCode.CAB_PATH_UNREACHABLE,
                        page_number=page.page_number,
                        entity_id=node.recognition_id,
                        bbox=node.source.bbox,
                        name=node.name,
                    )
                )
            used.add(node.associated_box_id)
        detections = [
            d for d in page.detections if d.kind not in {"Box", "Cluster", "Label"}
        ]
        for cluster in inv.clusters:
            if cluster.source.bbox:
                detections.append(
                    ElementDetection(
                        cluster.recognition_id,
                        "Cluster",
                        1.0,
                        cluster.source.bbox,
                        page.page_number,
                        label=cluster.name,
                        source="lynx:review",
                    )
                )
            for box in cluster.boxes:
                if box.source.bbox:
                    detections.append(
                        ElementDetection(
                            box.recognition_id,
                            "Box",
                            1.0,
                            box.source.bbox,
                            page.page_number,
                            parent_id=cluster.recognition_id,
                            label=box.name,
                            source="lynx:review",
                        )
                    )
                if box.label_bbox:
                    detections.append(
                        ElementDetection(
                            box.recognition_id + ":label",
                            "Label",
                            1.0,
                            box.label_bbox,
                            page.page_number,
                            parent_id=box.recognition_id,
                            label=box.label,
                            source="lynx:review",
                        )
                    )
                if box.recognition_id not in used:
                    issues.append(
                        create_issue(
                            IssueCode.BOX_NODE_UNMATCHED,
                            page_number=page.page_number,
                            entity_id=box.recognition_id,
                            bbox=box.source.bbox,
                            name=f"{cluster.name}/{box.name}",
                        )
                    )
        pages.append(replace(page, detections=tuple(detections)))
    return with_issues(replace(result, pages=tuple(pages)), issues)
