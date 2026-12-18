"""Explicit cross-page similarity views. Original detections are never moved."""

from dataclasses import replace
from math import hypot, isfinite

from ...ai.types import BoundingBox


def mapping(part,width,height):
    sw,sh = part["image_width"],part["image_height"]
    a,b,c,d = part["source_line"]
    u,v,w,z = part["reference_line"]
    a,b,c,d = a*sw,b*sh,c*sw,d*sh
    u,v,w,z = u*width,v*height,w*width,z*height
    sx,sy,tx,ty = c-a,d-b,w-u,z-v
    denominator = sx*sx+sy*sy
    if denominator <= 1e-9 or tx*tx+ty*ty <= 1e-9:
        raise ValueError("Continuation boundaries must have nonzero length")
    real,imag = (tx*sx+ty*sy)/denominator,(ty*sx-tx*sy)/denominator
    if not all(isfinite(x) for x in (real,imag)) or hypot(real,imag) <= 1e-9:
        raise ValueError("Invalid continuation similarity transform")
    return lambda x,y:(u+real*(x-a)-imag*(y-b),v+imag*(x-a)+real*(y-b))


def consumed_trackers(result):
    return {key: target for target, layout in result.raw.get("matchline_layouts", {}).items()
            if layout.get("type") == "continuation"
            for part in layout["parts"] for key in part["tracker_ids"]}


def inputs(result, node, layout):
    pages = {p.page_number:p for p in result.pages}
    page = pages[node.source.page_number]
    if (page.image_width,page.image_height)!=(layout["image_width"],layout["image_height"]):
        raise ValueError("Continuation reference page dimensions changed; clear or update the mapping")
    trackers = {d.entity_id:d for d in page.detections if d.kind == "Tracker" and d.parent_id == node.recognition_id}
    boxes = [d for d in page.detections if d.kind == "Box" and d.parent_id == node.recognition_id]
    for part in layout["parts"]:
        source = pages.get(part["page_number"])
        if source is None or (source.image_width,source.image_height) != (part["image_width"],part["image_height"]):
            raise ValueError("Continuation source page/dimensions changed; clear or update the mapping")
        detections = {d.entity_id:d for d in source.detections if d.kind == "Tracker"}
        for key in part["tracker_ids"]:
            detection = detections.get(key)
            if detection is None or detection.parent_id not in ("",node.recognition_id):
                raise ValueError("Continuation Tracker is missing or owned by another Node; unassign it explicitly first")
            if source.page_number != node.source.page_number and detection.parent_id:
                raise ValueError("Cross-page continuation Trackers must be unassigned at their original page")
            trackers[key] = detection
    return list(trackers.values()), boxes


def project(trackers, boxes, layout):
    from .matchline import MatchlineGeometry
    originals = {d.entity_id:d for d in trackers}
    projected = dict(originals)
    used = set()
    seams = {}
    width,height = layout["image_width"],layout["image_height"]
    for part in layout["parts"]:
        sw,sh = part["image_width"],part["image_height"]
        a,b,c,d = part["source_line"]
        a,b,c,d = a*sw,b*sh,c*sw,d*sh
        u,v,w,z = part["reference_line"]
        u,v,w,z = u*width,v*height,w*width,z*height
        transform = mapping(part,width,height)
        region = part["source_region"]
        region = BoundingBox(region[0]*sw,region[1]*sh,region[2]*sw,region[3]*sh)
        # Evidence must identify the actual seam, not arbitrary two-point calibration.
        edge_tolerance = max(2.,max(sw,sh)*.001)
        if not (region.x1-edge_tolerance <= a <= region.x2+edge_tolerance
                and region.y1-edge_tolerance <= b <= region.y2+edge_tolerance
                and region.x1-edge_tolerance <= c <= region.x2+edge_tolerance
                and region.y1-edge_tolerance <= d <= region.y2+edge_tolerance):
            raise ValueError("Continuation seam must be inside its reviewed source region")
        for key in part["tracker_ids"]:
            if key in used or key not in originals:
                raise ValueError("Continuation Tracker IDs must exist and cannot be reused")
            used.add(key)
            source = originals[key]
            if source.page_number != part["page_number"]:
                raise ValueError("Continuation Tracker page mismatch")
            box = source.bbox
            if not (region.x1 <= box.x1 <= box.x2 <= region.x2 and region.y1 <= box.y1 <= box.y2 <= region.y2):
                raise ValueError("Continuation Tracker lies outside the inspected source region")
            corners = [transform(x,y) for x in (box.x1,box.x2) for y in (box.y1,box.y2)]
            projected[key] = replace(source,bbox=BoundingBox(min(p[0] for p in corners),min(p[1] for p in corners),
                max(p[0] for p in corners),max(p[1] for p in corners)))
            seams[key] = (u,v,w,z)
    sources = {key:(key,) for key in originals}
    removed,pair_ids = set(),set()
    for left,right in layout.get("tracker_pairs",[]):
        if left not in projected or right not in seams or left in used or left == right or {left,right}&pair_ids:
            raise ValueError("Continuation pairs require distinct reference then continuation Trackers")
        pair_ids.update((left,right))
        a,b = projected[left].bbox,projected[right].bbox
        u,v,w,z = seams[right]
        dx,dy = w-u,z-v
        length = hypot(dx,dy)
        normal = (-dy/length,dx/length)
        tangent = (dx/length,dy/length)
        def extents(box,axis):
            values = [(x-u)*axis[0]+(y-v)*axis[1] for x in (box.x1,box.x2) for y in (box.y1,box.y2)]
            return min(values),max(values)
        na,nb = extents(a,normal),extents(b,normal)
        ta,tb = extents(a,tangent),extents(b,tangent)
        tolerance = max(2.,min(ta[1]-ta[0],tb[1]-tb[0])*.5)
        if (min(abs(x) for x in na) > tolerance or min(abs(x) for x in nb) > tolerance
                or min(ta[1],tb[1])-max(ta[0],tb[0]) < .8*max(ta[1]-ta[0],tb[1]-tb[0])
                or (sum(na)*sum(nb) > tolerance*tolerance)):
            raise ValueError("Paired fragments must touch and align on opposite sides of the verified seam")
        projected[left] = replace(projected[left],bbox=BoundingBox(min(a.x1,b.x1),min(a.y1,b.y1),max(a.x2,b.x2),max(a.y2,b.y2)))
        sources[left] = (left,right)
        removed.add(right)
    return MatchlineGeometry(tuple(projected[k] for k in originals if k not in removed),tuple(boxes),
                             {k:v for k,v in sources.items() if k not in removed})


def measurement_view(result, inv):
    """Read-only virtual geometry shared by CAB measurement and diagnostics."""
    from .matchline import node_geometry
    from .cab_contracts import CabSegment
    pages = {p.page_number:p for p in result.pages}
    page = pages[inv.page]
    detections = list(page.detections)
    segments = list(page.cab_segments)
    working = []
    for node in inv.nodes:
        layout = result.raw.get("matchline_layouts",{}).get(node.recognition_id)
        if not layout or layout.get("type") != "continuation":
            working.append(node)
            continue
        geometry = node_geometry(result,node)
        detections = [d for d in detections if not (d.kind=="Tracker" and d.parent_id==node.recognition_id)]
        detections.extend(replace(d,parent_id=node.recognition_id) for d in geometry.trackers)
        for part in layout["parts"]:
            transform = mapping(part,page.image_width,page.image_height)
            source = pages[part["page_number"]]
            for index in part.get("cab_segment_indices",[]):
                if index >= len(source.cab_segments):
                    raise ValueError("Continuation CAB segment index is stale/out of range")
                segment = source.cab_segments[index]
                region = part["source_region"]
                for x,y in (segment.start,segment.end):
                    if not (region[0]*source.image_width <= x <= region[2]*source.image_width
                            and region[1]*source.image_height <= y <= region[3]*source.image_height):
                        raise ValueError("Continuation CAB segment lies outside its inspected region")
                segments.append(CabSegment(transform(*segment.start),transform(*segment.end)))
        # Bounds must be in the measurement coordinate system as well. A Node
        # wholly in a continuation view must not retain its original-view frame.
        boxes = [d.bbox for d in geometry.trackers]
        moved = {key for part in layout["parts"] for key in part["tracker_ids"]}
        local = [d for d in page.detections if d.kind == "Tracker"
                 and d.parent_id == node.recognition_id and d.entity_id not in moved]
        frame = node.source.bbox
        if frame and local:
            boxes.append(frame)
        if frame:
            for part in layout["parts"]:
                if part["page_number"] != page.page_number or not part["tracker_ids"]:
                    continue
                originals = [d for d in page.detections if d.entity_id in part["tracker_ids"]]
                if not originals or not all(frame.x1 <= d.bbox.x1 <= d.bbox.x2 <= frame.x2
                        and frame.y1 <= d.bbox.y1 <= d.bbox.y2 <= frame.y2 for d in originals):
                    continue
                region = part["source_region"]
                x1,y1 = max(frame.x1,region[0]*page.image_width),max(frame.y1,region[1]*page.image_height)
                x2,y2 = min(frame.x2,region[2]*page.image_width),min(frame.y2,region[3]*page.image_height)
                transform = mapping(part,page.image_width,page.image_height)
                corners = [transform(x,y) for x in (x1,x2) for y in (y1,y2)]
                boxes.append(BoundingBox(min(x for x,y in corners),min(y for x,y in corners),
                                         max(x for x,y in corners),max(y for x,y in corners)))
        if not boxes:
            working.append(node)
            continue
        bounds = BoundingBox(min(b.x1 for b in boxes),min(b.y1 for b in boxes),max(b.x2 for b in boxes),max(b.y2 for b in boxes))
        working.append(replace(node,source=replace(node.source,bbox=bounds)))
    segments = tuple(dict.fromkeys(segments))
    return replace(inv, nodes=tuple(working)), replace(page, detections=tuple(detections), cab_segments=segments)


def remeasure(result,inv,scale,definitions):
    """Construct a calculation-only page; retain every source entity/coordinate."""
    from .lynx_service import remeasure_lynx_inv
    working, page = measurement_view(result, inv)
    calculated = remeasure_lynx_inv(working, page, scale, definitions)
    return replace(calculated,nodes=tuple(replace(n,source=original.source) for n,original in zip(calculated.nodes,inv.nodes)))
