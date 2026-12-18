"""Opt-in, evidence-confirmed same-page MATCHLINE coordinates.

Source detections are immutable. Only a virtual geometry view is translated;
fragment pairs are explicit and never inferred from counts or proximity alone.
"""

from dataclasses import dataclass, replace
from math import isfinite

from ...ai.types import BoundingBox


LAYOUTS_KEY = "matchline_layouts"


@dataclass(frozen=True)
class MatchlineGeometry:
    trackers: tuple
    boxes: tuple
    source_ids: dict[str, tuple[str, ...]]


def node_geometry(result, node):
    page = next(p for p in result.pages if p.page_number == node.source.page_number)
    trackers = [d for d in page.detections if d.kind == "Tracker" and d.parent_id == node.recognition_id]
    boxes = [d for d in page.detections if d.kind == "Box" and d.parent_id == node.recognition_id]
    layout = result.raw.get(LAYOUTS_KEY, {}).get(node.recognition_id)
    if layout and layout.get("type") == "continuation":
        from .continuation import inputs
        trackers,boxes = inputs(result,node,layout)
    return project_geometry(trackers, boxes, layout)


def project_geometry(trackers, boxes, layout=None):
    if layout and layout.get("type") == "continuation":
        from .continuation import project
        return project(trackers,boxes,layout)
    sources = {d.entity_id: (d.entity_id,) for d in trackers}
    if layout is None:
        return MatchlineGeometry(tuple(trackers), tuple(boxes), sources)
    if layout.get("matchline_confirmed") is not True:
        raise ValueError("MATCHLINE must be explicitly confirmed from original evidence")
    for key in ("reference_label", "continuation_label"):
        if "MATCHLINE" not in "".join(str(layout.get(key, "")).upper().split()):
            raise ValueError("Both continuation captions must explicitly identify MATCHLINE")
    width, height = layout["image_width"], layout["image_height"]
    if width <= 0 or height <= 0:
        raise ValueError("Invalid MATCHLINE image dimensions")

    def coordinates(key, region=False):
        values = layout[key]
        if len(values) != 4 or any(isinstance(v, bool) or not isinstance(v, (int, float))
                                    or not isfinite(v) or not 0 <= v <= 1 for v in values):
            raise ValueError("MATCHLINE coordinates must be normalized xyxy")
        x1, y1, x2, y2 = values
        invalid = ((x1 >= x2 or y1 >= y2) if region
                   else (x1 > x2 or y1 > y2 or (x1 == x2) == (y1 == y2)))
        if invalid:
            raise ValueError("MATCHLINE requires positive regions and axis-aligned, nonzero lines")
        return BoundingBox(x1 * width, y1 * height, x2 * width, y2 * height)

    ref = coordinates("reference_line")
    cont = coordinates("continuation_line")
    ref_region = coordinates("reference_region", True)
    cont_region = coordinates("continuation_region", True)
    horizontal = ref.y1 == ref.y2
    if horizontal != (cont.y1 == cont.y2):
        raise ValueError("MATCHLINE rotation is unsupported; paired lines must be parallel")
    ref_length = ref.x2 - ref.x1 if horizontal else ref.y2 - ref.y1
    cont_length = cont.x2 - cont.x1 if horizontal else cont.y2 - cont.y1
    tolerance = max(2.0, ref_length * .02)
    if abs(ref_length - cont_length) > tolerance:
        raise ValueError("MATCHLINE scales differ; no automatic scaling is permitted")
    if min(ref_region.x2, cont_region.x2) > max(ref_region.x1, cont_region.x1) and min(ref_region.y2, cont_region.y2) > max(ref_region.y1, cont_region.y1):
        raise ValueError("MATCHLINE source regions must not overlap")

    def edge(line, region):
        position = line.y1 if horizontal else line.x1
        low, high = (region.y1, region.y2) if horizontal else (region.x1, region.x2)
        span = (line.x1, line.x2) if horizontal else (line.y1, line.y2)
        region_span = (region.x1, region.x2) if horizontal else (region.y1, region.y2)
        if span[0] < region_span[0] - tolerance or span[1] > region_span[1] + tolerance:
            raise ValueError("MATCHLINE must lie on its corresponding region boundary")
        if abs(position - low) <= tolerance:
            return -1
        if abs(position - high) <= tolerance:
            return 1
        raise ValueError("MATCHLINE must lie on its corresponding region boundary")

    ref_edge, cont_edge = edge(ref, ref_region), edge(cont, cont_region)
    if ref_edge == cont_edge:
        raise ValueError("MATCHLINE regions must continue on opposite sides of the paired boundaries")
    dx = (ref.x1 + ref.x2 - cont.x1 - cont.x2) / 2
    dy = (ref.y1 + ref.y2 - cont.y1 - cont.y2) / 2

    def contains(region, box):
        return (region.x1 - 1 <= box.x1 and region.y1 - 1 <= box.y1
                and box.x2 <= region.x2 + 1 and box.y2 <= region.y2 + 1)

    moving = set()
    projected = {}
    originals = {d.entity_id: d for d in (*trackers, *boxes)}
    for detection in (*trackers, *boxes):
        box = detection.bbox
        if contains(cont_region, box):
            moving.add(detection.entity_id)
            projected[detection.entity_id] = replace(detection, bbox=BoundingBox(box.x1 + dx, box.y1 + dy, box.x2 + dx, box.y2 + dy))
        elif contains(ref_region, box):
            projected[detection.entity_id] = detection
        else:
            raise ValueError("Target Node has detections outside the confirmed MATCHLINE regions")
    tracker_ids = {d.entity_id for d in trackers}
    if not tracker_ids & moving or not tracker_ids - moving:
        raise ValueError("MATCHLINE requires target Node Trackers on both sides")
    used = set()
    merged = {}
    for pair in layout.get("tracker_pairs", []):
        if len(pair) != 2 or len(set(pair)) != 2 or used.intersection(pair) or not set(pair) <= tracker_ids:
            raise ValueError("MATCHLINE fragment pairs must contain distinct, non-reused target Tracker IDs")
        left_id, right_id = pair
        if left_id in moving or right_id not in moving:
            raise ValueError("Fragment pairs must name reference then continuation Tracker")
        left, right = originals[left_id].bbox, originals[right_id].bbox
        a, b = projected[left_id].bbox, projected[right_id].bbox
        transverse_a = (a.x1, a.x2) if horizontal else (a.y1, a.y2)
        transverse_b = (b.x1, b.x2) if horizontal else (b.y1, b.y2)
        short_a, short_b = transverse_a[1] - transverse_a[0], transverse_b[1] - transverse_b[0]
        seam_tolerance = max(2., min(short_a, short_b) * .5)
        left_end = (left.y2 if ref_edge == 1 else left.y1) if horizontal else (left.x2 if ref_edge == 1 else left.x1)
        right_end = (right.y2 if cont_edge == 1 else right.y1) if horizontal else (right.x2 if cont_edge == 1 else right.x1)
        seam_ref, seam_cont = (ref.y1, cont.y1) if horizontal else (ref.x1, cont.x1)
        overlap = min(transverse_a[1], transverse_b[1]) - max(transverse_a[0], transverse_b[0])
        if (abs(left_end - seam_ref) > seam_tolerance or abs(right_end - seam_cont) > seam_tolerance
                or overlap < .8 * max(short_a, short_b)):
            raise ValueError("Tracker fragments must meet the confirmed seam and align across it")
        normal_a = a.y2 - a.y1 if horizontal else a.x2 - a.x1
        normal_b = b.y2 - b.y1 if horizontal else b.x2 - b.x1
        if normal_a <= short_a or normal_b <= short_b:
            raise ValueError("Tracker fragment long axes must cross the MATCHLINE")
        merged[left_id] = replace(projected[left_id], bbox=BoundingBox(min(a.x1, b.x1), min(a.y1, b.y1), max(a.x2, b.x2), max(a.y2, b.y2)))
        sources[left_id] = (left_id, right_id)
        used.update(pair)
    removed = {pair[1] for pair in layout.get("tracker_pairs", [])}
    logical = tuple(merged.get(d.entity_id, projected[d.entity_id]) for d in trackers if d.entity_id not in removed)
    return MatchlineGeometry(logical, tuple(projected[d.entity_id] for d in boxes),
                             {d.entity_id: sources[d.entity_id] for d in logical})
