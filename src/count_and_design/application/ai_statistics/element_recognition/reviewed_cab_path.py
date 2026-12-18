"""Validate an explicit reviewed route against the actual CAB linework."""

from math import hypot

from .cab_network import CabPath, box_center, cab_pixel_tolerance, distance


class ReviewedCabPathError(ValueError):
    def __init__(self, message, node, page):
        super().__init__(message)
        self.page_number = page.page_number
        self.entity_id = node.recognition_id


def reviewed_path(node, box, page, row_starts=()):
    points = tuple(node.cab_path)
    if len(points) < 2 or node.source.bbox is None or box.source.bbox is None:
        raise ReviewedCabPathError("Reviewed CAB path requires Node, Box bounds and at least two points", node, page)
    if len(set(points)) != len(points):
        raise ReviewedCabPathError("Reviewed CAB path cannot revisit a point", node, page)
    tolerance = cab_pixel_tolerance(page.image_width, page.image_height)
    start, end = points[0], points[-1]
    bounds = node.source.bbox
    # The route begins at this Node, not an unrelated network nearby.
    boundary_distance = min(
        hypot(start[0] - max(bounds.x1, min(bounds.x2, start[0])), start[1] - y)
        for y in (bounds.y1, bounds.y2)
    )
    boundary_distance = min(boundary_distance, *(hypot(start[0] - x,
        start[1] - max(bounds.y1, min(bounds.y2, start[1]))) for x in (bounds.x1, bounds.x2)))
    box_bounds = box.source.bbox
    near_row = any(distance(start, point) <= tolerance for point in row_starts)
    # Existing reviewed paths may still start at a Node boundary.
    near_node = near_row or boundary_distance <= tolerance
    near_box = distance(end, box_center(box_bounds)) <= max(
        tolerance, hypot(box_bounds.x2 - box_bounds.x1, box_bounds.y2 - box_bounds.y1)
    )
    if not (near_node and near_box):
        raise ReviewedCabPathError(
            "Reviewed CAB path endpoints must join a Node Row or boundary and its associated Box",
            node, page,
        )
    for a, b in zip(points, points[1:]):
        dx, dy = b[0]-a[0], b[1]-a[1]
        length = hypot(dx, dy)
        if length <= 1e-9:
            raise ReviewedCabPathError("Reviewed CAB path contains a zero-length edge", node, page)
        ux, uy = dx/length, dy/length
        intervals = []
        for segment in page.cab_segments:
            offsets = [((p[0]-a[0])*ux+(p[1]-a[1])*uy,
                        abs((p[0]-a[0])*uy-(p[1]-a[1])*ux)) for p in (segment.start, segment.end)]
            if max(p[1] for p in offsets) <= tolerance:
                low, high = sorted(p[0] for p in offsets)
                intervals.append((max(0.,low), min(length,high)))
        covered = 0.
        for low, high in sorted(intervals):
            if low > covered + tolerance:
                break
            if high >= low:
                covered = max(covered, high)
        if covered < length - tolerance:
            raise ReviewedCabPathError("Reviewed CAB path leaves the existing CAB segments; repair linework first", node, page)
    return CabPath.from_points(points)
