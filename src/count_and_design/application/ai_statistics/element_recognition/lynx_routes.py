"""Locate LYNX Row crossings and route product endpoints to a Box."""

from dataclasses import dataclass, replace
from math import isclose

from .cab_contracts import CabSegment, Point
from .cab_network import distance
from .geometry import row_alignment_bounds


@dataclass(frozen=True)
class RowCrossing:
    point: Point
    segment: CabSegment


@dataclass(frozen=True)
class LynxCabLayout:
    row_positions: tuple[Point | None, ...]
    internal_path: tuple[Point, ...]
    external_path: tuple[Point, ...]
    special_row: int | None
    reverse_rows: bool
    row_coverage: int


def _inside(bounds, point):
    return bounds.x1 <= point[0] <= bounds.x2 and bounds.y1 <= point[1] <= bounds.y2


def _crosses_rows(start, end, row_axis):
    return abs(end[row_axis] - start[row_axis]) > abs(
        end[1 - row_axis] - start[1 - row_axis]
    )


def _at_row(segment, row_axis, coordinate):
    start, end = segment.start, segment.end
    fraction = (coordinate - start[row_axis]) / (end[row_axis] - start[row_axis])
    other = start[1 - row_axis] + fraction * (end[1 - row_axis] - start[1 - row_axis])
    return (coordinate, other) if row_axis == 0 else (other, coordinate)


def _cab_bounds(bounds, axis, tolerance):
    # Allow detection jitter along the Row, never across neighboring Rows.
    if axis == "y":
        return replace(bounds, y1=bounds.y1 - tolerance, y2=bounds.y2 + tolerance)
    return replace(bounds, x1=bounds.x1 - tolerance, x2=bounds.x2 + tolerance)


def row_crossings(bounds, axis, groups, segments, tolerance):
    """Keep the real crossing and its supporting segment for each Row."""
    if bounds is None:
        return ()
    row_axis = 0 if axis == "y" else 1
    nearby = _cab_bounds(bounds, axis, tolerance)
    transverse = [
        segment for segment in segments if _crosses_rows(segment.start, segment.end, row_axis)
    ]
    rows = []
    for group in groups:
        crossings = []
        adjacent = []
        for segment in transverse:
            low, high = sorted((segment.start[row_axis], segment.end[row_axis]))
            if not low <= group.v_center <= high:
                continue
            point = _at_row(segment, row_axis, group.v_center)
            if _inside(bounds, point):
                crossings.append(RowCrossing(point, segment))
            elif _inside(nearby, point):
                adjacent.append(RowCrossing(point, segment))
        rows.append(tuple(crossings or adjacent))
    return tuple(rows)


def _unique_crossing(crossings, tolerance):
    if not crossings:
        return None
    # All intersections lie on the same Row centerline. Check the full span
    # so several distinct crossings cannot be merged through intermediate ones.
    points = [crossing.point for crossing in crossings]
    first, last = min(points), max(points)
    if distance(first, last) > tolerance:
        return None
    return ((first[0] + last[0]) / 2, (first[1] + last[1]) / 2)


def _placement_points(crossings, groups, row_axis, bounds, tolerance):
    positions = [_unique_crossing(row, tolerance) for row in crossings]
    known = [index for index, point in enumerate(positions) if point is not None]
    for index, row in enumerate(crossings):
        if row or not known:
            continue
        coordinate = groups[index].v_center
        separation = min(abs(coordinate - groups[other].v_center) for other in known)
        projected = [
            RowCrossing(_at_row(crossing.segment, row_axis, coordinate), crossing.segment)
            for other in known
            if isclose(abs(coordinate - groups[other].v_center), separation, abs_tol=1e-6)
            for crossing in crossings[other]
        ]
        point = _unique_crossing(projected, 1e-6)
        if point is not None and _inside(bounds, point):
            positions[index] = point
    return tuple(positions)


def local_row_positions(bounds, axis, groups, crossings_by_row, network):
    """Use one unambiguous CAB run inside the Node as a placement reference."""
    if bounds is None:
        return ()
    bounds = _cab_bounds(bounds, axis, network.tolerance)
    positions = [_unique_crossing(row, network.tolerance) for row in crossings_by_row]
    if any(row and point is None for row, point in zip(crossings_by_row, positions)):
        return ()

    anchors = {network.anchors[crossing.point] for row in crossings_by_row for crossing in row}
    if not anchors or any(not _inside(bounds, network.points[vertex]) for vertex in anchors):
        return ()

    # Separate runs joined elsewhere on the page are still ambiguous locally.
    first = min(anchors)
    pending = [first]
    visited = {first}
    while pending and not anchors <= visited:
        for vertex in network.edges[pending.pop()]:
            if vertex not in visited and _inside(bounds, network.points[vertex]):
                visited.add(vertex)
                pending.append(vertex)
    if not anchors <= visited:
        return ()

    row_axis = 0 if axis == "y" else 1
    for index, row in enumerate(crossings_by_row):
        if row:
            continue
        # Extend only the segments of adjacent, directly observed Rows. An
        # inferred point cannot seed another extension across a gap.
        projected = [
            RowCrossing(_at_row(crossing.segment, row_axis, groups[index].v_center), crossing.segment)
            for neighbor in (index - 1, index + 1)
            if 0 <= neighbor < len(crossings_by_row)
            for crossing in crossings_by_row[neighbor]
        ]
        point = _unique_crossing(projected, network.tolerance)
        if point is not None and _inside(bounds, point):
            positions[index] = point
    return tuple(positions)


def build_cab_layout(bounds, axis, groups, trackers, crossings_by_row, network, center):
    """Cut actual CAB at the Row nearest the Box along the selected route."""
    row_axis = 0 if axis == "y" else 1
    if bounds is None:
        return None
    bounds = _cab_bounds(bounds, axis, network.tolerance)
    paths = {}
    reachable = []
    for crossings in crossings_by_row:
        connected = []
        for crossing in crossings:
            if crossing.point not in paths:
                paths[crossing.point] = network.path(center, crossing.point, from_box=True)
            if paths[crossing.point] is not None:
                connected.append(crossing)
        reachable.append(tuple(connected))
    if not any(reachable):
        return None

    # CAB between farther and nearer Rows can bend. Count the Rows on each
    # physical route rather than assuming a straight line or using a frame edge.
    row_vertices = [
        {network.points[network.anchors[crossing.point]] for crossing in crossings}
        for crossings in reachable
    ]
    candidates = {}
    for path in paths.values():
        if path is not None and path.points not in candidates:
            vertices = set(path.points)
            candidates[path.points] = (
                sum(bool(row & vertices) for row in row_vertices), path.length
            )
    ordered = sorted(candidates, key=candidates.get, reverse=True)
    if len(ordered) > 1 and candidates[ordered[0]] == candidates[ordered[1]]:
        return None

    route = list(reversed(ordered[0]))
    # Use the same unsnapped projection as the dashed connector on the canvas.
    projection = network.box_matches[center]["projection"]
    route_indexes = {point: index for index, point in enumerate(route)}
    on_route = [
        [
            (route_indexes[vertex], crossing)
            for crossing in crossings
            if (vertex := network.points[network.anchors[crossing.point]]) in route_indexes
        ]
        for crossings in reachable
    ]
    crossings_on_route = [
        (index, crossing.point) for row in on_route for index, crossing in row
    ]
    first, first_point = min(crossings_on_route)
    last, last_point = max(crossings_on_route)
    if first != last:
        route[first] = first_point
    if last == len(route) - 1 and last_point != projection:
        route.append(projection)
    else:
        route[-1] = projection

    cut, cut_point, special = _product_end(
        route, last, last_point, bounds, row_axis, groups, trackers
    )
    # Reachable branches can cross the same Row. Use the selected CAB's
    # crossing when it passes through that Row.
    placement_crossings = [
        tuple(crossing for _, crossing in row) or connected
        for row, connected in zip(on_route, reachable)
    ]
    if special and not on_route[special - 1] and cut > first:
        start = route[cut - 1]
        if _crosses_rows(start, cut_point, row_axis):
            # The transverse leg can turn within the Row before reaching its
            # centerline. Continue that leg to the centerline for placement.
            leg = CabSegment(start, cut_point)
            point = _at_row(leg, row_axis, groups[special - 1].v_center)
            if _inside(bounds, point):
                placement_crossings[special - 1] = tuple(
                    crossing for crossing in reachable[special - 1]
                    if distance(crossing.point, point) <= network.tolerance
                ) or (RowCrossing(point, leg),)

    direction = cut_point[row_axis] - first_point[row_axis]
    if direction == 0 and len(groups) > 1:
        special = None
    elif direction > 0 and special:
        special = len(groups) - special + 1
    internal = (first_point, *route[first + 1:cut])
    if internal[-1] != cut_point:
        internal += (cut_point,)
    external = (cut_point, *route[cut + 1:])
    return LynxCabLayout(
        _placement_points(placement_crossings, groups, row_axis, bounds, network.tolerance),
        internal,
        external,
        special,
        direction > 0,
        candidates[ordered[0]][0],
    )


def _product_end(route, last, last_point, bounds, row_axis, groups, trackers):
    for index in range(last, len(route)):
        point = route[index]
        if not _inside(bounds, point):
            break
        if index < len(route) - 1 and _crosses_rows(point, route[index + 1], row_axis):
            continue

        # An in-frame turn towards the Box or an in-frame terminal is the
        # transition. Any earlier bend, including a Z, is on the internal CAB.
        coordinate = point[row_axis]
        aligned = []
        for row_index, group in enumerate(groups):
            low, high = row_alignment_bounds(
                [trackers[i].bbox for i in group.tracker_indexes], "x" if row_axis == 0 else "y"
            )
            if low <= coordinate <= high:
                aligned.append((abs(coordinate - group.v_center), row_index))
        aligned.sort()
        if not aligned or (len(aligned) > 1 and isclose(aligned[0][0], aligned[1][0], abs_tol=1e-6)):
            return last, last_point, None
        return index, point, aligned[0][1] + 1
    return last, last_point, 0
