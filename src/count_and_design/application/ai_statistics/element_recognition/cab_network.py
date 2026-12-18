"""CAB topology, along-path distances, and detection-guided Box clustering."""

from __future__ import annotations

from count_and_design.application.config import GeometryConfig

from dataclasses import dataclass
from heapq import heappop, heappush
from math import atan2, cos, floor, hypot, inf, pi, radians, sin
from statistics import median
from collections.abc import Iterable

from ...ai.types import BoundingBox
from .cab_contracts import CabSegment, MatchedBox, Point


def cab_pixel_tolerance(width: int, height: int) -> float:
    """Resolve thick-stroke samples and graph joins at the same page scale."""
    return max(2.0, max(width, height) / 3000.0)


def distance(a: Point, b: Point) -> float:
    return hypot(a[0] - b[0], a[1] - b[1])


def project(point: Point, segment: CabSegment) -> Point:
    dx, dy = segment.end[0] - segment.start[0], segment.end[1] - segment.start[1]
    t = max(
        0.0,
        min(
            1.0,
            ((point[0] - segment.start[0]) * dx + (point[1] - segment.start[1]) * dy)
            / segment.length**2,
        ),
    )
    return segment.start[0] + t * dx, segment.start[1] + t * dy


def _intersection_parameters(a: CabSegment, b: CabSegment) -> tuple[float, float] | None:
    ax, ay = a.start
    bx, by = b.start
    dx, dy = a.end[0] - ax, a.end[1] - ay
    ex, ey = b.end[0] - bx, b.end[1] - by
    cross = dx * ey - dy * ex
    if abs(cross) < 1e-9:
        return None
    t = ((bx - ax) * ey - (by - ay) * ex) / cross
    u = ((bx - ax) * dy - (by - ay) * dx) / cross
    return t, u


def _point_at(segment: CabSegment, fraction: float) -> Point:
    x, y = segment.start
    return x + fraction * (segment.end[0] - x), y + fraction * (segment.end[1] - y)


def intersection(a: CabSegment, b: CabSegment) -> Point | None:
    fractions = _intersection_parameters(a, b)
    if fractions is None:
        return None
    t, u = fractions
    if -1e-9 <= t <= 1 + 1e-9 and -1e-9 <= u <= 1 + 1e-9:
        return _point_at(a, t)
    return None


@dataclass(frozen=True)
class CabPath:
    points: tuple[Point, ...]
    length: float
    horizontal: float
    vertical: float

    @classmethod
    def from_points(cls, points: tuple[Point, ...]) -> "CabPath":
        horizontal = vertical = 0.0
        for start, end in zip(points, points[1:]):
            length = distance(start, end)
            if abs(end[0] - start[0]) >= abs(end[1] - start[1]):
                horizontal += length
            else:
                vertical += length
        return cls(points, horizontal + vertical, horizontal, vertical)


@dataclass(frozen=True)
class BoxAttachment:
    segment_index: int
    projection: Point
    gap: float
    vertex: int


class CabNetwork:
    """Split line intersections, overlapping segments, and query anchors once."""

    def __init__(
        self,
        segments: Iterable[CabSegment],
        anchors: Iterable[Point] = (),
        *,
        tolerance: float = 2.0,
        max_snap: float = 20.0,
        network_lengths: Iterable[float] | None = None,
        preferred_anchors: Iterable[Point] = (),
        network_radius: float = 0.0,
        box_anchors: Iterable[Point] = (),
    ) -> None:
        self.segments = tuple(segments)
        self.tolerance = tolerance
        self.max_snap = max_snap
        self.network_radius = network_radius
        lengths = tuple(network_lengths) if network_lengths is not None else ()
        preferred = (
            set(preferred_anchors)
            if lengths and network_radius > 0 and len(lengths) == len(self.segments)
            else set()
        )
        self.points: list[Point] = []
        self.edges: dict[int, dict[int, float]] = {}
        self.anchors: dict[Point, int] = {}
        self.anchor_matches: dict[Point, dict] = {}
        self.box_candidates: dict[Point, tuple[BoxAttachment, ...]] = {}
        self.box_vertices: dict[Point, int] = {}
        self.box_matches: dict[Point, dict] = {}
        self._grid: dict[tuple[int, int], list[int]] = {}
        self._trees: dict[int, tuple[dict, dict]] = {}
        cuts = [[segment.start, segment.end] for segment in self.segments]
        for i, first in enumerate(self.segments):
            for j in range(i + 1, len(self.segments)):
                second = self.segments[j]
                if (
                    max(first.start[0], first.end[0]) + tolerance
                    < min(second.start[0], second.end[0])
                    or max(second.start[0], second.end[0]) + tolerance
                    < min(first.start[0], first.end[0])
                    or max(first.start[1], first.end[1]) + tolerance
                    < min(second.start[1], second.end[1])
                    or max(second.start[1], second.end[1]) + tolerance
                    < min(first.start[1], first.end[1])
                ):
                    continue
                hit = intersection(first, second)
                if hit is not None:
                    cuts[i].append(hit)
                    cuts[j].append(hit)
                # Merge overlapping/touching collinear pieces and small detector gaps.
                for point in (first.start, first.end):
                    projected = project(point, second)
                    if distance(point, projected) <= tolerance:
                        cuts[j].append(projected)
                for point in (second.start, second.end):
                    projected = project(point, first)
                    if distance(point, projected) <= tolerance:
                        cuts[i].append(projected)
        # Establish geometric joins before inserting query points. A Box or
        # Row projection can split its own run but cannot join two runs.
        vertices = [
            {
                point: self._point_id(point)
                for point in sorted(points, key=lambda point: distance(segment.start, point))
            }
            for segment, points in zip(self.segments, cuts)
        ]

        def cut(index: int, point: Point) -> int:
            segment_vertices = vertices[index]
            closest = min(segment_vertices, key=lambda other: distance(point, other))
            if distance(point, closest) <= tolerance:
                return segment_vertices[closest]
            vertex = len(self.points)
            self.points.append(point)
            self.edges[vertex] = {}
            segment_vertices[point] = vertex
            return vertex

        for anchor in anchors:
            if self.segments:
                candidates = [
                    (i, project(anchor, segment))
                    for i, segment in enumerate(self.segments)
                ]
                index, closest = min(
                    candidates, key=lambda item: distance(anchor, item[1])
                )
                limit = max_snap
                if anchor in preferred:
                    # Among the runs a Box can reach, take the largest one; a
                    # short run beside the Box is usually a spurious detection.
                    reachable = [
                        (i, point)
                        for i, point in candidates
                        if distance(anchor, point) <= network_radius
                    ]
                    if reachable:
                        index, closest = max(
                            reachable,
                            key=lambda item: (
                                lengths[item[0]],
                                -distance(anchor, item[1]),
                            ),
                        )
                        limit = max(max_snap, network_radius)
                gap = distance(anchor, closest)
                self.anchor_matches[anchor] = {
                    "segment_index": index,
                    "projection": closest,
                    "distance_pixels": gap,
                    "network_length_pixels": lengths[index] if lengths else None,
                    "preferred": anchor in preferred,
                    "accepted": gap <= limit,
                }
                if gap <= limit:
                    self.anchors[anchor] = cut(index, closest)
        for center in dict.fromkeys(box_anchors):
            projections = [project(center, segment) for segment in self.segments]
            ranked = sorted(
                (distance(center, point), index, point)
                for index, point in enumerate(projections)
            )
            candidates = tuple(
                BoxAttachment(index, point, gap, cut(index, point))
                for gap, index, point in ranked
                if gap <= max(max_snap, network_radius)
            )
            self.box_candidates[center] = candidates
            if candidates:
                self.attach_box(center, candidates[0])
            elif ranked:
                gap, index, point = ranked[0]
                self.box_matches[center] = {
                    "segment_index": index,
                    "projection": point,
                    "distance_pixels": gap,
                    "accepted": False,
                }
        for segment, segment_vertices in zip(self.segments, vertices):
            ordered = sorted(segment_vertices, key=lambda point: distance(segment.start, point))
            indexes = [segment_vertices[point] for point in ordered]
            for left, right in zip(indexes, indexes[1:]):
                if left == right:
                    continue
                length = distance(self.points[left], self.points[right])
                self.edges[left][right] = min(length, self.edges[left].get(right, inf))
                self.edges[right][left] = min(length, self.edges[right].get(left, inf))

    def attach_box(self, center: Point, attachment: BoxAttachment) -> None:
        self.box_vertices[center] = attachment.vertex
        self.box_matches[center] = {
            "segment_index": attachment.segment_index,
            "projection": attachment.projection,
            "distance_pixels": attachment.gap,
            "accepted": True,
        }

    def _point_id(self, point: Point) -> int:
        cell = (floor(point[0] / self.tolerance), floor(point[1] / self.tolerance))
        candidates = [
            index
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for index in self._grid.get((cell[0] + dx, cell[1] + dy), ())
            if distance(point, self.points[index]) <= self.tolerance
        ]
        if candidates:
            return min(candidates)
        index = len(self.points)
        self.points.append(point)
        self.edges[index] = {}
        self._grid.setdefault(cell, []).append(index)
        return index

    def path(self, start: Point, end: Point, *, from_box=False, to_box=False) -> CabPath | None:
        sources = self.box_vertices if from_box and start in self.box_candidates else self.anchors
        targets = self.box_vertices if to_box and end in self.box_candidates else self.anchors
        source, target = sources.get(start), targets.get(end)
        if source is None or target is None:
            return None
        if source not in self._trees:
            queue = [(0.0, source)]
            distances = {source: 0.0}
            previous: dict[int, int] = {}
            while queue:
                cost, node = heappop(queue)
                if cost != distances[node]:
                    continue
                for neighbor, length in self.edges[node].items():
                    candidate = cost + length
                    if candidate < distances.get(neighbor, inf):
                        distances[neighbor] = candidate
                        previous[neighbor] = node
                        heappush(queue, (candidate, neighbor))
            self._trees[source] = (distances, previous)
        distances, previous = self._trees[source]
        if target not in distances:
            return None
        node = target
        indexes = [node]
        while node in previous:
            node = previous[node]
            indexes.append(node)
        points = tuple(self.points[index] for index in reversed(indexes))
        return CabPath.from_points(points)


def box_center(box: BoundingBox) -> Point:
    return (box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2


def segment_angle(segment: CabSegment) -> float:
    """Return the undirected line angle in radians, folded into [0, pi)."""
    return atan2(
        segment.end[1] - segment.start[1], segment.end[0] - segment.start[0]
    ) % pi


def _line_unit(angle: float) -> Point:
    return cos(angle), sin(angle)


def _line_offset(point: Point, unit: Point) -> float:
    return -unit[1] * point[0] + unit[0] * point[1]


def _project_onto(point: Point, unit: Point) -> float:
    return point[0] * unit[0] + point[1] * unit[1]


def _line_angle_gap(first: float, second: float) -> float:
    """Smallest angle between two undirected lines, in radians."""
    return abs(((first - second + pi / 2.0) % pi) - pi / 2.0)


def _segment_cells(
    segment: CabSegment, cell: float, pad: float
) -> Iterable[tuple[int, int]]:
    low_x = min(segment.start[0], segment.end[0]) - pad
    high_x = max(segment.start[0], segment.end[0]) + pad
    low_y = min(segment.start[1], segment.end[1]) - pad
    high_y = max(segment.start[1], segment.end[1]) + pad
    for column in range(floor(low_x / cell), floor(high_x / cell) + 1):
        for row in range(floor(low_y / cell), floor(high_y / cell) + 1):
            yield column, row


class _DisjointSet:
    """Union-find over segment indexes; merges are order independent."""

    def __init__(self, size: int) -> None:
        self._parent = list(range(size))

    def find(self, index: int) -> int:
        parent = self._parent
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(self, first: int, second: int) -> None:
        self._parent[self.find(second)] = self.find(first)

    def groups(self) -> dict[int, list[int]]:
        result: dict[int, list[int]] = {}
        for index in range(len(self._parent)):
            result.setdefault(self.find(index), []).append(index)
        return result


def _bbox_grid(
    segments: tuple[CabSegment, ...], cell: float, pad: float
) -> dict[tuple[int, int], list[int]]:
    """Bucket segment indexes by every cell their padded bounding box covers."""
    grid: dict[tuple[int, int], list[int]] = {}
    for index, segment in enumerate(segments):
        for key in _segment_cells(segment, cell, pad):
            grid.setdefault(key, []).append(index)
    return grid


def _candidate_pairs(
    segments: tuple[CabSegment, ...], cell: float, pad: float
) -> Iterable[tuple[int, int]]:
    """Yield each index pair whose bounding boxes are within pad, once."""
    grid = _bbox_grid(segments, cell, pad)
    seen: set[tuple[int, int]] = set()
    for bucket in grid.values():
        for position, first in enumerate(bucket):
            for second in bucket[position + 1 :]:
                pair = (first, second) if first < second else (second, first)
                if pair in seen:
                    continue
                seen.add(pair)
                yield pair


def _collinear(
    first: CabSegment,
    second: CabSegment,
    tolerance: float,
    angle_tolerance: float,
) -> bool:
    """True when both segments describe one line and touch within tolerance."""
    if _line_angle_gap(segment_angle(first), segment_angle(second)) > angle_tolerance:
        return False
    reference, other = (
        (first, second) if first.length >= second.length else (second, first)
    )
    unit = _line_unit(segment_angle(reference))
    offset = _line_offset(reference.start, unit)
    if abs(_line_offset(other.start, unit) - offset) > tolerance:
        return False
    if abs(_line_offset(other.end, unit) - offset) > tolerance:
        return False
    first_span = sorted(
        (_project_onto(first.start, unit), _project_onto(first.end, unit))
    )
    second_span = sorted(
        (_project_onto(second.start, unit), _project_onto(second.end, unit))
    )
    return (
        second_span[0] <= first_span[1] + tolerance
        and first_span[0] <= second_span[1] + tolerance
    )


def merge_cab_segments(
    segments: Iterable[CabSegment],
    tolerance: float = 2.0,
    *,
    angle_tolerance_deg: float | None = None,
) -> tuple[CabSegment, ...]:
    """Reduce dense detector samples to one line per straight run at any angle.

    Segments are grouped by direction and perpendicular offset instead of a
    horizontal/vertical label, so a run drawn at an angle keeps its position,
    its length and its joints. Two samples join only when their directions
    differ by at most angle_tolerance_deg, both endpoints of each lie within
    tolerance of the other line, and their projections touch or leave a gap no
    larger than tolerance. Fully axis-aligned input therefore produces the same
    lines as the former band merge.
    """
    angle_tolerance_deg = GeometryConfig.from_env().agent3_cab_angle_tolerance_deg if angle_tolerance_deg is None else angle_tolerance_deg
    items = tuple(segment for segment in segments if segment.length > 1e-9)
    if not items:
        return ()
    angle_tolerance = radians(angle_tolerance_deg)
    cell = max(16.0, tolerance * 8.0)
    disjoint = _DisjointSet(len(items))
    for first, second in _candidate_pairs(items, cell, tolerance):
        if _collinear(items[first], items[second], tolerance, angle_tolerance):
            disjoint.union(first, second)
    result = []
    for members in disjoint.groups().values():
        if len(members) == 1:
            result.append(items[members[0]])
            continue
        # Length-weighted mean direction; doubling folds the 0/pi wrap together.
        sine = sum(
            items[index].length * sin(2 * segment_angle(items[index]))
            for index in members
        )
        cosine = sum(
            items[index].length * cos(2 * segment_angle(items[index]))
            for index in members
        )
        if abs(cosine) < 1e-12 and abs(sine) < 1e-12:
            angle = segment_angle(items[members[0]])
        else:
            angle = (0.5 * atan2(sine, cosine)) % pi
        unit = _line_unit(angle)
        endpoints = [
            point
            for index in members
            for point in (items[index].start, items[index].end)
        ]
        projected = [(_project_onto(point, unit), point) for point in endpoints]
        start = min(projected, key=lambda item: item[0])[1]
        end = max(projected, key=lambda item: item[0])[1]
        if start == end:
            continue
        result.append(CabSegment(start, end))
    return tuple(sorted(result, key=lambda item: (item.start[1], item.start[0])))


def bridge_collinear_gaps(
    segments: Iterable[CabSegment],
    tolerance: float,
    max_gap: float,
    *,
    angle_tolerance_deg: float | None = None,
) -> tuple[CabSegment, ...]:
    """Close detector sampling holes no wider than max_gap.

    Only geometry decides: two samples must already describe the same line, and
    the hole must be at most max_gap (the caller passes a multiple of the
    detection length). No pixel is inspected, so the CAB symbol own tick marks
    and any background hatch cannot fake a bridge. Wider holes stay open and
    surface later as an unreachable route.
    """
    angle_tolerance_deg = GeometryConfig.from_env().agent3_cab_angle_tolerance_deg if angle_tolerance_deg is None else angle_tolerance_deg
    items = tuple(segment for segment in segments if segment.length > 1e-9)
    if max_gap <= tolerance or len(items) < 2:
        return items
    return items + tuple(
        bridge for bridge, _ in _collinear_gap_bridges(
            items, tolerance, max_gap, radians(angle_tolerance_deg)
        )
    )


def _collinear_gap_bridges(
    items: tuple[CabSegment, ...],
    tolerance: float,
    max_gap: float,
    angle_tolerance: float,
    *,
    preserve_endpoints: bool = False,
) -> Iterable[tuple[CabSegment, float]]:
    """Yield each bridge with the direction of its longer supporting run."""
    # Only samples whose bounding boxes are within one gap can share a hole.
    cell = max(64.0, max_gap * 2.0)
    for position, other_position in _candidate_pairs(items, cell, max_gap):
        first, second = items[position], items[other_position]
        if (
            _line_angle_gap(segment_angle(first), segment_angle(second))
            > angle_tolerance
        ):
            continue
        reference, other = (
            (first, second) if first.length >= second.length else (second, first)
        )
        angle = segment_angle(reference)
        unit = _line_unit(angle)
        offset = _line_offset(reference.start, unit)
        if abs(_line_offset(other.start, unit) - offset) > tolerance:
            continue
        if abs(_line_offset(other.end, unit) - offset) > tolerance:
            continue
        first_span = sorted(
            (_project_onto(point, unit), point) for point in (first.start, first.end)
        )
        second_span = sorted(
            (_project_onto(point, unit), point) for point in (second.start, second.end)
        )
        head, tail = sorted((first_span, second_span))
        (start_along, start_point), (end_along, end_point) = head[1], tail[0]
        gap = end_along - start_along
        if not tolerance < gap <= max_gap:
            continue
        if preserve_endpoints:
            yield CabSegment(start_point, end_point), angle
            continue
        normal = (-unit[1], unit[0])
        start = (
            normal[0] * offset + unit[0] * start_along,
            normal[1] * offset + unit[1] * start_along,
        )
        end = (
            normal[0] * offset + unit[0] * end_along,
            normal[1] * offset + unit[1] * end_along,
        )
        if start != end:
            yield CabSegment(start, end), angle


def _crossing_bridges(
    items: tuple[CabSegment, ...],
    gap: float,
    link: float,
    end_margin: float,
    angle_tolerance: float,
) -> dict[CabSegment, float]:
    """Reinstate a through run across a longer hole with transverse evidence."""
    cell = max(64.0, gap * 2.0)
    grid = _bbox_grid(items, cell, 0.0)
    angles = tuple(map(segment_angle, items))
    bridges: dict[CabSegment, float] = {}
    for bridge, angle in _collinear_gap_bridges(
        items, link, 2 * gap, angle_tolerance, preserve_endpoints=True
    ):
        length = bridge.length
        margin = min(end_margin, length / 3.0)
        neighbors = {
            index
            for key in _segment_cells(bridge, cell, gap)
            for index in grid.get(key, ())
        }
        for index in neighbors:
            if _line_angle_gap(angle, angles[index]) <= angle_tolerance:
                continue
            arm = items[index]
            fractions = _intersection_parameters(bridge, arm)
            if fractions is None:
                continue
            across, along = fractions
            left = across * length
            right = length - left
            # All arms must reach the same junction within the local gap limit.
            if min(left, right) <= margin or max(left, right) > gap:
                continue
            if max(-along, along - 1.0) * arm.length <= gap:
                bridges.setdefault(bridge, angle)
                break
    return bridges


def prune_junction_fragments(
    segments: tuple[CabSegment, ...],
    gap: float,
    *,
    stroke: float,
    angle_tolerance_deg: float,
) -> tuple[CabSegment, ...]:
    """Discard short slants fitted to samples from both arms of a junction."""
    cell = max(64.0, gap * 2.0)
    grid = _bbox_grid(segments, cell, 0.0)
    angles = tuple(map(segment_angle, segments))
    lengths = tuple(segment.length for segment in segments)
    angle_tolerance = radians(angle_tolerance_deg)
    fragments = set()
    for index, fragment in enumerate(segments):
        if lengths[index] > stroke:
            continue
        neighbors = {
            other
            for key in _segment_cells(fragment, cell, gap)
            for other in grid.get(key, ())
            if lengths[other] > stroke
        }
        for through in neighbors:
            angle = angles[through]
            if not angle_tolerance < _line_angle_gap(angle, angles[index]) < pi / 4:
                continue
            line = segments[through]
            # The entire fragment must lie in the stroke band of the through run.
            endpoints = (fragment.start, fragment.end)
            projections = [project(point, line) for point in endpoints]
            if any(
                distance(point, foot) > stroke
                or min(distance(foot, line.start), distance(foot, line.end)) <= stroke
                for point, foot in zip(endpoints, projections)
            ):
                continue
            for arm in neighbors:
                if pi / 2 - _line_angle_gap(angle, angles[arm]) > angle_tolerance:
                    continue
                fractions = _intersection_parameters(line, segments[arm])
                if fractions is None:
                    continue
                along, _ = fractions
                if not stroke < along * lengths[through] < lengths[through] - stroke:
                    continue
                hit = _point_at(line, along)
                if (
                    distance(hit, project(hit, fragment)) <= stroke
                    and distance(hit, project(hit, segments[arm])) <= gap
                ):
                    fragments.add(index)
                    break
            if index in fragments:
                break
    return tuple(segment for index, segment in enumerate(segments) if index not in fragments)


def bridge_junction_gaps(
    segments: Iterable[CabSegment],
    gap: float,
    *,
    tolerance: float = 2.0,
    end_margin: float | None = None,
    collinear_tolerance: float | None = None,
    angle_tolerance_deg: float | None = None,
    rejected: list[float] | None = None,
) -> tuple[CabSegment, ...]:
    """Continue each arm to a supported through run in its outward direction.

    Each arm of a cross can meet the same through run independently. The hit
    must be in the receiver's interior to distinguish a junction from a corner.
    A crossing arm can also confirm a missing span between two aligned arms
    and let that span serve as the through run.
    When requested, report the nearest eligible miss per arm up to 3 * gap.
    """
    angle_tolerance_deg = GeometryConfig.from_env().agent3_cab_angle_tolerance_deg if angle_tolerance_deg is None else angle_tolerance_deg
    leave_end = tolerance if end_margin is None else end_margin
    link = tolerance if collinear_tolerance is None else collinear_tolerance
    items = tuple(segment for segment in segments if segment.length > 1e-9)
    if gap <= tolerance or len(items) < 2:
        return items
    observed_count = len(items)
    angle_tolerance = radians(angle_tolerance_deg)
    crossings = _crossing_bridges(items, gap, link, leave_end, angle_tolerance)
    angles = tuple(map(segment_angle, items)) + tuple(crossings.values())
    items += tuple(crossings)
    search_gap = gap if rejected is None else gap * 3.0
    cell = max(64.0, search_gap * 2.0)
    candidates: dict[tuple[int, Point], list[tuple[float, int, Point]]] = {}
    for first, second in _candidate_pairs(items, cell, search_gap):
        if first >= observed_count:
            continue
        if _line_angle_gap(angles[first], angles[second]) <= angle_tolerance:
            continue
        fractions = _intersection_parameters(items[first], items[second])
        if fractions is None:
            continue
        t, u = fractions
        for giver, receiver, along_giver, along_receiver in (
            (first, second, t, u), (second, first, u, t)
        ):
            if giver >= observed_count:
                continue
            receiver_length = items[receiver].length
            # Short fragments still have an interior where a junction can land.
            margin = min(leave_end, receiver_length / 3.0)
            if not margin < along_receiver * receiver_length < receiver_length - margin:
                continue
            point = items[giver].start if along_giver <= 0.5 else items[giver].end
            hit = _point_at(items[receiver], along_receiver)
            span = distance(point, hit)
            if 0 <= along_giver <= 1.0:
                span = -span
            # A crossing within graph tolerance already joins this endpoint.
            if not -tolerance <= span <= search_gap:
                continue
            candidates.setdefault((giver, point), []).append((span, receiver, hit))
    connectors = []
    for (giver, point), hits in sorted(candidates.items()):
        span, receiver, hit = min(hits, key=lambda option: (option[0], option[2]))
        fragment = items[receiver]
        if (
            tolerance < span <= gap
            and len(hits) > 1
            and all(distance(hit, end) <= leave_end for end in (fragment.start, fragment.end))
            and not any(
                _segment_distance(fragment, other) <= tolerance
                for index, other in enumerate(items)
                if index not in (giver, receiver)
            )
        ):
            # A fragment contained in the junction's end margins has little
            # through-line support. Look for a unique parallel stroke that
            # continues beyond both ends of that fragment.
            extending = []
            for option in hits:
                offset, index, _ = option
                if not span < offset <= gap:
                    continue
                if _line_angle_gap(angles[receiver], angles[index]) > angle_tolerance:
                    continue
                line = items[index]
                unit = _line_unit(segment_angle(line))
                low, high = sorted(_project_onto(end, unit) for end in (line.start, line.end))
                if all(
                    low + leave_end < _project_onto(end, unit) < high - leave_end
                    for end in (fragment.start, fragment.end)
                ):
                    extending.append(option)
            if len(extending) > 1:
                continue
            if extending:
                span, _, hit = extending[0]
        if tolerance < span <= gap:
            connectors.append(CabSegment(point, hit))
        elif span > gap and rejected is not None:
            rejected.append(span)
    return items + tuple(dict.fromkeys(connectors))


def bridge_corner_gaps(
    segments: tuple[CabSegment, ...],
    gap: float,
    *,
    tolerance: float,
    end_margin: float,
    angle_tolerance_deg: float,
) -> tuple[CabSegment, ...]:
    """Meet near-perpendicular ends at their intersection, after T and X joins."""
    if gap <= tolerance or len(segments) < 2:
        return segments
    lengths = tuple(segment.length for segment in segments)
    angles = tuple(map(segment_angle, segments))
    angle_tolerance = radians(angle_tolerance_deg)
    candidates = []
    for first, second in _candidate_pairs(segments, max(64.0, gap * 2.0), gap):
        if pi / 2.0 - _line_angle_gap(angles[first], angles[second]) > angle_tolerance:
            continue
        fractions = _intersection_parameters(segments[first], segments[second])
        if fractions is None:
            continue
        # Positive offsets need an extension. A small negative offset means the
        # detected line already reaches past the elbow.
        offsets = tuple(
            max(fraction - 1.0, -fraction) * lengths[index]
            for index, fraction in zip((first, second), fractions)
        )
        if max(offsets) <= 1e-9 or not all(
            -min(end_margin, lengths[index] / 3.0) <= offset <= gap
            and offset < lengths[index]
            for index, offset in zip((first, second), offsets)
        ):
            continue
        hit = _point_at(segments[first], fractions[0])
        ends = tuple(
            segments[index].end if fraction > 0.5 else segments[index].start
            for index, fraction in zip((first, second), fractions)
        )
        candidates.append((sum(map(abs, offsets)), ends, hit, offsets))
    if not candidates:
        return segments

    # A chain of nearby fragments can still end up on separate graph vertices.
    # Check the routing graph before deciding that a corner is already joined.
    anchors = dict.fromkeys(point for _, ends, _, _ in candidates for point in ends)
    network = CabNetwork(segments, anchors, tolerance=tolerance, max_snap=tolerance)
    connected = _DisjointSet(len(network.points))
    for source, neighbors in network.edges.items():
        for target in neighbors:
            if source < target:
                connected.union(source, target)

    # Each end may take only its closest compatible partner.
    nearest = {}
    for candidate in sorted(candidates):
        _, (first, second), _, _ = candidate
        if connected.find(network.anchors[first]) != connected.find(network.anchors[second]):
            nearest.setdefault(first, candidate)
            nearest.setdefault(second, candidate)

    connectors = []
    for first, candidate in nearest.items():
        _, (left, right), hit, offsets = candidate
        if first != left or nearest.get(right) != candidate:
            continue
        source, target = network.anchors[left], network.anchors[right]
        if connected.find(source) == connected.find(target):
            continue
        for endpoint, offset in zip((left, right), offsets):
            if offset > 1e-9:
                connectors.append(CabSegment(endpoint, hit))
        connected.union(source, target)
    return segments + tuple(dict.fromkeys(connectors))


def segment_network_lengths(
    segments: Iterable[CabSegment], tolerance: float
) -> tuple[float, ...]:
    """Return, for every segment, the total length of the run it belongs to.

    A Box should attach to the largest nearby run rather than to whichever
    segment happens to be closest, because dense areas produce short spurious
    runs that sit right beside a Box. The caller passes the same grouping
    radius the detector uses to partition runs, so the ranking stays stable
    between the initial match and a later re-measurement.
    """
    items = tuple(segments)
    if not items:
        return ()
    cell = max(16.0, tolerance * 8.0)
    disjoint = _DisjointSet(len(items))
    for first, second in _candidate_pairs(items, cell, tolerance):
        if _segment_distance(items[first], items[second]) <= tolerance:
            disjoint.union(first, second)
    totals: dict[int, float] = {}
    for index in range(len(items)):
        root = disjoint.find(index)
        totals[root] = totals.get(root, 0.0) + items[index].length
    return tuple(totals[disjoint.find(index)] for index in range(len(items)))


def _segment_distance(first: CabSegment, second: CabSegment) -> float:
    if intersection(first, second) is not None:
        return 0.0
    return min(
        distance(first.start, project(first.start, second)),
        distance(first.end, project(first.end, second)),
        distance(second.start, project(second.start, first)),
        distance(second.end, project(second.end, first)),
    )


def _iou(a: BoundingBox, b: BoundingBox) -> float:
    overlap = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1)) * max(
        0.0, min(a.y2, b.y2) - max(a.y1, b.y1)
    )
    union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - overlap
    return overlap / union if union > 0 else 0.0


def deduplicate_boxes(boxes: Iterable[MatchedBox]) -> tuple[MatchedBox, ...]:
    kept: list[MatchedBox] = []
    for box in sorted(
        boxes, key=lambda item: (-item.confidence, -bool(item.label), item.box_id)
    ):
        duplicate = next(
            (i for i, other in enumerate(kept) if _iou(box.bbox, other.bbox) >= 0.5),
            None,
        )
        if duplicate is None:
            kept.append(box)
        elif not kept[duplicate].label and box.label:
            from dataclasses import replace

            kept[duplicate] = replace(
                kept[duplicate], label=box.label, label_bbox=box.label_bbox
            )
    return tuple(
        sorted(kept, key=lambda item: (item.bbox.y1, item.bbox.x1, item.box_id))
    )


def cluster_boxes(
    boxes: tuple[MatchedBox, ...],
    regions: tuple[BoundingBox, ...],
    network: CabNetwork,
    *,
    maximum_gap: float | None = None,
    debug: dict | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Cut long CAB gaps; singletons need no within-cluster variance estimate."""
    region_parents = list(range(len(regions)))

    def region_root(index):
        while region_parents[index] != index:
            region_parents[index] = region_parents[region_parents[index]]
            index = region_parents[index]
        return index

    for index, region in enumerate(regions):
        for other in range(index + 1, len(regions)):
            if _iou(region, regions[other]) > 0:
                region_parents[region_root(other)] = region_root(index)
    memberships = [
        {
            region_root(i)
            for i, region in enumerate(regions)
            if region.x1 <= box_center(box.bbox)[0] <= region.x2
            and region.y1 <= box_center(box.bbox)[1] <= region.y2
        }
        for box in boxes
    ]
    lengths: dict[tuple[int, int], float] = {}
    for i, first in enumerate(boxes):
        for j in range(i + 1, len(boxes)):
            if (
                regions
                and memberships[i]
                and memberships[j]
                and not memberships[i] & memberships[j]
            ):
                continue
            path = network.path(box_center(first.bbox), box_center(boxes[j].bbox), from_box=True, to_box=True)
            if path is not None:
                lengths[i, j] = path.length
    nearest = [
        min((length for pair, length in lengths.items() if i in pair), default=inf)
        for i in range(len(boxes))
    ]
    finite = sorted(value for value in nearest if value < inf)
    automatic_gap = maximum_gap is None
    if automatic_gap:
        typical = median(finite[: max(1, (len(finite) + 1) // 2)]) if finite else 0.0
        width = (
            median(
                min(box.bbox.x2 - box.bbox.x1, box.bbox.y2 - box.bbox.y1)
                for box in boxes
            )
            if boxes
            else 1.0
        )
        maximum_gap = max(width * 4.0, min(typical * 3.0, width * 20.0))
    parents = list(range(len(boxes)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for (i, j), length in sorted(lengths.items(), key=lambda item: item[1]):
        if length <= maximum_gap:
            parents[root(j)] = root(i)
    groups: dict[int, list[int]] = {}
    for i in range(len(boxes)):
        groups.setdefault(root(i), []).append(i)
    result = tuple(
        tuple(group)
        for group in sorted(
            groups.values(),
            key=lambda group: (
                sum(box_center(boxes[i].bbox)[1] for i in group) / len(group),
                min(boxes[i].bbox.x1 for i in group),
            ),
        )
    )
    if debug is not None:
        debug.update(
            maximum_gap_pixels=maximum_gap,
            automatic_gap=automatic_gap,
            typical_nearest_path_pixels=typical if automatic_gap else None,
            median_box_short_side_pixels=width if automatic_gap else None,
            boxes=[
                {
                    "box_id": box.box_id,
                    "region_components": sorted(memberships[i]),
                    "nearest_reachable_box_path_pixels": nearest[i] if nearest[i] < inf else None,
                }
                for i, box in enumerate(boxes)
            ],
            groups=[[boxes[i].box_id for i in group] for group in result],
        )
    return result
