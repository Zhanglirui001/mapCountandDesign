"""Recompute Box review findings from current geometry, including saved results."""

from count_and_design.application.config import GeometryConfig

from collections.abc import Iterable, Iterator

from .contracts import ElementRecognitionResult, RecognitionIssue
from .geometry import center_to_edge_distance, contains_center, intersection_over_union
from .issues import IssueCode, create_issue


BOX_REVIEW_CODES = frozenset(code.value for code in (
    IssueCode.UNASSIGNED_BOX, IssueCode.NODE_HAS_NO_BOX,
    IssueCode.NODE_HAS_MULTIPLE_BOXES, IssueCode.BOX_PARENT_REVIEW_REQUIRED,
    IssueCode.OVERLAPPING_BOX_DETECTIONS,
))


def current_box_issues(
    result: ElementRecognitionResult, issues: Iterable[RecognitionIssue],
    *, page_numbers: set[int] | None = None,
) -> Iterator[RecognitionIssue]:
    """Replace derived Box findings; keep provider failures and unrelated issues.

    An external Box can use the uniquely closest available Node. Explicit
    parent reviews also preserve matches based on drawing evidence.
    """
    _geometry_config = GeometryConfig.from_env()
    pages = {page.page_number for page in result.pages
             if page_numbers is None or page.page_number in page_numbers}
    yield from (i for i in issues if i.code not in BOX_REVIEW_CODES or i.page_number not in pages)
    if result.reviewed_tree.project_type == "LYNX":
        # LYNX Boxes belong to external Clusters. Their Node relation is
        # carried by associated_box_id and reviewed by refresh_lynx_issues;
        # the IBEX containment/parent_id predicates do not apply.
        return
    for page in result.pages:
        if page.page_number not in pages:
            continue
        nodes = {n.recognition_id: n for inv in result.reviewed_tree.invs
                 for n in inv.nodes if n.recognition_id and n.source.page_number == page.page_number}
        node_boxes = {d.entity_id: d.bbox for d in page.detections if d.kind == "Node"}
        boxes = [d for d in page.detections if d.kind == "Box"]
        assigned = {key: [] for key in nodes}
        for box in boxes:
            if box.parent_id not in nodes:
                yield create_issue(
                    IssueCode.UNASSIGNED_BOX, page_number=page.page_number,
                    entity_id=box.entity_id, bbox=box.bbox,
                )
                continue
            assigned[box.parent_id].append(box)
        available_bounds = {
            key: node_boxes.get(key, node.source.bbox)
            for key, node in nodes.items() if not assigned[key]
        }
        for key, node in nodes.items():
            boundary = node_boxes.get(key, node.source.bbox)
            if len(assigned[key]) != 1:
                yield create_issue(
                    IssueCode.NODE_HAS_MULTIPLE_BOXES if assigned[key] else IssueCode.NODE_HAS_NO_BOX,
                    page_number=page.page_number, entity_id=key, bbox=boundary, name=node.name,
                )
                continue
            box, = assigned[key]
            if (boundary is None or contains_center(boundary, box.bbox)
                    or box.source == "codex:box-parent-reviewed"):
                continue
            distance = center_to_edge_distance(box.bbox, boundary)
            if any(candidate is not None and (contains_center(candidate, box.bbox)
                                             or center_to_edge_distance(box.bbox, candidate) <= distance)
                   for candidate in available_bounds.values()):
                yield create_issue(
                    IssueCode.BOX_PARENT_REVIEW_REQUIRED, page_number=page.page_number,
                    entity_id=box.entity_id, bbox=box.bbox, name=node.name,
                )
        for index, left in enumerate(boxes):
            peers = [(right.entity_id, intersection_over_union(left.bbox, right.bbox))
                     for other, right in enumerate(boxes) if other != index]
            peers = [(key, iou) for key, iou in peers if iou > _geometry_config.agent3_overlap_issue_iou]
            if peers:
                yield create_issue(
                    IssueCode.OVERLAPPING_BOX_DETECTIONS,
                    page_number=page.page_number, entity_id=left.entity_id, bbox=left.bbox,
                    pair_labels=", ".join(f"{left.entity_id}/{key}" for key, _ in peers),
                    max_iou=max(iou for _, iou in peers), threshold=_geometry_config.agent3_overlap_issue_iou,
                )
