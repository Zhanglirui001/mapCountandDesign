"""Refresh issues affected by manual review without calling AI providers.

Detection geometry remains evidence from the last recognition. Editing a Box
position does not manufacture a missing Box detection or resolve overlapping
boxes. Table/geometry rebuilds replace their own issues in service.py.
"""

from count_and_design.application.config import GeometryConfig

from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, replace
from functools import cache
from math import isfinite
from statistics import median

from ...ai.types import BoundingBox
from .contracts import (
    ElementRecognitionResult,
    RecognitionIssue,
    RecognitionIssueLevel,
    TrackerDefinition,
)
from .issue_causality import resolve_issue_causality
from .geometry import measured_row_pitch
from .inv_name_matching import best_agent2_inv_match, inv_identity_key
from .issues import ISSUE_DEFINITIONS, IssueCode, create_issue, is_execution_issue
from .node_label import _normalize_name
from .review import summarize_node_rows
from .matchline import LAYOUTS_KEY, node_geometry


def node_name_issues(
    page_number: int,
    nodes: Iterable[tuple[str, str, BoundingBox | None]],
    table_names: Iterable[str],
) -> list[RecognitionIssue]:
    """The same final-name checks for recognition and subsequent edits."""

    nodes = tuple(nodes)
    counts = Counter(_normalize_name(name) for _entity, name, _box in nodes)
    table_labels = {_normalize_name(name): name for name in table_names if _normalize_name(name)}
    table_names = set(table_labels)
    issues = []
    for entity_id, name, bbox in nodes:
        normalized = _normalize_name(name)
        context = {
            "page_number": page_number,
            "entity_id": entity_id,
            "bbox": bbox,
            "name": name,
        }
        if normalized not in table_names:
            issues.append(create_issue(IssueCode.NODE_NAME_UNMATCHED, **context))
        if normalized and counts[normalized] > 1:
            issues.append(create_issue(IssueCode.DUPLICATE_NODE_NAME, **context))
    for normalized in sorted(table_names - counts.keys()):
        issues.append(create_issue(
            IssueCode.TABLE_NODE_NOT_DETECTED, page_number=page_number,
            entity_id=f"p{page_number}:table_node:{normalized}", name=table_labels[normalized],
        ))
    return issues


def missing_node_issues(result: ElementRecognitionResult) -> list[RecognitionIssue]:
    """Reverse table-to-Node coverage, including legacy recognition results."""
    return [issue for page in result.pages for issue in node_name_issues(
        page.page_number,
        ((n.recognition_id, n.name, n.source.bbox) for inv in result.reviewed_tree.invs
         for n in inv.nodes if n.source.page_number == page.page_number),
        (r.node for r in page.table_rows),
    ) if issue.code == IssueCode.TABLE_NODE_NOT_DETECTED.value]


def with_issues(
    result: ElementRecognitionResult,
    issues: tuple[RecognitionIssue, ...] | list[RecognitionIssue],
    *,
    incremental: bool = False,
) -> ElementRecognitionResult:
    """Store each issue once and synchronize canvas/tree issue references."""

    unique = {issue.key: issue for issue in resolve_issue_causality(issues)}
    by_entity: dict[str, list[str]] = {}
    for issue in unique.values():
        if issue.entity_id:
            by_entity.setdefault(issue.entity_id, []).append(issue.code)
        if issue.code == IssueCode.TRACKER_LENGTH_OUTLIER.value:
            for tracker_id in dict.fromkeys(
                tracker_id for outlier in issue.params.get("outliers", ())
                for tracker_id in outlier["tracker_ids"]
            ):
                by_entity.setdefault(tracker_id, []).append(issue.code)
    def codes(entity_id: str) -> tuple[str, ...]:
        return tuple(by_entity.get(entity_id, ()))

    issues_by_page = {}
    for issue in unique.values():
        issues_by_page.setdefault(issue.page_number, []).append(issue)
    pages_by_number = {page.page_number: page for page in result.pages}
    if incremental:
        old_issues = {issue.key: issue for issue in result.all_issues}
        changed_pages = {key[1] for key in old_issues.keys() | unique.keys()
                         if old_issues.get(key) != unique.get(key)}
        incremental = changed_pages <= pages_by_number.keys()

    def sync_page(page):
        page_issues = tuple(issues_by_page.get(page.page_number, ()))
        if incremental and page.page_number not in changed_pages:
            return page
        detections = []
        for detection in page.detections:
            current_codes = codes(detection.entity_id)
            detections.append(detection if current_codes == detection.issues
                              else replace(detection, issues=current_codes))
        if all(a is b for a, b in zip(detections, page.detections)):
            return page if page_issues == page.issues else replace(page, issues=page_issues)
        return replace(page, issues=page_issues, detections=tuple(detections))

    pages = tuple(sync_page(page) for page in result.pages)

    @cache
    def detection_ids(page_number):
        page = pages_by_number.get(page_number)
        return {(detection.bbox, detection.kind): detection.entity_id
                for detection in page.detections} if page is not None else {}

    def annotation_codes(node, annotation) -> tuple[str, ...]:
        if annotation.source.bbox == node.source.bbox:
            entity_id = node.recognition_id
        else:
            page_number = annotation.source.page_number
            if incremental and page_number not in changed_pages:
                return annotation.issues
            entity_id = detection_ids(page_number).get(
                (annotation.source.bbox, annotation.label), ""
            )
        return codes(entity_id)

    invs = []
    for inv in result.reviewed_tree.invs:
        nodes = []
        for node in inv.nodes:
            current_codes = codes(node.recognition_id)
            annotations = tuple(replace(annotation, issues=annotation_codes(node, annotation))
                                for annotation in node.annotations)
            nodes.append(node if current_codes == node.issues and annotations == node.annotations
                         else replace(node, issues=current_codes, annotations=annotations))
        page_numbers = {node.source.page_number for node in nodes}
        page_numbers.update((inv.page, inv.source.page_number))
        page_numbers.discard(None)
        node_ids = {node.recognition_id for node in nodes if node.recognition_id}
        inv_codes = codes(inv.recognition_id)
        inv_codes = tuple(
            dict.fromkeys(
                (
                    *inv_codes,
                    *(
                        i.code
                        for i in unique.values()
                        if i.page_number in page_numbers
                        and i.level != RecognitionIssueLevel.DERIVED_IMPACT
                        # Duplicate names belong to their specific INV entity.
                        and i.code != IssueCode.DUPLICATE_INV_NAME.value
                        # A reviewed INV can share a source page with another
                        # INV. Geometry findings follow current Node membership.
                        and (
                            i.code not in {IssueCode.NODE_ROW_PITCH_OUTLIER.value,
                                           IssueCode.NODE_ROW_POLARITY_INCONSISTENT.value}
                            or i.entity_id in node_ids
                        )
                        and (
                            i.code != IssueCode.TRACKER_LENGTH_OUTLIER.value
                            or i.entity_id in node_ids
                            or "tracker_id" in i.params
                        )
                    ),
                )
            )
        )
        if inv_codes == inv.issues and all(a is b for a, b in zip(nodes, inv.nodes)):
            invs.append(inv)
        else:
            invs.append(replace(inv, nodes=tuple(nodes), issues=inv_codes))
    page_numbers = {page.page_number for page in pages}
    return replace(
        result,
        pages=pages,
        # Keep project-level issues visible even when their page is absent.
        issues=tuple(i for i in unique.values() if i.page_number not in page_numbers),
        reviewed_tree=replace(result.reviewed_tree, invs=tuple(invs)),
    )


def annotate_duplicate_inv_names(
    result: ElementRecognitionResult, *, incremental: bool = False,
) -> ElementRecognitionResult:
    """Keep one INV per source page and flag repeated page-level identities."""

    issues = [
        issue for issue in result.all_issues
        if issue.code != IssueCode.DUPLICATE_INV_NAME.value
    ]
    branches_by_name = {}
    for inv in result.reviewed_tree.invs:
        key = inv_identity_key(inv.name)
        page_number = inv.page if inv.page is not None else inv.source.page_number
        if key and page_number is not None:
            branches_by_name.setdefault(key, []).append((inv, page_number))
    for branches in branches_by_name.values():
        pages = sorted({page for _inv, page in branches})
        if len(pages) < 2:
            continue
        pages_text = ", ".join(str(page) for page in pages)
        for inv, page_number in branches:
            issues.append(
                create_issue(
                    IssueCode.DUPLICATE_INV_NAME,
                    page_number=page_number,
                    entity_id=inv.recognition_id or f"p{page_number}:inv",
                    bbox=inv.source.bbox,
                    name=inv.name,
                    pages=pages_text,
                )
            )
    if tuple(issues) == result.all_issues:
        return result
    return with_issues(result, issues, incremental=incremental)


def structure_rename_path(before, after) -> tuple[int, ...] | None:
    """Recognize a single name edit in a structurally shared review tree."""
    def changed_index(old, new):
        if len(old) != len(new):
            return None
        changes = [index for index, (a, b) in enumerate(zip(old, new)) if a is not b]
        return changes[0] if len(changes) == 1 else None

    inv_index = changed_index(before.invs, after.invs)
    if inv_index is None or replace(before, invs=after.invs) != after:
        return None
    old_inv, inv = before.invs[inv_index], after.invs[inv_index]
    if old_inv.name != inv.name and replace(old_inv, name=inv.name) == inv:
        return (inv_index,)
    node_index = changed_index(old_inv.nodes, inv.nodes)
    if node_index is None or replace(old_inv, nodes=inv.nodes) != inv:
        return None
    old_node, node = old_inv.nodes[node_index], inv.nodes[node_index]
    if old_node.name != node.name and replace(
        old_node, name=node.name, ocr_string_count=node.ocr_string_count,
        has_ocr_string_count=node.has_ocr_string_count,
    ) == node:
        return (inv_index, node_index)
    row_index = changed_index(old_node.rows, node.rows)
    manual = (tuple(sorted(set(old_node.manual_fields) | {"rows"}))
              if after.project_type == "LYNX" else old_node.manual_fields)
    if row_index is None or replace(old_node, rows=node.rows, manual_fields=manual) != node:
        return None
    old_row, row = old_node.rows[row_index], node.rows[row_index]
    if old_row.name != row.name and replace(old_row, name=row.name) == row:
        return (inv_index, node_index, row_index)
    return None


def _refresh_renamed_issue_labels(issues, inv, rename_path):
    """Refresh the names in existing geometry findings using saved measurements."""
    node = inv.nodes[rename_path[1]] if len(rename_path) > 1 else None
    node_id = node.recognition_id if node else ""
    inv_node_ids = {n.recognition_id for n in inv.nodes if n.recognition_id}
    for issue in issues:
        params = issue.params
        if (node is None and issue.code == IssueCode.NODE_ROW_PITCH_OUTLIER.value
                and issue.entity_id in inv_node_ids):
            params = {**params, "inv_name": inv.name or "?"}
        elif node_id and (issue.entity_id == node_id or params.get("node_entity_id") == node_id):
            if len(rename_path) == 2 and "name" in params:
                params = {**params, "name": node.name}
            elif len(rename_path) == 3:
                if issue.code == IssueCode.CAB_ROW_UNREACHABLE.value and "rows" in node.manual_fields:
                    continue
                if issue.code == IssueCode.NODE_ROW_POLARITY_INCONSISTENT.value:
                    from .polarity_review import describe_row_polarities

                    params = {**params, "rows": describe_row_polarities(node)}
        if params != issue.params:
            try:
                message = ISSUE_DEFINITIONS[IssueCode(issue.code)].template.format(**params)
            except (KeyError, TypeError, ValueError):
                # Older recognition results can lack catalog parameters.
                message = issue.message
            issue = replace(issue, params=params, message=message)
        yield issue


def annotate_node_row_pitch_outliers(
    result: ElementRecognitionResult,
    tolerance: float | None = None,
) -> ElementRecognitionResult:
    """Compare detected Node row pitches against their own INV branch's median.

    Reuse the original Tracker groups that produced the Row names and Box
    position. Single-row Nodes have no measurable pitch; the neutral 1 px
    fallback from ``group_rows`` must never enter the reference. Manual Row
    edits do not change this detection evidence, while removing a Node or
    moving it to another INV changes which measurements are compared.
    """

    tolerance = GeometryConfig.from_env().agent3_node_row_pitch_tolerance if tolerance is None else tolerance
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("Row pitch tolerance must be finite and non-negative.")
    trackers_by_parent: dict[tuple[int, str], list[BoundingBox]] = {}
    for page in result.pages:
        for detection in page.detections:
            if detection.kind == "Tracker" and detection.parent_id:
                trackers_by_parent.setdefault(
                    (page.page_number, detection.parent_id), []
                ).append(detection.bbox)

    issues = [
        issue for issue in result.all_issues
        if issue.code != IssueCode.NODE_ROW_PITCH_OUTLIER.value
    ]
    for inv in result.reviewed_tree.invs:
        samples = []
        for node in inv.nodes:
            page_number = node.source.page_number
            if not node.recognition_id or page_number is None:
                continue
            boxes = trackers_by_parent.get((page_number, node.recognition_id), [])
            if node.recognition_id in result.raw.get(LAYOUTS_KEY, {}):
                boxes = [d.bbox for d in node_geometry(result, node).trackers]
            pitch = measured_row_pitch(boxes)
            if pitch is not None:
                samples.append((node, page_number, pitch))
        if len(samples) < 2:
            continue
        expected_pitch = median(pitch for _node, _page, pitch in samples)
        for node, page_number, pitch in samples:
            deviation = abs(pitch - expected_pitch) / expected_pitch
            if deviation > tolerance:
                issues.append(
                    create_issue(
                        IssueCode.NODE_ROW_PITCH_OUTLIER,
                        page_number=page_number,
                        entity_id=node.recognition_id,
                        bbox=node.source.bbox,
                        name=node.name,
                        measured=pitch,
                        expected_pitch=expected_pitch,
                        deviation=deviation,
                        inv_name=inv.name or "?",
                    )
                )
    if tuple(issues) == result.all_issues:
        return result
    return with_issues(result, issues)


def refresh_review_issues(
    result: ElementRecognitionResult,
    previous: ElementRecognitionResult,
    *,
    tracker_definitions: tuple[TrackerDefinition, ...] = (),
    expected_inv_names: tuple[str, ...] | None = None,
    reviewed_table_pages: Iterable[int] = (),
    reviewed_scale_pages: Iterable[int] = (),
    recheck_balance_node_ids: Iterable[str] = (),
    rename_path: tuple[int, ...] | None = None,
) -> ElementRecognitionResult:
    """Recheck only edited inputs, preserving unrelated recognition evidence."""

    rename_inv = result.reviewed_tree.invs[rename_path[0]] if rename_path else None
    node_rename = rename_path is not None and len(rename_path) == 2
    renamed_node = rename_inv.nodes[rename_path[1]] if node_rename else None
    scope_page = renamed_node.source.page_number if renamed_node is not None else None

    old_nodes = {
        node.recognition_id: node
        for inv in previous.reviewed_tree.invs
        for node in inv.nodes
        if node.recognition_id and (rename_path is None or (node_rename and node.source.page_number == scope_page))
    }
    nodes = {
        node.recognition_id: node
        for inv in result.reviewed_tree.invs
        for node in inv.nodes
        if node.recognition_id and (rename_path is None or (node_rename and node.source.page_number == scope_page))
    }
    pages = result.pages if rename_path is None else tuple(
        page for page in result.pages if page.page_number == scope_page
    )
    old_pages = {page.page_number: page for page in previous.pages if rename_path is None or page.page_number == scope_page}
    issues = list(result.all_issues)
    from .continuation import consumed_trackers
    consumed = consumed_trackers(result)
    continuation_ids = set(consumed) | set(consumed_trackers(previous)) if rename_path is None else set()
    # Physical parent IDs stay untouched; virtual ownership must also be visible
    # to the GUI and exports, not only to the MCP summary.
    issues = [i for i in issues if not (i.code == IssueCode.UNASSIGNED_TRACKER.value and i.entity_id in continuation_ids)]
    issues.extend(create_issue(IssueCode.UNASSIGNED_TRACKER,page_number=p.page_number,
        entity_id=d.entity_id,bbox=d.bbox) for p in (pages if continuation_ids else ()) for d in p.detections
        if d.kind == "Tracker" and not d.parent_id and d.entity_id in continuation_ids and d.entity_id not in consumed)
    reviewed_table_pages = set(reviewed_table_pages)
    reviewed_scale_pages = set(reviewed_scale_pages)
    old_scales = {scale.page_number: scale for scale in previous.reviewed_tree.page_scales}
    scales = {scale.page_number: scale for scale in result.reviewed_tree.page_scales}
    resolved_execution = []

    def resolve_execution(predicate, reason: str) -> None:
        for issue in issues:
            if predicate(issue):
                record = asdict(issue)
                record["stage"] = issue.stage.value
                record["level"] = issue.level.value
                record["cause_key"] = list(issue.cause_key) if issue.cause_key else None
                resolved_execution.append({**record, "resolution": reason})
        issues[:] = [issue for issue in issues if not predicate(issue)]

    removed = old_nodes.keys() - nodes.keys()
    removed_entities = set(removed)
    for page in pages if removed else ():
        removed_entities.update(
            d.entity_id for d in page.detections if d.parent_id in removed
        )
    issues = [
        i
        for i in issues
        if i.entity_id not in removed_entities or is_execution_issue(i)
    ]

    def discard(entity_ids: set[str], *codes: IssueCode) -> None:
        values = {code.value for code in codes}
        issues[:] = [
            i for i in issues if not (i.entity_id in entity_ids and i.code in values)
        ]

    for page in pages:
        scale = scales.get(page.page_number)
        if (scale is not None
                and (page.page_number in reviewed_scale_pages
                     or scale != old_scales.get(page.page_number))
                and (scale.image_width, scale.image_height) == (page.image_width, page.image_height)):
            resolve_execution(
                lambda issue: issue.page_number == page.page_number and (
                    (issue.code == IssueCode.LYNX_PROVIDER_UNAVAILABLE.value
                     and issue.params.get("component") == "scale")
                    or (issue.code == IssueCode.PAGE_SCALE_COORDINATES_MISMATCH.value
                        and issue.params.get("frame") == "scale")
                ),
                "Page scale replaced or explicitly confirmed with a validated page-aligned scale.",
            )
        page_nodes = [
            node
            for node in nodes.values()
            if node.source.page_number == page.page_number
        ]
        old_page = old_pages.get(page.page_number)
        table_changed = old_page is not None and old_page.table_rows != page.table_rows
        if (table_changed or page.page_number in reviewed_table_pages) and page.table_rows:
            names = [_normalize_name(row.node) for row in page.table_rows]
            if (all(names) and len(set(names)) == len(names)
                    and all(type(row.string_number) is int and row.string_number >= 0
                            for row in page.table_rows)):
                resolve_execution(
                    lambda issue: issue.page_number == page.page_number
                    and issue.code == IssueCode.NODE_STRING_TABLE_FAILED.value,
                    "String table replaced by reviewed non-empty rows.",
                )
        old_page_nodes = [
            node
            for node in old_nodes.values()
            if node.source.page_number == page.page_number
        ]
        names_changed = {(n.recognition_id, n.name) for n in page_nodes} != {
            (n.recognition_id, n.name) for n in old_page_nodes
        }
        if names_changed or table_changed:
            ids = {node.recognition_id for node in page_nodes}
            discard(ids, IssueCode.NODE_NAME_UNMATCHED, IssueCode.DUPLICATE_NODE_NAME)
            if rename_path is not None:
                issues[:] = [i for i in issues if i.page_number != page.page_number
                             or i.code != IssueCode.TABLE_NODE_NOT_DETECTED.value]
            table_names = {_normalize_name(row.node) for row in page.table_rows}
            issues.extend(
                node_name_issues(
                    page.page_number,
                    (
                        (node.recognition_id, node.name, node.source.bbox)
                        for node in page_nodes
                    ),
                    table_names,
                )
            )
            for node in page_nodes:
                normalized = _normalize_name(node.name)
                old = old_nodes.get(node.recognition_id)
                if (
                    old is not None and old.name != node.name
                ) or normalized in table_names:
                    discard({node.recognition_id}, IssueCode.NODE_NAME_NO_MATCH)

    if renamed_node is not None:
        old_node = old_nodes.get(renamed_node.recognition_id)
        needs_balance = old_node and (old_node.ocr_string_count, old_node.has_ocr_string_count) != (
            renamed_node.ocr_string_count, renamed_node.has_ocr_string_count,
        )
    else:
        needs_balance = rename_path is None
    tracker_parent_ids = {d.parent_id for page in (pages if needs_balance else ()) for d in page.detections
                          if d.kind == "Tracker"}
    if needs_balance:
        tracker_parent_ids.update(consumed.values())
    recheck_balance_node_ids = set(recheck_balance_node_ids)
    stale_missing_trackers = {i.entity_id for i in issues
                             if i.code == IssueCode.NODE_HAS_NO_TRACKERS.value} & tracker_parent_ids
    for entity_id, node in nodes.items():
        if renamed_node is not None and node is not renamed_node:
            continue
        old = old_nodes.get(entity_id)
        if old is None:
            continue
        if old.name != node.name and node.name.strip():
            resolve_execution(
                lambda issue: issue.entity_id == entity_id
                and issue.page_number == node.source.page_number
                and issue.code in {
                    IssueCode.NODE_NAME_OCR_FAILED.value,
                    "node_name_review_failed",  # Historical issues from the removed reviewer.
                },
                "Node name manually corrected.",
            )
        context = {
            "page_number": node.source.page_number,
            "entity_id": entity_id,
            "bbox": node.source.bbox,
        }
        if (
            entity_id in recheck_balance_node_ids
            or entity_id in stale_missing_trackers
            or old.rows != node.rows
            or (old.ocr_string_count, old.has_ocr_string_count)
            != (node.ocr_string_count, node.has_ocr_string_count)
        ):
            discard(
                {entity_id},
                IssueCode.TRACKER_STRING_BALANCE_FAILED,
                IssueCode.NODE_HAS_NO_TRACKERS,
            )
            total, quantities = summarize_node_rows(
                node, tracker_definitions=tracker_definitions
            )
            if not quantities:
                # Empty derived Rows can mean string allocation failed, even
                # when the source detections still contain assigned Trackers.
                detected_trackers = entity_id in tracker_parent_ids
                issues.append(
                    create_issue(
                        IssueCode.TRACKER_STRING_BALANCE_FAILED if detected_trackers
                        else IssueCode.NODE_HAS_NO_TRACKERS,
                        name=node.name, **({"ocr_count": node.ocr_string_count} if detected_trackers else {}),
                        **context
                    )
                )
            elif node.has_ocr_string_count and total != node.ocr_string_count:
                issues.append(
                    create_issue(
                        IssueCode.TRACKER_STRING_BALANCE_FAILED,
                        name=node.name,
                        ocr_count=node.ocr_string_count,
                        **context,
                    )
                )
        if old.special_row != node.special_row:
            discard({entity_id}, IssueCode.SINGLE_ROW_BOX_POSITION_AMBIGUOUS)

    old_invs = {
        inv.recognition_id: inv
        for inv in previous.reviewed_tree.invs
        if inv.recognition_id
    }
    invs_to_check = (result.reviewed_tree.invs if rename_path is None else
                     (rename_inv,) if len(rename_path) == 1 else ())
    for inv in invs_to_check:
        old = old_invs.get(inv.recognition_id)
        if old is None or old.name == inv.name:
            continue
        # Keep reviewed warnings attached to their original page/entity.
        page_numbers = {n.source.page_number for n in inv.nodes}
        page_numbers.update((inv.page, inv.source.page_number))
        page_numbers.discard(None)
        ids = {inv.recognition_id, *(f"p{number}:inv" for number in page_numbers)}
        if inv.name.strip():
            discard(
                ids, IssueCode.INV_NAME_AMBIGUOUS, IssueCode.INV_NAME_NOT_RECOGNIZED
            )
        if expected_inv_names is not None:
            discard(ids, IssueCode.INV_NAME_NOT_IN_AGENT2)
            if (
                inv.name.strip()
                and best_agent2_inv_match(inv.name, expected_inv_names) is None
            ):
                issues.append(
                    create_issue(
                        IssueCode.INV_NAME_NOT_IN_AGENT2,
                        inferred=inv.name,
                        expected_text=", ".join(expected_inv_names) or "<empty>",
                        page_number=inv.page or inv.source.page_number,
                        entity_id=inv.recognition_id,
                    )
                )
    if rename_path is None:
        issues = [i for i in issues if i.code != IssueCode.TABLE_NODE_NOT_DETECTED.value]
        issues.extend(missing_node_issues(result))
    else:
        issues = list(_refresh_renamed_issue_labels(issues, rename_inv, rename_path))
    if resolved_execution:
        result = replace(result, raw={
            **result.raw,
            "resolved_execution_issues": [
                *result.raw.get("resolved_execution_issues", []), *resolved_execution,
            ],
        })
    if rename_path is not None:
        updated = with_issues(result, issues, incremental=True)
        return annotate_duplicate_inv_names(updated, incremental=True) if len(rename_path) == 1 else updated
    updated = annotate_duplicate_inv_names(with_issues(result, issues))
    from .polarity_review import annotate_row_polarity

    return annotate_row_polarity(annotate_node_row_pitch_outliers(updated))
