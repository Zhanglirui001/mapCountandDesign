"""Deterministic, instance-level causality for Agent3 observations."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace

from .contracts import RecognitionIssue, RecognitionIssueLevel
from .issues import ISSUE_DEFINITIONS, ISSUE_STAGES, IssueCode, IssueLifetime, create_issue


IssueKey = tuple[str, int | None, str]

# New page results participate automatically. Execution failures retain their
# own evidence and stay actionable even when a Matchline is present.
_MATCHLINE_IMPACTS = frozenset(
    code.value for code, definition in ISSUE_DEFINITIONS.items()
    if definition.lifetime == IssueLifetime.RESULT and code != IssueCode.MATCHLINE_DETECTED
)


@dataclass(frozen=True)
class RecognitionIssueGroup:
    root: RecognitionIssue
    derived: tuple[RecognitionIssue, ...] = ()

    @property
    def observation_count(self) -> int:
        return 1 + len(self.derived)


def _cab_connectivity_groups(
    issues: list[RecognitionIssue],
) -> Iterator[tuple[RecognitionIssue, tuple[RecognitionIssue, ...]]]:
    """Combine unresolved route reviews without guessing individual Box owners."""
    local_causes = {
        issue.cause_key for issue in issues
        if issue.code == IssueCode.CAB_ROWS_FROM_LOCAL_GEOMETRY.value
    }
    nodes = defaultdict(list)
    boxes = defaultdict(list)
    for issue in issues:
        page = issue.page_number
        if page is None or not issue.entity_id or issue.level != RecognitionIssueLevel.REVIEW_FINDING:
            continue
        if issue.code == IssueCode.CAB_PATH_UNREACHABLE.value:
            nodes[page].append(issue)
        elif issue.code == IssueCode.NODE_BOX_UNMATCHED.value and issue.key in local_causes:
            nodes[page].append(issue)
        elif issue.code == IssueCode.BOX_NODE_UNMATCHED.value:
            boxes[page].append(issue)

    for page, routes in nodes.items():
        count = len({issue.entity_id for issue in routes})
        if count <= 1:
            continue
        # Orphan Boxes only belong in a relation review when Nodes also lack
        # matches. A broken route to an assigned Box cannot explain an extra Box.
        unmatched = any(issue.code == IssueCode.NODE_BOX_UNMATCHED.value for issue in routes)
        related_boxes = boxes[page] if unmatched else []
        summary = create_issue(
            IssueCode.CAB_CONNECTIVITY_REVIEW, page_number=page,
            count=count, box_count=len(related_boxes),
        )
        yield summary, (*routes, *related_boxes)


def resolve_issue_causality(
    issues: Iterable[RecognitionIssue],
) -> tuple[RecognitionIssue, ...]:
    """Group findings using current pipeline evidence."""

    # Rebuild page summaries from the remaining observations after every edit.
    issues = tuple(i for i in issues if i.code != IssueCode.CAB_CONNECTIVITY_REVIEW.value)
    failed_table_pages = {
        issue.page_number for issue in issues if issue.code == IssueCode.NODE_STRING_TABLE_FAILED.value
    }
    unmatched_nodes = {
        (issue.page_number, issue.entity_id) for issue in issues
        if issue.code == IssueCode.NODE_NAME_UNMATCHED.value and issue.page_number in failed_table_pages
    }
    resolved = []
    for issue in issues:
        if (issue.code == IssueCode.NODE_NAME_NO_MATCH.value
                and (issue.page_number, issue.entity_id) in unmatched_nodes):
            continue
        try:
            code = IssueCode(issue.code)
        except ValueError:
            resolved.append(issue)
            continue
        resolved.append(replace(
            issue,
            stage=ISSUE_STAGES[code],
            level=ISSUE_DEFINITIONS[code].level,
            cause_key=None,
        ))
    positions = {issue.key: index for index, issue in enumerate(resolved)}

    def derive(target: RecognitionIssue, cause: RecognitionIssue) -> None:
        current = resolved[positions[target.key]]
        if (current.level == RecognitionIssueLevel.DERIVED_IMPACT
                or current.key == cause.key or current.page_number != cause.page_number):
            return
        resolved[positions[target.key]] = replace(
            current,
            level=RecognitionIssueLevel.DERIVED_IMPACT,
            cause_key=cause.key,
        )

    def derive_page(cause: RecognitionIssue | None, *targets: IssueCode) -> None:
        if cause is None:
            return
        for target in tuple(resolved):
            if target.code in {item.value for item in targets} and target.page_number == cause.page_number:
                derive(target, cause)

    for issue in tuple(resolved):
        if issue.code != IssueCode.TRACKER_DETECTION_FAILED.value:
            continue
        derive_page(
            issue,
            IssueCode.TABLE_NODE_NOT_DETECTED,
            IssueCode.INV_NAME_NOT_RECOGNIZED,
            IssueCode.UNASSIGNED_BOX,
        )

    for issue in tuple(resolved):
        page = issue.page_number
        if issue.code == IssueCode.BOX_DETECTION_FAILED.value:
            derive_page(issue, IssueCode.NODE_HAS_NO_BOX)
        elif issue.code == IssueCode.NODE_STRING_TABLE_FAILED.value:
            derive_page(
                issue,
                IssueCode.NODE_NAME_NO_MATCH,
                IssueCode.NODE_NAME_UNMATCHED,
                IssueCode.TRACKER_STRING_BALANCE_FAILED,
            )
        elif issue.code == IssueCode.PAGE_SCALE_COORDINATES_MISMATCH.value:
            derive_page(issue, IssueCode.PAGE_SCALE_MISSING)

    for cause in tuple(resolved):
        if cause.code not in {IssueCode.NODE_NAME_OCR_FAILED.value, IssueCode.NODE_NAME_NO_MATCH.value}:
            continue
        for target in tuple(resolved):
            if target.entity_id != cause.entity_id:
                continue
            if target.code in {IssueCode.NODE_NAME_UNMATCHED.value, IssueCode.TRACKER_STRING_BALANCE_FAILED.value}:
                derive(target, cause)

    for cause in tuple(resolved):
        if cause.code != IssueCode.NODE_NAME_UNMATCHED.value:
            continue
        for target in tuple(resolved):
            if target.code == IssueCode.TRACKER_STRING_BALANCE_FAILED.value and target.entity_id == cause.entity_id:
                derive(target, cause)

    providers = [
        issue for issue in resolved if issue.code == IssueCode.LYNX_PROVIDER_UNAVAILABLE.value
    ]
    pages = {issue.page_number for issue in providers}
    for page in pages:
        cluster = next((i for i in providers if i.page_number == page and i.params.get("component") == "cluster"), None)
        label_box = next((i for i in providers if i.page_number == page and i.params.get("component") == "label_box"), None)
        cab = next((i for i in providers if i.page_number == page and i.params.get("component") == "cab"), None)
        scale = next((i for i in providers if i.page_number == page and i.params.get("component") == "scale"), None)
        if cluster is not None and label_box is not None and label_box.params.get("error_type") == "missing_input":
            derive(label_box, cluster)
        relation_cause = label_box or cab
        for target in tuple(resolved):
            if target.page_number != page:
                continue
            if target.code in {IssueCode.NODE_BOX_UNMATCHED.value, IssueCode.BOX_NODE_UNMATCHED.value}:
                if relation_cause is not None:
                    derive(target, relation_cause)
            elif target.code == IssueCode.CAB_PATH_UNREACHABLE.value and cab is not None:
                derive(target, cab)
            elif target.code == IssueCode.PAGE_SCALE_MISSING.value and scale is not None:
                derive(target, scale)

    for cause in tuple(resolved):
        if cause.code != IssueCode.TRACKER_STRING_BALANCE_FAILED.value:
            continue
        for target in tuple(resolved):
            if target.code != IssueCode.CAB_ROW_UNREACHABLE.value:
                continue
            if target.params.get("node_entity_id", target.entity_id.split(":row:", 1)[0]) == cause.entity_id:
                derive(target, cause)

    # Initial recognition and manual refresh emit these pairs in opposite orders.
    for target in resolved:
        if target.code != IssueCode.CAB_ROWS_FROM_LOCAL_GEOMETRY.value or not target.entity_id:
            continue
        for code in (IssueCode.CAB_PATH_UNREACHABLE, IssueCode.NODE_BOX_UNMATCHED):
            index = positions.get((code.value, target.page_number, target.entity_id))
            if index is not None:
                derive(target, resolved[index])
                break

    matchlines = {
        issue.page_number: issue for issue in resolved
        if issue.code == IssueCode.MATCHLINE_DETECTED.value and issue.page_number is not None
    }
    if matchlines:
        for target in tuple(resolved):
            cause = matchlines.get(target.page_number)
            if cause is not None and target.code in _MATCHLINE_IMPACTS:
                derive(target, cause)

    # Keep a page review in the position of its first finding in the list.
    summaries = {}
    for summary, targets in _cab_connectivity_groups(resolved):
        summaries[min(positions[target.key] for target in targets)] = summary
        for target in targets:
            derive(target, summary)
    for index in sorted(summaries, reverse=True):
        resolved.insert(index, summaries[index])

    return tuple(resolved)


def build_issue_groups(
    issues: Iterable[RecognitionIssue],
) -> tuple[RecognitionIssueGroup, ...]:
    """Build two-level root/impact groups while retaining every observation."""

    resolved = resolve_issue_causality(issues)
    by_key = {issue.key: issue for issue in resolved}
    children: dict[IssueKey, list[RecognitionIssue]] = {}

    def root_key(issue: RecognitionIssue) -> IssueKey:
        seen = set()
        current = issue
        while current.level == RecognitionIssueLevel.DERIVED_IMPACT:
            if current.cause_key is None or current.cause_key not in by_key:
                raise ValueError(f"Derived issue has no current cause: {current.key}")
            if current.key in seen:
                raise ValueError(f"Issue causality cycle: {current.key}")
            seen.add(current.key)
            current = by_key[current.cause_key]
        return current.key

    for issue in resolved:
        if issue.level == RecognitionIssueLevel.DERIVED_IMPACT:
            children.setdefault(root_key(issue), []).append(issue)
    groups = [
        RecognitionIssueGroup(issue, tuple(children.get(issue.key, ())))
        for issue in resolved if issue.level != RecognitionIssueLevel.DERIVED_IMPACT
    ]
    return tuple(sorted(
        groups,
        key=lambda group: group.root.level != RecognitionIssueLevel.ROOT_CAUSE,
    ))
