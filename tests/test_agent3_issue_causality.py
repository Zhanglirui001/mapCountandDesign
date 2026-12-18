import pytest

from count_and_design.application.ai_statistics.element_recognition.contracts import (
    RecognitionIssueLevel,
)
from count_and_design.application.ai_statistics.element_recognition.issue_causality import (
    build_issue_groups,
    resolve_issue_causality,
)
from count_and_design.application.ai_statistics.element_recognition.issues import (
    IssueCode,
    create_issue,
)

pytestmark = pytest.mark.unit


def test_table_cascade_is_regrouped_when_the_cause_disappears():
    table = create_issue(IssueCode.NODE_STRING_TABLE_FAILED, entity_id="table", detail="offline")
    name = create_issue(IssueCode.NODE_NAME_UNMATCHED, entity_id="n1", name="Node1")
    balance = create_issue(
        IssueCode.TRACKER_STRING_BALANCE_FAILED,
        entity_id="n1",
        name="Node1",
        ocr_count=0,
    )
    row = create_issue(
        IssueCode.CAB_ROW_UNREACHABLE,
        entity_id="n1:row:1",
        name="Node1",
        row="Row1",
        node_entity_id="n1",
        reason="classification_unavailable",
    )

    grouped = build_issue_groups((table, name, balance, row))
    assert len(grouped) == 1
    assert grouped[0].root == table
    assert len(grouped[0].derived) == 3
    assert row.cause_key is None
    assert grouped[0].derived[-1].cause_key == balance.key

    regrouped = build_issue_groups((name, balance, row))
    assert len(regrouped) == 1
    assert regrouped[0].root.level == RecognitionIssueLevel.REVIEW_FINDING
    assert regrouped[0].root.code == name.code
    assert len(regrouped[0].derived) == 2


def test_detection_and_scale_causes_are_instance_specific():
    box_failure = create_issue(
        IssueCode.BOX_DETECTION_FAILED, page_number=1, entity_id="box-model", detail="offline"
    )
    no_box = create_issue(IssueCode.NODE_HAS_NO_BOX, page_number=1, entity_id="n1", name="Node1")
    grouped = build_issue_groups((box_failure, no_box))
    assert grouped[0].derived[0].cause_key == box_failure.key

    promoted = build_issue_groups((no_box,))
    assert promoted[0].root.level == RecognitionIssueLevel.REVIEW_FINDING
    assert promoted[0].root.cause_key is None

    mismatch = create_issue(IssueCode.PAGE_SCALE_COORDINATES_MISMATCH, page_number=1, page=1)
    missing = create_issue(IssueCode.PAGE_SCALE_MISSING, page_number=1, page=1)
    scaled = build_issue_groups((mismatch, missing))
    assert scaled[0].root == mismatch
    assert scaled[0].derived[0].level == RecognitionIssueLevel.DERIVED_IMPACT
    assert scaled[0].derived[0].cause_key == mismatch.key


def test_failed_table_keeps_one_naming_observation_per_node():
    table = create_issue(IssueCode.NODE_STRING_TABLE_FAILED, page_number=33, detail="empty")
    unmatched = create_issue(
        IssueCode.NODE_NAME_UNMATCHED, page_number=33, entity_id="p33:node:1", name="Node1",
    )
    no_match = create_issue(
        IssueCode.NODE_NAME_NO_MATCH, page_number=33, entity_id="p33:node:1", name="Node1",
    )
    other_page = create_issue(
        IssueCode.NODE_NAME_NO_MATCH, page_number=34, entity_id="p34:node:1", name="Node1",
    )
    groups = build_issue_groups((table, unmatched, no_match, other_page))
    assert [group.root for group in groups] == [table, other_page]
    assert [issue.key for issue in groups[0].derived] == [unmatched.key]
    assert groups[0].derived[0].cause_key == table.key

    only_no_match = build_issue_groups((table, no_match))
    assert len(only_no_match) == 1
    assert only_no_match[0].derived[0].cause_key == table.key


def test_lynx_missing_label_box_is_chained_to_cluster_failure():
    cluster = create_issue(
        IssueCode.LYNX_PROVIDER_UNAVAILABLE,
        page_number=1,
        entity_id="cluster",
        detail="cluster offline",
        component="cluster",
        error_type="service",
    )
    label_box = create_issue(
        IssueCode.LYNX_PROVIDER_UNAVAILABLE,
        page_number=1,
        entity_id="label-box",
        detail="complete Label-Box results",
        component="label_box",
        error_type="missing_input",
    )
    unmatched = create_issue(
        IssueCode.NODE_BOX_UNMATCHED, page_number=1, entity_id="n1", name="Node1"
    )
    groups = build_issue_groups((cluster, label_box, unmatched))
    assert len(groups) == 1
    assert groups[0].root == cluster
    assert {issue.code for issue in groups[0].derived} == {
        IssueCode.LYNX_PROVIDER_UNAVAILABLE.value,
        IssueCode.NODE_BOX_UNMATCHED.value,
    }


def test_cab_page_review_preserves_direct_causes_and_dissolves_after_repair():
    def finding(code, entity):
        return create_issue(code, page_number=18, entity_id=entity, name=entity)

    route = finding(IssueCode.CAB_PATH_UNREACHABLE, "n1")
    first = finding(IssueCode.CAB_ROWS_FROM_LOCAL_GEOMETRY, "n1")
    relation = finding(IssueCode.NODE_BOX_UNMATCHED, "n2")
    second = finding(IssueCode.CAB_ROWS_FROM_LOCAL_GEOMETRY, "n2")
    box = finding(IssueCode.BOX_NODE_UNMATCHED, "b1")
    observations = (first, route, relation, second, box)
    resolved = resolve_issue_causality(observations)
    assert resolve_issue_causality(resolved) == resolved
    group, = build_issue_groups(resolved)
    assert group.root.code == "cab_connectivity_review"
    assert group.root.params == {"count": 2, "box_count": 1}
    assert {i.key: i.cause_key for i in group.derived} == {
        first.key: route.key, second.key: relation.key,
        route.key: group.root.key, relation.key: group.root.key, box.key: group.root.key,
    }

    # A saved summary and old links must not survive a change in the evidence.
    remaining = [i for i in resolved if i.entity_id != "n2"]
    one, extra = build_issue_groups(remaining)
    assert one.root == route and one.derived[0].cause_key == route.key
    assert extra.root == box
    lone, = build_issue_groups(one.derived)
    assert lone.root == first


def test_cab_review_does_not_absorb_unrelated_assignments_or_cross_pages():
    routes = tuple(create_issue(IssueCode.CAB_PATH_UNREACHABLE, page_number=1, entity_id=n, name=n)
                   for n in ("n1", "n2"))
    box = create_issue(IssueCode.BOX_NODE_UNMATCHED, page_number=1, entity_id="b1", name="B")
    unmatched = create_issue(IssueCode.NODE_BOX_UNMATCHED, page_number=1, entity_id="n3", name="C")
    local = create_issue(IssueCode.CAB_ROWS_FROM_LOCAL_GEOMETRY, page_number=2, entity_id="n3", name="C")
    groups = build_issue_groups((*routes, box, unmatched, local))
    assert {g.root.key for g in groups if not g.derived} == {box.key, unmatched.key, local.key}
    batch, = (g for g in groups if g.derived)
    assert {i.key for i in batch.derived} == {i.key for i in routes}

    provider = create_issue(IssueCode.LYNX_PROVIDER_UNAVAILABLE, page_number=1,
                            component="cab", detail="offline")
    failed, = build_issue_groups((*routes, provider))
    assert failed.root == provider
    assert all(i.cause_key == provider.key for i in failed.derived)
