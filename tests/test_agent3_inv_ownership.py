"""Each drawing page retains its own INV branch, including duplicate names."""

from dataclasses import replace

import pytest

from count_and_design.application.ai import BoundingBox
from count_and_design.application.ai_statistics.element_recognition.contracts import (
    ElementDetection,
    ElementPageResult,
    ElementRecognitionResult,
    RecognitionIssueLevel,
)
from count_and_design.application.ai_statistics.element_recognition.issue_review import (
    annotate_duplicate_inv_names,
    refresh_review_issues,
)
from count_and_design.application.ai_statistics.element_recognition.issues import IssueCode
from count_and_design.application.ai_statistics.models import (
    InvDraft,
    NodeDraft,
    ReviewedTree,
    RowDraft,
    SourceReference,
)


pytestmark = [pytest.mark.unit, pytest.mark.regression]


def _result(names, *, page_numbers=None):
    page_numbers = page_numbers or range(1, len(names) + 1)
    invs, pages = [], []
    for name, page in zip(names, page_numbers):
        node_id = f"p{page}:node:1"
        box = BoundingBox(10, 20, 100, 200)
        source = SourceReference(
            page_number=page,
            bbox=box,
            source="agent3:node-crop",
            raw={"ocr_text": f"original-page-{page}-CBX01"},
        )
        node = NodeDraft(
            name=f"original-page-{page}-CBX01",
            recognition_id=node_id,
            source=source,
            rows=(
                RowDraft(
                    name="Row3",
                    recognition_id=f"{node_id}:row:1",
                    rackings=("3 P",),
                    source=source,
                ),
            ),
        )
        invs.append(
            InvDraft(
                name=name,
                page=page,
                recognition_id=f"p{page}:inv",
                source=SourceReference(page_number=page),
                nodes=(node,),
            )
        )
        pages.append(
            ElementPageResult(
                page_number=page,
                inv_name=name,
                image_width=400,
                image_height=300,
                detections=(ElementDetection(node_id, "Node", 0.9, box, page),),
            )
        )
    return ElementRecognitionResult(
        reviewed_tree=ReviewedTree(invs=tuple(invs)), pages=tuple(pages)
    )


def _duplicates(result):
    return [
        issue
        for issue in result.all_issues
        if issue.code == IssueCode.DUPLICATE_INV_NAME.value
    ]


@pytest.mark.parametrize(
    "names",
    [
        ("INV11A105", "INV11A105"),
        ("INV11A105", "INV 11A105"),
        ("INV11A105", "11A105"),
        ("INV11A105", "inv 11 A105"),
    ],
)
def test_duplicate_identity_flags_each_branch_without_replacing_its_display_name(names):
    result = _result(names, page_numbers=[9, 3])

    updated = annotate_duplicate_inv_names(result)

    issues = {issue.entity_id: issue for issue in _duplicates(updated)}
    assert set(issues) == {"p9:inv", "p3:inv"}
    assert [inv.name for inv in updated.reviewed_tree.invs] == list(names)
    for inv in updated.reviewed_tree.invs:
        issue = issues[inv.recognition_id]
        assert issue.level == RecognitionIssueLevel.REVIEW_FINDING
        assert issue.page_number == inv.page
        assert issue.params["name"] == inv.name
        assert [page.strip() for page in issue.params["pages"].split(",")] == ["3", "9"]
        assert IssueCode.DUPLICATE_INV_NAME.value in inv.issues


def test_duplicate_annotation_preserves_each_pages_node_ids_sources_and_rows():
    result = _result(["INV1", "INV1"], page_numbers=[3, 9])

    updated = annotate_duplicate_inv_names(result)

    assert len(updated.reviewed_tree.invs) == 2
    for original, current in zip(result.reviewed_tree.invs, updated.reviewed_tree.invs):
        assert current.recognition_id == original.recognition_id
        assert current.source == original.source
        assert current.nodes == original.nodes
        assert current.nodes[0].recognition_id == f"p{current.page}:node:1"
        assert current.nodes[0].source.page_number == current.page
        assert current.nodes[0].rows[0].name == "Row3"
    assert [page.detections for page in updated.pages] == [
        page.detections for page in result.pages
    ]


def test_every_conflicting_branch_lists_all_conflict_pages_and_unique_inv_is_unmarked():
    result = _result(["INV1", "INV1", "INV1", "INV2"], page_numbers=[9, 3, 12, 5])

    updated = annotate_duplicate_inv_names(result)

    assert {issue.entity_id for issue in _duplicates(updated)} == {
        "p3:inv", "p9:inv", "p12:inv"
    }
    assert all(
        [page.strip() for page in issue.params["pages"].split(",")] == ["3", "9", "12"]
        for issue in _duplicates(updated)
    )
    assert updated.reviewed_tree.invs[-1].issues == ()


def test_empty_and_distinct_inv_names_do_not_generate_duplicates():
    result = _result(["INV1", "INV2", "", " "])

    updated = annotate_duplicate_inv_names(result)

    assert _duplicates(updated) == []
    assert updated.reviewed_tree == result.reviewed_tree


def test_duplicate_page_location_falls_back_to_inv_source():
    result = _result(["INV1", "INV1"], page_numbers=[3, 9])
    first, second = result.reviewed_tree.invs
    result = replace(
        result,
        reviewed_tree=replace(result.reviewed_tree, invs=(first, replace(second, page=None))),
    )

    issues = {issue.entity_id: issue for issue in _duplicates(annotate_duplicate_inv_names(result))}

    assert issues["p9:inv"].page_number == 9
    assert [page.strip() for page in issues["p9:inv"].params["pages"].split(",")] == ["3", "9"]


def test_reannotation_does_not_duplicate_existing_conflict_issues():
    once = annotate_duplicate_inv_names(_result(["INV1", "INV1"]))

    twice = annotate_duplicate_inv_names(once)

    assert len(_duplicates(twice)) == 2
    assert _duplicates(twice) == _duplicates(once)


def test_refresh_after_rename_clears_old_conflicts_without_renaming_nodes():
    previous = annotate_duplicate_inv_names(_result(["INV1", "INV1"]))
    first, second = previous.reviewed_tree.invs
    edited = replace(
        previous,
        reviewed_tree=replace(
            previous.reviewed_tree, invs=(first, replace(second, name="INV2"))
        ),
    )

    updated = refresh_review_issues(edited, previous)

    assert _duplicates(updated) == []
    assert all(IssueCode.DUPLICATE_INV_NAME.value not in inv.issues for inv in updated.reviewed_tree.invs)
    assert [inv.nodes for inv in updated.reviewed_tree.invs] == [first.nodes, second.nodes]


def test_refresh_after_deleting_inv_clears_conflicts_from_retained_page_results():
    previous = annotate_duplicate_inv_names(_result(["INV1", "INV1"]))
    first = previous.reviewed_tree.invs[0]
    edited = replace(
        previous, reviewed_tree=replace(previous.reviewed_tree, invs=(first,))
    )

    updated = refresh_review_issues(edited, previous)

    assert _duplicates(updated) == []
    assert IssueCode.DUPLICATE_INV_NAME.value not in updated.reviewed_tree.invs[0].issues
    assert updated.reviewed_tree.invs[0].nodes == first.nodes
    assert len(updated.pages) == 2


def test_refresh_after_rename_adds_new_conflicts_for_both_page_branches():
    previous = _result(["INV1", "INV2"])
    first, second = previous.reviewed_tree.invs
    edited = replace(
        previous,
        reviewed_tree=replace(
            previous.reviewed_tree, invs=(first, replace(second, name="INV1"))
        ),
    )

    updated = refresh_review_issues(edited, previous)

    assert {issue.entity_id for issue in _duplicates(updated)} == {"p1:inv", "p2:inv"}
