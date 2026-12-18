"""Agent4 keeps same-named page branches and their table evidence separate."""

from dataclasses import replace

import pytest

from count_and_design.application.ai_statistics.element_recognition.contracts import (
    ElementPageResult,
    ElementRecognitionResult,
    NodeStringTableRow,
)
from count_and_design.application.ai_statistics.models import (
    InvDraft,
    NodeDraft,
    ReviewedTree,
    RowDraft,
    SourceReference,
    TrackerQuantity,
)
from count_and_design.application.ai_statistics.validation.service import (
    Agent4ValidationService,
    element_review_to_validation_payload,
    validation_report_to_export_payload,
)


pytestmark = [pytest.mark.unit, pytest.mark.regression]


def _same_named_page_branches():
    invs = []
    pages = []
    for page, count, missing_sequence, missing_count in ((1, 10, 2, 12), (2, 20, 3, 23)):
        invs.append(
            InvDraft(
                name="INV1",
                page=page,
                recognition_id=f"p{page}:inv",
                nodes=(
                    NodeDraft(
                        name="INV1-CBX-01",
                        recognition_id=f"p{page}:node:1",
                        source=SourceReference(page_number=page),
                        ocr_string_count=count,
                        has_ocr_string_count=True,
                        tracker_counts=(TrackerQuantity("1-string", count),),
                        rows=(RowDraft(f"Page{page}-Row1", rackings=(f"{count} P",)),),
                    ),
                ),
            )
        )
        pages.append(
            ElementPageResult(
                page,
                "INV1",
                100,
                100,
                table_rows=(
                    NodeStringTableRow("INV1-CBX-01", count),
                    NodeStringTableRow(f"INV1-CBX-{missing_sequence:02d}", missing_count),
                ),
            )
        )
    return ElementRecognitionResult(
        reviewed_tree=ReviewedTree(invs=tuple(invs)), pages=tuple(pages)
    )


@pytest.mark.parametrize("include_owner_id", [True, False])
def test_same_named_inv_branches_only_compare_their_own_page_table(include_owner_id):
    """Both new owner IDs and legacy page anchors prevent cross-page leakage."""

    payload = element_review_to_validation_payload(_same_named_page_branches())
    if not include_owner_id:
        for row in payload["table_rows"]:
            row.pop("inv_recognition_id")

    report = Agent4ValidationService().validate({"tracker_totals": []}, payload)

    assert [(inv.inv_name, inv.page, inv.recognition_id) for inv in report.inv_comparisons] == [
        ("INV1", 1, "p1:inv"),
        ("INV1", 2, "p2:inv"),
    ]
    assert [
        [(node.node_name, node.ocr_total, node.source.page_number) for node in inv.nodes]
        for inv in report.inv_comparisons
    ] == [
        [("INV1-CBX-01", 10, 1), ("INV1-CBX-02", 12, 1)],
        [("INV1-CBX-01", 20, 2), ("INV1-CBX-03", 23, 2)],
    ]
    assert [inv.ocr_total for inv in report.inv_comparisons] == [22, 43]
    assert [inv.calculated_total for inv in report.inv_comparisons] == [10, 20]
    assert [inv.nodes[0].recognition_id for inv in report.inv_comparisons] == [
        "p1:node:1", "p2:node:1"
    ]

    exported = validation_report_to_export_payload(report)
    assert [inv["name"] for inv in exported["invs"]] == ["INV1", "INV1"]
    assert [
        [row["name"] for row in inv["nodes"][0]["rows"]]
        for inv in exported["invs"]
    ] == [["Page1-Row1"], ["Page2-Row1"]]
    assert [len(inv["nodes"]) for inv in exported["invs"]] == [1, 1]


def test_deleting_a_duplicate_inv_does_not_give_its_table_to_the_surviving_namesake():
    result = _same_named_page_branches()
    result = replace(
        result,
        reviewed_tree=replace(result.reviewed_tree, invs=(result.reviewed_tree.invs[1],)),
    )

    payload = element_review_to_validation_payload(result)
    report = Agent4ValidationService().validate({"tracker_totals": []}, payload)

    assert {row["page"] for row in payload["table_rows"]} == {2}
    assert {row["inv_recognition_id"] for row in payload["table_rows"]} == {"p2:inv"}
    assert [node.node_name for node in report.inv_comparisons[0].nodes] == [
        "INV1-CBX-01", "INV1-CBX-03"
    ]
    assert report.inv_comparisons[0].ocr_total == 43


def test_unique_legacy_inv_without_page_or_recognition_id_keeps_its_table_rows():
    result = ElementRecognitionResult(
        reviewed_tree=ReviewedTree(invs=(InvDraft("INV1"),)),
        pages=(
            ElementPageResult(
                13, "INV1", 100, 100,
                table_rows=(NodeStringTableRow("INV1-CBX-01", 18),),
            ),
        ),
    )
    payload = element_review_to_validation_payload(result)
    for row in payload["table_rows"]:
        row.pop("inv_recognition_id")
        row.pop("page")

    report = Agent4ValidationService().validate({"tracker_totals": []}, payload)

    assert len(report.inv_comparisons) == 1
    assert [node.node_name for node in report.inv_comparisons[0].nodes] == ["INV1-CBX-01"]
    assert report.inv_comparisons[0].ocr_total == 18
