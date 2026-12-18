"""Keep same-named INV page branches distinct in Agent4 and review navigation."""

from dataclasses import replace

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from conftest import png_bytes
from count_and_design.application.ai_statistics.element_recognition.contracts import (
    ElementPageResult,
    ElementRecognitionResult,
)
from count_and_design.application.ai_statistics.models import (
    InvDraft,
    NodeDraft,
    ReviewedTree,
    RowDraft,
    SourceReference,
    ValidationInvComparison,
    ValidationNodeComparison,
    ValidationReport,
)
from count_and_design.gui.views.ai_statistics.pages.element_recognition import (
    ElementRecognitionPage,
)
from count_and_design.gui.views.ai_statistics.pages.validation import ValidationPage

pytestmark = pytest.mark.integration


_INV_NAME = "INV11A106"


def _comparison(page_number: int, *, linked: bool = True) -> ValidationInvComparison:
    node = ValidationNodeComparison(
        inv_name=_INV_NAME,
        node_name=f"Page{page_number}-Node",
        calculated_total=page_number,
        ocr_total=page_number,
        recognition_id=f"p{page_number}:node:1" if linked else "",
        source=SourceReference(page_number=page_number),
    )
    return ValidationInvComparison(
        inv_name=_INV_NAME,
        page=page_number,
        node_count=1,
        calculated_total=page_number,
        ocr_total=page_number,
        nodes=(node,),
        recognition_id=f"p{page_number}:inv" if linked else "",
    )


def _click_row(table, row: int) -> None:
    item = table.item(row, 0)
    assert item is not None
    QTest.mouseClick(
        table.viewport(),
        Qt.MouseButton.LeftButton,
        pos=table.visualItemRect(item).center(),
    )


@pytest.mark.parametrize("linked", [True, False])
def test_duplicate_inv_selection_retains_its_nodes_across_filters_and_redraws(
    qapp, linked: bool
) -> None:
    """Selecting a duplicate name keeps its page's details with or without IDs."""

    first = _comparison(55, linked=linked)
    second = _comparison(56, linked=linked)
    page = ValidationPage()
    try:
        page.set_report(ValidationReport(inv_comparisons=(first, second)))
        page.resize(900, 700)
        page.show()
        qapp.processEvents()

        _click_row(page._inv_table, 1)
        assert page._inv_table.currentRow() == 1
        assert page._visible_node_comparisons == second.nodes
        assert page._node_table.item(0, 0).text() == "Page56-Node"

        page._set_inv_filter("passed")
        page._inv_search.setText(_INV_NAME)
        page.retranslate()
        assert page._inv_table.currentRow() == 1
        assert page._visible_node_comparisons == second.nodes

        page._inv_search.setText("no matching INV")
        assert page._node_table.rowCount() == 0
        page._inv_search.clear()
        assert page._inv_table.currentRow() == 1
        assert page._visible_node_comparisons == second.nodes
    finally:
        page.close()


def test_duplicate_inv_selection_follows_stable_id_after_rename_and_reordering(
    qapp,
) -> None:
    """A reviewed rename and a report reorder must not select another page."""

    first = _comparison(55)
    second = _comparison(56)
    page = ValidationPage()
    try:
        page.set_report(ValidationReport(inv_comparisons=(first, second)))
        page.resize(900, 700)
        page.show()
        qapp.processEvents()
        _click_row(page._inv_table, 1)

        renamed = replace(second, inv_name="INV11A105")
        page.set_report(ValidationReport(inv_comparisons=(renamed, first)))
        assert page._inv_table.currentRow() == 0
        assert page._inv_table.item(0, 0).text() == "INV11A105"
        assert page._visible_node_comparisons == second.nodes
    finally:
        page.close()


def _review_result() -> ElementRecognitionResult:
    invs = []
    for page_number in (55, 56):
        source = SourceReference(page_number=page_number)
        node = NodeDraft(
            name="CBX01",
            recognition_id=f"p{page_number}:node:1",
            source=source,
            rows=(RowDraft(name=f"Page{page_number}-Row"),),
        )
        nodes = (node,)
        if page_number == 55:
            nodes += (
                NodeDraft(
                    name="CBX02",
                    recognition_id="p55:node:2",
                    source=source,
                ),
            )
        invs.append(
            InvDraft(
                name=_INV_NAME,
                page=page_number,
                recognition_id=f"p{page_number}:inv",
                source=source,
                nodes=nodes,
            )
        )
    return ElementRecognitionResult(
        reviewed_tree=ReviewedTree(invs=tuple(invs)),
        pages=tuple(
            ElementPageResult(number, _INV_NAME, 200, 150) for number in (55, 56)
        ),
    )


def test_table_only_node_navigation_uses_the_requested_duplicate_inv_page(qapp) -> None:
    """An unlinked Agent4 row must resolve its page, even if names are shared."""

    page = ElementRecognitionPage()
    try:
        page.set_result(
            _review_result(),
            page_images={number: png_bytes(200, 150) for number in (55, 56)},
        )
        assert page.reveal_node(_INV_NAME, "CBX01", page=56)
        assert page.page_combo.currentData() == 56
        assert page._selected_path() == (1, 0)
        assert page._object_at(page._selected_path()).rows[0].name == "Page56-Row"

        # A table-only row absent from this page must not select a same-named
        # structure Node belonging to the other page.
        assert not page.reveal_node(_INV_NAME, "CBX02", page=56)
        assert page.page_combo.currentData() == 56
        assert page._selected_path() == (1, 0)

        assert page.reveal_inv(_INV_NAME, page=56)
        assert page._selected_path() == (1,)
        assert page.page_combo.currentData() == 56
    finally:
        page.close()


def test_review_navigation_keeps_recognition_id_priority_over_old_names(qapp) -> None:
    """A stable recognition link still finds a renamed page branch."""

    result = _review_result()
    second = result.reviewed_tree.invs[1]
    renamed = replace(second, name="INV11A105")
    result = replace(
        result,
        reviewed_tree=replace(
            result.reviewed_tree, invs=(result.reviewed_tree.invs[0], renamed)
        ),
    )
    page = ElementRecognitionPage()
    try:
        page.set_result(
            result,
            page_images={number: png_bytes(200, 150) for number in (55, 56)},
        )
        assert page.reveal_inv(_INV_NAME, recognition_id="p56:inv", page=55)
        assert page._selected_path() == (1,)
        assert page.page_combo.currentData() == 56
    finally:
        page.close()
