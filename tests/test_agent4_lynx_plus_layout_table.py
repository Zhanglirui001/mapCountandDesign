"""Agent4 LYNX Plus Cluster layout validation table (mock data)."""

from __future__ import annotations

import pytest

from count_and_design.application.ai_statistics.models import (
    AutoMetric,
    InvDraft,
    NodeDraft,
    PROJECT_TYPE_OPTIONS,
    ReviewedTree,
)
from count_and_design.application.ai_statistics.validation import (
    Agent4ValidationError,
    Agent4ValidationService,
    reviewed_tree_to_validation_payload,
)
from count_and_design.application.ai_statistics.validation.drawing_scale import (
    drawing_scale_to_dict,
    parse_drawing_scale,
)
from count_and_design.application.ai_statistics.validation.lynx_plus_layout_mock import (
    lynx_plus_layout_rows_for_inv,
    lynx_plus_layout_rows_from_tree,
    sample_lynx_plus_drawing_scale,
    sample_lynx_plus_layout_validation_rows,
    sample_lynx_plus_structure_payload,
    total_cab_matches_horizontal_plus_vertical,
)
from count_and_design.application.ai_statistics.validation.lynx_plus_measurements import (
    cab_metric_value,
    parse_cab_length_to_feet,
)
from count_and_design.gui.views.ai_statistics.pages.validation import ValidationPage
from conftest import sample_agent2_validation_payload, sample_agent3_validation_payload


def test_drawing_scale_object_round_trips_in_structure_payload() -> None:
    scale = sample_lynx_plus_drawing_scale()
    assert parse_drawing_scale(drawing_scale_to_dict(scale)) == scale

    from count_and_design.models.drawing_scale import DrawingScale

    tree = ReviewedTree(
        project_type="LYNX",
        page_scales=(
            DrawingScale(
                page_number=1,
                feet_per_pixel=scale.feet_per_pixel,
                pixels_per_inch=scale.pixels_per_inch,
            ),
        ),
        lynx_plus_layout_scale=scale,
        invs=(),
    )
    payload = reviewed_tree_to_validation_payload(tree)
    assert payload["scale"] == {
        "pixels_per_inch": 250,
        "feet_per_pixel": 0.63,
        "feet_per_inch": 80,
    }

    report = Agent4ValidationService().validate(
        sample_agent2_validation_payload(),
        payload,
    )
    assert report.reviewed_tree is not None
    assert report.reviewed_tree.page_scales[0].feet_per_pixel == scale.feet_per_pixel
    assert report.reviewed_tree.page_scales[0].pixels_per_inch == scale.pixels_per_inch


def test_drawing_scale_rejects_legacy_string() -> None:
    import pytest

    with pytest.raises(Agent4ValidationError):
        Agent4ValidationService().validate(
            sample_agent2_validation_payload(),
            {
                **reviewed_tree_to_validation_payload(
                    ReviewedTree(project_type="LYNX", invs=())
                ),
                "scale": "1:80",
            },
        )


def test_total_cab_length_status_requires_horizontal_plus_vertical() -> None:
    assert total_cab_matches_horizontal_plus_vertical(23, 12, 11) is True
    assert total_cab_matches_horizontal_plus_vertical(24, 12, 11) is False
    assert total_cab_matches_horizontal_plus_vertical(None, 12, 11) is False

    matching = ReviewedTree(
        project_type="LYNX",
        invs=(
            InvDraft(
                name="INV1",
                nodes=(
                    NodeDraft(
                        name="Node1",
                        associated_box="Box",
                        total_cab_length=AutoMetric(23, is_auto=True),
                        total_horizontal_cab_length=AutoMetric(12, is_auto=True),
                        total_vertical_cab_length=AutoMetric(11, is_auto=True),
                    ),
                ),
            ),
        ),
    )
    mismatch = ReviewedTree(
        project_type="LYNX",
        invs=(
            InvDraft(
                name="INV1",
                nodes=(
                    NodeDraft(
                        name="Node1",
                        associated_box="Box",
                        total_cab_length=AutoMetric(25, is_auto=True),
                        total_horizontal_cab_length=AutoMetric(12, is_auto=True),
                        total_vertical_cab_length=AutoMetric(11, is_auto=True),
                    ),
                ),
            ),
        ),
    )
    assert lynx_plus_layout_rows_from_tree(matching)[0].passed is True
    assert lynx_plus_layout_rows_from_tree(mismatch)[0].passed is False


def test_empty_cab_lengths_still_show_auto_when_cab_status_auto() -> None:
    _, auto = cab_metric_value("", cab_auto=True)
    assert auto is True
    _, auto_off = cab_metric_value("", cab_auto=False)
    assert auto_off is False

    tree = ReviewedTree(
        project_type="LYNX",
        invs=(
            InvDraft(
                name="INV1",
                nodes=(
                    NodeDraft(
                        name="LBD-01",
                        associated_box="Cluster1/Box1",
                        cab_status="auto",
                    ),
                ),
            ),
        ),
    )
    row = lynx_plus_layout_rows_from_tree(tree)[0]
    assert row.box_position_text == ""
    assert row.total_cab_auto is True
    assert row.horizontal_cab_auto is True
    assert row.vertical_cab_auto is True


def test_cab_length_parsing_uses_length_not_ft_suffix() -> None:
    assert parse_cab_length_to_feet("18.288m") == pytest.approx(60, abs=0.01)
    assert parse_cab_length_to_feet("12.192m") == pytest.approx(40, abs=0.01)
    feet, auto = cab_metric_value("6.096m", cab_auto=True)
    assert feet == pytest.approx(20, abs=0.01)
    assert auto is True
    assert parse_cab_length_to_feet("not-a-length") is None

    tree = ReviewedTree(
        project_type="LYNX",
        invs=(
            InvDraft(
                name="INV1",
                nodes=(
                    NodeDraft(
                        name="Node1",
                        associated_box="Box",
                        total_cab_length="18.288m",
                        total_horizontal_cab_length="12.192m",
                        total_vertical_cab_length="6.096m",
                    ),
                ),
            ),
        ),
    )
    row = lynx_plus_layout_rows_from_tree(tree)[0]
    assert row.box_position_text == "18.288m"
    assert row.passed is True


def test_lynx_plus_latest_structure_json_round_trips() -> None:
    payload = sample_lynx_plus_structure_payload()
    report = Agent4ValidationService().validate(
        {"tracker_totals": [], "grand_total": 0},
        payload,
    )
    assert report.reviewed_tree is not None
    assert len(report.reviewed_tree.invs) == 2
    assert len(report.reviewed_tree.invs[0].nodes) == 2
    assert len(report.reviewed_tree.invs[1].nodes) == 2
    node = report.reviewed_tree.invs[0].nodes[0]
    assert node.associated_box == "Cluster 1/Box 01"
    assert node.rows_crossed == 21
    assert node.special_row == "2r"
    assert node.product_type == "3N*1+3S*1"
    assert node.total_cab_length == AutoMetric(value=23, is_auto=True)
    assert node.total_horizontal_cab_length == AutoMetric(value=12, is_auto=True)
    assert node.total_vertical_cab_length == AutoMetric(value=11, is_auto=True)

    serialized = reviewed_tree_to_validation_payload(report.reviewed_tree)
    assert serialized["scale"]["feet_per_inch"] == 80
    serialized_node = serialized["invs"][0]["nodes"][0]
    assert serialized_node["total_cab_length"] == {"value": 23, "is_auto": True}
    assert serialized_node["total_horizontal_cab_length"] == {
        "value": 12,
        "is_auto": True,
    }
    assert serialized_node["product_type"] == "3N*1+3S*1"

    inv2_node2 = report.reviewed_tree.invs[1].nodes[1]
    assert inv2_node2.total_cab_length == AutoMetric(value=45, is_auto=True)
    assert inv2_node2.total_horizontal_cab_length == AutoMetric(
        value=28, is_auto=False
    )
    assert inv2_node2.total_vertical_cab_length == AutoMetric(value=16, is_auto=True)


def test_layout_rows_empty_without_agent3_structure() -> None:
    assert lynx_plus_layout_rows_for_inv(None, "INV1") == ()
    assert (
        lynx_plus_layout_rows_for_inv(
            ReviewedTree(project_type="LYNX", invs=()),
            "INV1",
            node_names=("Node1",),
        )
        == ()
    )


def test_lynx_plus_layout_table_hidden_for_harness_project(qapp) -> None:
    page = ValidationPage()
    report = Agent4ValidationService().validate(
        sample_agent2_validation_payload(),
        sample_agent3_validation_payload(),
    )
    page.set_workflow_project_type(PROJECT_TYPE_OPTIONS[0])
    page.set_report(report)

    assert page._lynx_plus_layout_block.isHidden()


def test_lynx_plus_layout_table_uses_agent3_structure_only(qapp) -> None:
    tree = ReviewedTree(
        project_type="LYNX",
        invs=(
            InvDraft(
                name="INV1",
                page=1,
                nodes=(
                    NodeDraft(
                        name="Node1",
                        associated_box="Cluster 1/Box 01",
                        total_cab_length="23ft",
                        total_horizontal_cab_length="12ft",
                        total_vertical_cab_length="11ft",
                        rows_crossed=21,
                        cab_status="auto",
                    ),
                ),
            ),
        ),
    )
    report = Agent4ValidationService().validate(
        sample_agent2_validation_payload(),
        reviewed_tree_to_validation_payload(tree),
    )
    page = ValidationPage()
    page.set_workflow_project_type(PROJECT_TYPE_OPTIONS[1])
    page.set_report(report)

    page._inv_table.selectRow(0)
    assert not page._lynx_plus_layout_block.isHidden()
    assert page._lynx_plus_table.rowCount() == 1
    assert page._lynx_plus_table.item(0, 0).text() == "Node1"
    assert page._lynx_plus_table.item(0, 1).text() == "Cluster 1/Box 01"
    status_col = page._lynx_plus_table.columnCount() - 1
    assert page._lynx_plus_table.item(0, status_col).text() == "Passed"


def test_lynx_plus_layout_table_hidden_when_agent3_has_no_layout(qapp) -> None:
    page = ValidationPage()
    report = Agent4ValidationService().validate(
        sample_agent2_validation_payload(),
        sample_agent3_validation_payload(),
    )
    page.set_workflow_project_type(PROJECT_TYPE_OPTIONS[1])
    page.set_report(report)
    page._inv_table.selectRow(0)
    assert page._lynx_plus_layout_block.isHidden()


pytestmark = pytest.mark.unit
